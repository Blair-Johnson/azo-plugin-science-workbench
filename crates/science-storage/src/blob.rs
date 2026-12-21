use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use science_core::model::{BlobConfig, BlobStorageState};
use science_core::normalize::sha256_hex;
use sha2::{Digest, Sha256};

const COMPRESSED_MAGIC: &[u8; 5] = b"AZOZ\x01";
const RAW_MAGIC: &[u8; 5] = b"AZOR\x01";
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobMeta {
    pub sha256: String,
    pub byte_len: u64,
    pub compressed_on_disk: bool,
    pub storage_state: BlobStorageState,
    pub remote_backend: Option<String>,
    pub remote_uri: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobPutResult {
    pub sha256: String,
    pub byte_len: u64,
    pub deduplicated: bool,
    pub storage_state: BlobStorageState,
}

/// Pluggable remote bulk storage backend seam (e.g. Box via `rclone`, `rsync`, S3, NeoCloud).
/// Implementing these 5 methods enables transparent push/pull/evict/hydrate across hosts.
pub trait RemoteBlobBackend: Send + Sync + 'static {
    fn backend_name(&self) -> &str;
    fn remote_uri_for(&self, sha256: &str) -> String;
    fn push(&self, sha256: &str, local_path: &Path) -> Result<String, String>;
    fn pull(&self, sha256: &str, dest_path: &Path) -> Result<(), String>;
    fn exists(&self, sha256: &str) -> Result<bool, String>;
    fn delete(&self, sha256: &str) -> Result<(), String>;
}

/// Content-addressed blob storage seam (local sharded CAS or tiered local+remote).
pub trait BlobStore: Send + Sync + 'static {
    fn put_bytes(&self, bytes: &[u8], compress: bool) -> Result<BlobPutResult, String>;
    fn put_file(&self, src_path: &Path, compress: bool) -> Result<BlobPutResult, String>;
    fn get_bytes(&self, sha256: &str) -> Result<Option<Vec<u8>>, String>;
    fn get_text(&self, sha256: &str) -> Result<Option<String>, String> {
        match self.get_bytes(sha256)? {
            None => Ok(None),
            Some(bytes) => String::from_utf8(bytes)
                .map(Some)
                .map_err(|e| format!("blob {sha256} is not valid UTF-8: {e}")),
        }
    }
    fn exists_local(&self, sha256: &str) -> bool;
    fn local_path(&self, sha256: &str) -> Result<PathBuf, String>;
    fn remote_backend_name(&self) -> Option<&str> {
        None
    }
    fn sync_to_remote(&self, sha256: &str) -> Result<Option<String>, String> {
        let _ = sha256;
        Ok(None)
    }
    fn hydrate_from_remote(&self, sha256: &str) -> Result<bool, String> {
        Ok(self.exists_local(sha256))
    }
    fn evict_local(&self, sha256: &str, require_remote: bool) -> Result<bool, String>;
    fn delete_local(&self, sha256: &str) -> Result<bool, String>;
}

pub fn validate_sha256_hex(sha: &str) -> Result<(), String> {
    if sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Ok(())
    } else {
        Err(format!("invalid sha256 hex digest '{sha}'"))
    }
}

fn sync_dir(dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        if let Ok(f) = File::open(dir) {
            let _ = f.sync_all();
        }
    }
    let _ = dir;
    Ok(())
}

/// 256-way sharded local filesystem CAS store (`<root>/<sha[0..2]>/<sha>`).
/// Matches `azo-store-fs` durability: stage temp file -> `sync_all` -> atomic rename -> `sync_dir`.
/// Verifies SHA-256 on every read to detect bit-rot or corruption.
#[derive(Clone, Debug)]
pub struct LocalFsBlobStore {
    root: PathBuf,
}

impl LocalFsBlobStore {
    pub fn new(root: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&root)
            .map_err(|e| format!("create blob store root '{}': {e}", root.display()))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blob_path(&self, sha256: &str) -> Result<PathBuf, String> {
        validate_sha256_hex(sha256)?;
        Ok(self.root.join(&sha256[..2]).join(sha256))
    }

    fn write_staged(&self, sha256: &str, disk_bytes: &[u8]) -> Result<bool, String> {
        let dst = self.blob_path(sha256)?;
        if dst.is_file() {
            return Ok(true);
        }
        let shard = dst.parent().expect("shard dir");
        fs::create_dir_all(shard)
            .map_err(|e| format!("create blob shard '{}': {e}", shard.display()))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = shard.join(format!(".tmp-{}-{seq}-{}", std::process::id(), sha256));
        let write_res = (|| -> Result<(), String> {
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp)
                .map_err(|e| format!("create staged blob '{}': {e}", tmp.display()))?;
            f.write_all(disk_bytes)
                .map_err(|e| format!("write staged blob '{}': {e}", tmp.display()))?;
            f.sync_all()
                .map_err(|e| format!("fsync staged blob '{}': {e}", tmp.display()))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if dst.is_file() {
            let _ = fs::remove_file(&tmp);
            return Ok(true);
        }
        fs::rename(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("commit blob '{}': {e}", dst.display())
        })?;
        sync_dir(shard)?;
        Ok(false)
    }

    fn frame_raw_bytes(bytes: &[u8]) -> Vec<u8> {
        if bytes.starts_with(b"AZO") {
            let mut out = Vec::with_capacity(RAW_MAGIC.len() + bytes.len());
            out.extend_from_slice(RAW_MAGIC);
            out.extend_from_slice(bytes);
            out
        } else {
            bytes.to_vec()
        }
    }

    fn decode_and_verify(sha256: &str, raw_disk: &[u8]) -> Result<Vec<u8>, String> {
        let logical = if raw_disk.starts_with(COMPRESSED_MAGIC) {
            let mut dec = ZlibDecoder::new(&raw_disk[COMPRESSED_MAGIC.len()..]);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .map_err(|e| format!("decompress blob {sha256}: {e}"))?;
            out
        } else if raw_disk.starts_with(RAW_MAGIC) {
            raw_disk[RAW_MAGIC.len()..].to_vec()
        } else {
            raw_disk.to_vec()
        };
        let actual = sha256_hex(&logical);
        if actual != sha256 {
            return Err(format!(
                "blob integrity check failed for {sha256}: actual sha256={actual}"
            ));
        }
        Ok(logical)
    }

    /// Streams and verifies a staged blob file in 64 KiB chunks so multi-GB binary artifacts
    /// are never buffered in RAM during hydration.
    fn verify_file_sha256(sha256: &str, path: &Path) -> Result<(), String> {
        let mut f = File::open(path).map_err(|e| format!("open pulled blob: {e}"))?;
        let mut magic = [0u8; 5];
        let mut head_len = 0usize;
        while head_len < magic.len() {
            let n = f
                .read(&mut magic[head_len..])
                .map_err(|e| format!("read pulled blob header: {e}"))?;
            if n == 0 {
                break;
            }
            head_len += n;
        }
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        if head_len == COMPRESSED_MAGIC.len() && &magic == COMPRESSED_MAGIC {
            let mut dec = ZlibDecoder::new(f);
            loop {
                let n = dec
                    .read(&mut buf)
                    .map_err(|e| format!("decompress pulled blob {sha256}: {e}"))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        } else {
            if head_len != RAW_MAGIC.len() || &magic != RAW_MAGIC {
                hasher.update(&magic[..head_len]);
            }
            loop {
                let n = f
                    .read(&mut buf)
                    .map_err(|e| format!("read pulled blob {sha256}: {e}"))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
        let digest = hasher.finalize();
        let mut actual = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut actual, "{b:02x}");
        }
        if actual != sha256 {
            return Err(format!(
                "blob integrity check failed for {sha256}: actual sha256={actual}"
            ));
        }
        Ok(())
    }
}

impl BlobStore for LocalFsBlobStore {
    fn put_bytes(&self, bytes: &[u8], compress: bool) -> Result<BlobPutResult, String> {
        let sha = sha256_hex(bytes);
        let byte_len = bytes.len() as u64;
        let dst = self.blob_path(&sha)?;
        if dst.is_file() {
            return Ok(BlobPutResult {
                sha256: sha,
                byte_len,
                deduplicated: true,
                storage_state: BlobStorageState::Local,
            });
        }
        let disk_bytes = if compress && bytes.len() >= 256 {
            let mut enc = ZlibEncoder::new(Vec::with_capacity(bytes.len() / 2), Compression::fast());
            enc.write_all(bytes)
                .map_err(|e| format!("compress blob {sha}: {e}"))?;
            let compressed = enc
                .finish()
                .map_err(|e| format!("finish compressing blob {sha}: {e}"))?;
            if compressed.len() + COMPRESSED_MAGIC.len() < bytes.len() {
                let mut wrapped = Vec::with_capacity(COMPRESSED_MAGIC.len() + compressed.len());
                wrapped.extend_from_slice(COMPRESSED_MAGIC);
                wrapped.extend_from_slice(&compressed);
                wrapped
            } else {
                Self::frame_raw_bytes(bytes)
            }
        } else {
            Self::frame_raw_bytes(bytes)
        };
        let dedup = self.write_staged(&sha, &disk_bytes)?;
        Ok(BlobPutResult {
            sha256: sha,
            byte_len,
            deduplicated: dedup,
            storage_state: BlobStorageState::Local,
        })
    }

    fn put_file(&self, src_path: &Path, compress: bool) -> Result<BlobPutResult, String> {
        // Stream-hash file into a staging temp file in 64 KiB chunks so multi-hundred-MB PDFs
        // never need double-buffering in RAM when uncompressed.
        if compress {
            let bytes = fs::read(src_path)
                .map_err(|e| format!("read '{}': {e}", src_path.display()))?;
            return self.put_bytes(&bytes, true);
        }
        let mut src = File::open(src_path)
            .map_err(|e| format!("open '{}': {e}", src_path.display()))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage_dir = self.root.join(".staging");
        fs::create_dir_all(&stage_dir)
            .map_err(|e| format!("create blob staging dir: {e}"))?;
        let tmp = stage_dir.join(format!(".stream-{}-{seq}", std::process::id()));
        let mut hasher = Sha256::new();
        let mut byte_len: u64 = 0;
        let stream_res = (|| -> Result<(), String> {
            let mut out = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp)
                .map_err(|e| format!("create staging file: {e}"))?;
            let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
            let mut first_chunk = true;
            loop {
                let n = src
                    .read(&mut buf)
                    .map_err(|e| format!("read '{}': {e}", src_path.display()))?;
                if n == 0 {
                    break;
                }
                if first_chunk {
                    first_chunk = false;
                    if buf[..n].starts_with(b"AZO") {
                        out.write_all(RAW_MAGIC)
                            .map_err(|e| format!("write raw magic: {e}"))?;
                    }
                }
                hasher.update(&buf[..n]);
                out.write_all(&buf[..n])
                    .map_err(|e| format!("write staging file: {e}"))?;
                byte_len += n as u64;
            }
            out.sync_all()
                .map_err(|e| format!("fsync staging file: {e}"))?;
            Ok(())
        })();
        if let Err(e) = stream_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let digest = hasher.finalize();
        let mut sha = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut sha, "{b:02x}");
        }
        let dst = self.blob_path(&sha)?;
        if dst.is_file() {
            let _ = fs::remove_file(&tmp);
            return Ok(BlobPutResult {
                sha256: sha,
                byte_len,
                deduplicated: true,
                storage_state: BlobStorageState::Local,
            });
        }
        let shard = dst.parent().expect("shard dir");
        fs::create_dir_all(shard)
            .map_err(|e| format!("create blob shard '{}': {e}", shard.display()))?;
        fs::rename(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("commit streamed blob '{}': {e}", dst.display())
        })?;
        sync_dir(shard)?;
        Ok(BlobPutResult {
            sha256: sha,
            byte_len,
            deduplicated: false,
            storage_state: BlobStorageState::Local,
        })
    }

    fn get_bytes(&self, sha256: &str) -> Result<Option<Vec<u8>>, String> {
        let path = self.blob_path(sha256)?;
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read(&path).map_err(|e| format!("read blob '{}': {e}", path.display()))?;
        Self::decode_and_verify(sha256, &raw).map(Some)
    }

    fn exists_local(&self, sha256: &str) -> bool {
        self.blob_path(sha256).is_ok_and(|p| p.is_file())
    }

    fn local_path(&self, sha256: &str) -> Result<PathBuf, String> {
        self.blob_path(sha256)
    }

    fn evict_local(&self, sha256: &str, require_remote: bool) -> Result<bool, String> {
        if require_remote {
            return Err(String::from(
                "cannot evict local blob without a configured remote backend",
            ));
        }
        self.delete_local(sha256)
    }

    fn delete_local(&self, sha256: &str) -> Result<bool, String> {
        let path = self.blob_path(sha256)?;
        if !path.exists() {
            return Ok(false);
        }
        fs::remove_file(&path).map_err(|e| format!("remove blob '{}': {e}", path.display()))?;
        if let Some(parent) = path.parent() {
            sync_dir(parent)?;
        }
        Ok(true)
    }
}

/// Configurable CLI-backed remote blob store supporting `rclone` (e.g. Box, S3, GCS, Drive),
/// `rsync`, or custom command templates. Invokes binaries directly without shell interpolation
/// for `rclone` and `rsync`.
#[derive(Clone, Debug)]
pub struct CommandRemoteBackend {
    pub kind: String,
    pub remote_root: String,
    pub push_command: String,
    pub pull_command: String,
}

impl CommandRemoteBackend {
    pub fn from_config(cfg: &BlobConfig) -> Option<Self> {
        let kind = cfg.remote_backend.trim().to_ascii_lowercase();
        let remote_root = cfg.remote_root.trim().trim_end_matches('/').to_string();
        if kind.is_empty()
            || remote_root.is_empty()
            || remote_root.starts_with('-')
            || remote_root.chars().any(|c| c.is_control())
        {
            return None;
        }
        Some(Self {
            kind,
            remote_root,
            push_command: cfg.push_command.trim().to_string(),
            pull_command: cfg.pull_command.trim().to_string(),
        })
    }

    fn remote_target(&self, sha256: &str) -> Result<String, String> {
        validate_sha256_hex(sha256)?;
        Ok(format!("{}/{}/{sha256}", self.remote_root, &sha256[..2]))
    }
}

impl RemoteBlobBackend for CommandRemoteBackend {
    fn backend_name(&self) -> &str {
        &self.kind
    }

    fn remote_uri_for(&self, sha256: &str) -> String {
        let prefix: String = sha256.chars().take(2).collect();
        format!("{}/{prefix}/{sha256}", self.remote_root)
    }

    fn push(&self, sha256: &str, local_path: &Path) -> Result<String, String> {
        let remote = self.remote_target(sha256)?;
        match self.kind.as_str() {
            "rclone" => {
                let out = Command::new("rclone")
                    .args(["copyto", "--"])
                    .arg(local_path)
                    .arg(&remote)
                    .output()
                    .map_err(|e| format!("spawn rclone copyto: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "rclone copyto failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(remote)
            }
            "rsync" => {
                // Ensure parent shard dir exists for local filesystem rsync destinations (macOS openrsync lacks --mkpath)
                if !self.remote_root.contains(':')
                    && let Some(parent) = Path::new(&remote).parent()
                {
                    let _ = fs::create_dir_all(parent);
                }
                let mut cmd = Command::new("rsync");
                cmd.arg("-az");
                #[cfg(not(target_os = "macos"))]
                cmd.arg("--mkpath");
                let out = cmd
                    .arg("--")
                    .arg(local_path)
                    .arg(&remote)
                    .output()
                    .map_err(|e| format!("spawn rsync push: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "rsync push failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(remote)
            }
            "command" => {
                if self.push_command.is_empty() {
                    return Err(String::from(
                        "blobs.push_command must be configured when remote_backend='command'",
                    ));
                }
                let out = Command::new("sh")
                    .args(["-c", &self.push_command])
                    .env("AZO_BLOB_LOCAL", local_path)
                    .env("AZO_BLOB_REMOTE", &remote)
                    .env("AZO_BLOB_SHA256", sha256)
                    .env("AZO_BLOB_SHARD", &sha256[..2])
                    .output()
                    .map_err(|e| format!("spawn custom push command: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "custom push command failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(remote)
            }
            other => Err(format!("unsupported remote blob backend '{other}'")),
        }
    }

    fn pull(&self, sha256: &str, dest_path: &Path) -> Result<(), String> {
        let remote = self.remote_target(sha256)?;
        if let Some(parent) = dest_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create pull dest dir '{}': {e}", parent.display()))?;
        }
        match self.kind.as_str() {
            "rclone" => {
                let out = Command::new("rclone")
                    .args(["copyto", "--"])
                    .arg(&remote)
                    .arg(dest_path)
                    .output()
                    .map_err(|e| format!("spawn rclone pull: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "rclone pull failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(())
            }
            "rsync" => {
                let out = Command::new("rsync")
                    .args(["-az", "--"])
                    .arg(&remote)
                    .arg(dest_path)
                    .output()
                    .map_err(|e| format!("spawn rsync pull: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "rsync pull failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(())
            }
            "command" => {
                if self.pull_command.is_empty() {
                    return Err(String::from(
                        "blobs.pull_command must be configured when remote_backend='command'",
                    ));
                }
                let out = Command::new("sh")
                    .args(["-c", &self.pull_command])
                    .env("AZO_BLOB_LOCAL", dest_path)
                    .env("AZO_BLOB_REMOTE", &remote)
                    .env("AZO_BLOB_SHA256", sha256)
                    .env("AZO_BLOB_SHARD", &sha256[..2])
                    .output()
                    .map_err(|e| format!("spawn custom pull command: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "custom pull command failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(())
            }
            other => Err(format!("unsupported remote blob backend '{other}'")),
        }
    }

    fn exists(&self, sha256: &str) -> Result<bool, String> {
        let remote = self.remote_target(sha256)?;
        match self.kind.as_str() {
            "rclone" => {
                let out = Command::new("rclone")
                    .args(["lsf", "--", &remote])
                    .output()
                    .map_err(|e| format!("spawn rclone lsf: {e}"))?;
                if out.status.success() {
                    Ok(!String::from_utf8_lossy(&out.stdout).trim().is_empty())
                } else {
                    let stderr = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                    if stderr.contains("not found") || stderr.contains("doesn't exist") {
                        Ok(false)
                    } else {
                        Err(format!(
                            "rclone lsf failed: {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        ))
                    }
                }
            }
            "rsync" => {
                let out = Command::new("rsync")
                    .args(["--list-only", "--", &remote])
                    .output()
                    .map_err(|e| format!("spawn rsync list: {e}"))?;
                if out.status.success() {
                    Ok(true)
                } else if out.status.code() == Some(23) {
                    Ok(false)
                } else {
                    Err(format!(
                        "rsync list failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ))
                }
            }
            other => Err(format!(
                "cannot verify remote blob existence for backend '{other}'; refusing unverified eviction"
            )),
        }
    }

    fn delete(&self, sha256: &str) -> Result<(), String> {
        let remote = self.remote_target(sha256)?;
        match self.kind.as_str() {
            "rclone" => {
                let out = Command::new("rclone")
                    .args(["deletefile", &remote])
                    .output()
                    .map_err(|e| format!("spawn rclone deletefile: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "rclone deletefile failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Ok(())
            }
            _ => Err(format!(
                "remote delete not implemented for backend '{}'",
                self.kind
            )),
        }
    }
}

/// Tiered blob store combining a local 256-way sharded CAS cache with an optional pluggable
/// `RemoteBlobBackend` (Box/rclone, rsync, S3, NeoCloud, or custom test fake).
pub struct TieredBlobStore {
    local: LocalFsBlobStore,
    remote: Option<Arc<dyn RemoteBlobBackend>>,
}

impl TieredBlobStore {
    pub fn new(local: LocalFsBlobStore, remote: Option<Arc<dyn RemoteBlobBackend>>) -> Self {
        Self { local, remote }
    }

    pub fn local(&self) -> &LocalFsBlobStore {
        &self.local
    }
}

impl BlobStore for TieredBlobStore {
    fn put_bytes(&self, bytes: &[u8], compress: bool) -> Result<BlobPutResult, String> {
        self.local.put_bytes(bytes, compress)
    }

    fn put_file(&self, src_path: &Path, compress: bool) -> Result<BlobPutResult, String> {
        self.local.put_file(src_path, compress)
    }

    fn get_bytes(&self, sha256: &str) -> Result<Option<Vec<u8>>, String> {
        if let Some(bytes) = self.local.get_bytes(sha256)? {
            return Ok(Some(bytes));
        }
        if self.remote.is_some() && self.hydrate_from_remote(sha256)? {
            return self.local.get_bytes(sha256);
        }
        Ok(None)
    }

    fn exists_local(&self, sha256: &str) -> bool {
        self.local.exists_local(sha256)
    }

    fn local_path(&self, sha256: &str) -> Result<PathBuf, String> {
        self.local.local_path(sha256)
    }

    fn remote_backend_name(&self) -> Option<&str> {
        self.remote.as_deref().map(RemoteBlobBackend::backend_name)
    }

    fn sync_to_remote(&self, sha256: &str) -> Result<Option<String>, String> {
        let Some(ref remote) = self.remote else {
            return Ok(None);
        };
        let path = self.local.blob_path(sha256)?;
        if !path.is_file() {
            return Err(format!("local blob {sha256} does not exist to sync"));
        }
        let uri = remote.push(sha256, &path)?;
        Ok(Some(uri))
    }

    fn hydrate_from_remote(&self, sha256: &str) -> Result<bool, String> {
        if self.local.exists_local(sha256) {
            return Ok(true);
        }
        let Some(ref remote) = self.remote else {
            return Ok(false);
        };
        let dst = self.local.blob_path(sha256)?;
        let shard = dst.parent().expect("shard dir");
        fs::create_dir_all(shard)
            .map_err(|e| format!("create blob shard '{}': {e}", shard.display()))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = shard.join(format!(".pull-{}-{seq}-{sha256}", std::process::id()));
        if let Err(e) = remote.pull(sha256, &tmp) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        // Verify SHA-256 integrity via streaming read before committing hydrated file into local CAS
        if let Err(e) = LocalFsBlobStore::verify_file_sha256(sha256, &tmp) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Ok(f) = File::open(&tmp) {
            let _ = f.sync_all();
        }
        fs::rename(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("commit hydrated blob: {e}")
        })?;
        sync_dir(shard)?;
        Ok(true)
    }

    fn evict_local(&self, sha256: &str, require_remote: bool) -> Result<bool, String> {
        if require_remote {
            let Some(ref remote) = self.remote else {
                return Err(String::from(
                    "cannot evict local blob: no remote backend configured",
                ));
            };
            if !remote.exists(sha256)? {
                return Err(format!(
                    "refusing to evict local blob {sha256}: not confirmed present in remote backend '{}'",
                    remote.backend_name()
                ));
            }
        }
        self.local.delete_local(sha256)
    }

    fn delete_local(&self, sha256: &str) -> Result<bool, String> {
        self.local.delete_local(sha256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    struct MemRemote {
        objects: Mutex<BTreeMap<String, Vec<u8>>>,
    }

    impl RemoteBlobBackend for MemRemote {
        fn backend_name(&self) -> &str {
            "mem-box"
        }
        fn remote_uri_for(&self, sha256: &str) -> String {
            format!("box://science/{}/{sha256}", &sha256[..2])
        }
        fn push(&self, sha256: &str, local_path: &Path) -> Result<String, String> {
            let bytes = fs::read(local_path).map_err(|e| e.to_string())?;
            self.objects.lock().unwrap().insert(sha256.to_string(), bytes);
            Ok(self.remote_uri_for(sha256))
        }
        fn pull(&self, sha256: &str, dest_path: &Path) -> Result<(), String> {
            let bytes = self
                .objects
                .lock()
                .unwrap()
                .get(sha256)
                .cloned()
                .ok_or_else(|| format!("missing remote {sha256}"))?;
            fs::write(dest_path, bytes).map_err(|e| e.to_string())
        }
        fn exists(&self, sha256: &str) -> Result<bool, String> {
            Ok(self.objects.lock().unwrap().contains_key(sha256))
        }
        fn delete(&self, sha256: &str) -> Result<(), String> {
            self.objects.lock().unwrap().remove(sha256);
            Ok(())
        }
    }

    #[test]
    fn tiered_blob_store_compress_sync_evict_and_hydrate() {
        let dir = tempfile::tempdir().unwrap();
        let local = LocalFsBlobStore::new(dir.path().join("blobs")).unwrap();
        let remote = Arc::new(MemRemote {
            objects: Mutex::new(BTreeMap::new()),
        });
        let store = TieredBlobStore::new(local, Some(remote));

        let payload = "Hello scientific corpus! ".repeat(200);
        let put = store.put_bytes(payload.as_bytes(), true).unwrap();
        assert!(!put.deduplicated);
        assert!(store.exists_local(&put.sha256));

        // Refuse eviction before remote push
        assert!(store.evict_local(&put.sha256, true).is_err());

        // Push to remote, evict local, then transparently hydrate on read
        let uri = store.sync_to_remote(&put.sha256).unwrap().unwrap();
        assert!(uri.starts_with("box://science/"));
        assert!(store.evict_local(&put.sha256, true).unwrap());
        assert!(!store.exists_local(&put.sha256));

        let hydrated = store.get_text(&put.sha256).unwrap().unwrap();
        assert_eq!(hydrated, payload);
        assert!(store.exists_local(&put.sha256));
    }

    #[test]
    fn raw_magic_collision_roundtrips_and_command_remote_refuses_unverified_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let local = LocalFsBlobStore::new(dir.path().join("blobs")).unwrap();

        // Payloads starting with AZOZ\x01 or AZOR\x01 must round-trip losslessly (even uncompressed)
        for raw in [
            b"AZOZ\x01not-actually-zlib-payload".as_slice(),
            b"AZOR\x01nested-raw-magic-bytes".as_slice(),
        ] {
            let put = local.put_bytes(raw, false).unwrap();
            let got = local.get_bytes(&put.sha256).unwrap().unwrap();
            assert_eq!(got.as_slice(), raw);
        }

        // Command backend must refuse `exists()` so TieredBlobStore never evicts unverified blobs
        let mut cmd_cfg = BlobConfig::default();
        cmd_cfg.remote_backend = String::from("command");
        cmd_cfg.remote_root = String::from("remote-bucket");
        cmd_cfg.push_command = String::from("true");
        cmd_cfg.pull_command = String::from("true");
        let cmd_remote = CommandRemoteBackend::from_config(&cmd_cfg).unwrap();
        let sha = "a".repeat(64);
        assert!(cmd_remote.exists(&sha).is_err());

        // Malicious remote_root starting with `-` is rejected at construction
        let mut bad_cfg = BlobConfig::default();
        bad_cfg.remote_backend = String::from("rclone");
        bad_cfg.remote_root = String::from("--evil-flag");
        assert!(CommandRemoteBackend::from_config(&bad_cfg).is_none());
    }
}

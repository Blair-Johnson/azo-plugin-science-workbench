use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use science_core::model::ScienceConfig;
use serde_yaml::{Mapping, Value};

static CFG_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn config_file_path(config_dir: &Path) -> PathBuf {
    config_dir.join("config.yaml")
}

fn get_str(map: &Mapping, section: &str, key: &str) -> Option<String> {
    let sec = map.get(Value::String(section.into()))?.as_mapping()?;
    let val = sec.get(Value::String(key.into()))?;
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn get_i64(map: &Mapping, section: &str, key: &str) -> Option<i64> {
    let sec = map.get(Value::String(section.into()))?.as_mapping()?;
    let val = sec.get(Value::String(key.into()))?;
    val.as_i64()
        .or_else(|| val.as_u64().and_then(|u| i64::try_from(u).ok()))
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

fn get_bool(map: &Mapping, section: &str, key: &str) -> Option<bool> {
    let sec = map.get(Value::String(section.into()))?.as_mapping()?;
    let val = sec.get(Value::String(key.into()))?;
    val.as_bool().or_else(|| {
        val.as_str().and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        })
    })
}

pub fn load_config(config_dir: &Path) -> Result<(ScienceConfig, PathBuf), String> {
    let path = config_file_path(config_dir);
    let mut cfg = ScienceConfig::default();
    if !path.is_file() {
        return Ok((cfg, path));
    }
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("read config '{}': {e}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok((cfg, path));
    }
    let val: Value = serde_yaml::from_str(&raw)
        .map_err(|e| format!("parse config '{}': {e}", path.display()))?;
    if let Some(root) = val.as_mapping() {
        if let Some(v) = get_str(root, "profiles", "verifier") {
            cfg.profile_verifier = v;
        }
        if let Some(v) = get_str(root, "profiles", "reader") {
            cfg.profile_reader = v;
        }
        if let Some(v) = get_str(root, "profiles", "interactive_reader") {
            cfg.profile_interactive_reader = v;
        }
        if let Some(v) = get_str(root, "profiles", "scanner") {
            cfg.profile_scanner = v;
        }
        if let Some(v) = get_str(root, "databases", "contact_email") {
            cfg.contact_email = v;
        }
        if let Some(v) = get_str(root, "local_tools", "pdf_text_command") {
            cfg.pdf_text_command = v;
        }
        if let Some(v) = get_str(root, "local_tools", "ocr_command") {
            cfg.ocr_command = v;
        }
        if let Some(v) = get_str(root, "local_tools", "guidance") {
            cfg.local_tools_guidance = v;
        }
        if let Some(v) = get_str(root, "corpus", "default_scope") {
            cfg.default_scope = v;
        }
        if let Some(v) = get_i64(root, "limits", "max_batch_questions") {
            cfg.max_batch_questions = v;
        }
        if let Some(v) = get_i64(root, "limits", "max_span_chars") {
            cfg.max_span_chars = v;
        }
        if let Some(v) = get_i64(root, "limits", "max_concurrent_verifiers") {
            cfg.max_concurrent_verifiers = v;
        }
        if let Some(v) = get_i64(root, "limits", "max_concurrent_scanners") {
            cfg.max_concurrent_scanners = v;
        }
        if let Some(v) = get_i64(root, "limits", "tool_preview_chars") {
            cfg.tool_preview_chars = v;
        }
        if let Some(v) = get_i64(root, "limits", "max_reader_inline_chars") {
            cfg.max_reader_inline_chars = v;
        }
        if let Some(v) = get_bool(root, "blobs", "track_binary_artifacts") {
            cfg.blobs.track_binary_artifacts = v;
        }
        if let Some(v) = get_str(root, "blobs", "remote_backend") {
            cfg.blobs.remote_backend = v;
        }
        if let Some(v) = get_str(root, "blobs", "remote_root") {
            cfg.blobs.remote_root = v;
        }
        if let Some(v) = get_str(root, "blobs", "push_command") {
            cfg.blobs.push_command = v;
        }
        if let Some(v) = get_str(root, "blobs", "pull_command") {
            cfg.blobs.pull_command = v;
        }
        if let Some(v) = get_bool(root, "blobs", "compress_text") {
            cfg.blobs.compress_text = v;
        }
        if let Some(v) = get_str(root, "storage", "journal_mode") {
            cfg.storage.journal_mode = v;
        }
    }
    cfg.clamp_inplace();
    Ok((cfg, path))
}

fn ensure_section<'a>(root: &'a mut Mapping, section: &str) -> &'a mut Mapping {
    let key = Value::String(section.into());
    if !root.get(&key).is_some_and(Value::is_mapping) {
        root.insert(key.clone(), Value::Mapping(Mapping::new()));
    }
    root.get_mut(&key).unwrap().as_mapping_mut().unwrap()
}

/// Persists `cfg` into `<config_dir>/config.yaml`, preserving any unknown top-level or
/// per-section keys via atomic temp-file + fsync + rename + parent-dir fsync.
pub fn save_config(config_dir: &Path, cfg: &ScienceConfig) -> Result<(ScienceConfig, PathBuf), String> {
    let mut clean = cfg.clone();
    clean.clamp_inplace();
    fs::create_dir_all(config_dir)
        .map_err(|e| format!("create config dir '{}': {e}", config_dir.display()))?;
    let path = config_file_path(config_dir);

    let mut root = if path.is_file() {
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_yaml::from_str::<Value>(&s).ok())
            .and_then(|v| v.as_mapping().cloned())
            .unwrap_or_default()
    } else {
        Mapping::new()
    };

    {
        let profiles = ensure_section(&mut root, "profiles");
        profiles.insert(Value::String("verifier".into()), Value::String(clean.profile_verifier.clone()));
        profiles.insert(Value::String("reader".into()), Value::String(clean.profile_reader.clone()));
        profiles.insert(
            Value::String("interactive_reader".into()),
            Value::String(clean.profile_interactive_reader.clone()),
        );
        profiles.insert(Value::String("scanner".into()), Value::String(clean.profile_scanner.clone()));
    }
    {
        let dbs = ensure_section(&mut root, "databases");
        dbs.insert(Value::String("contact_email".into()), Value::String(clean.contact_email.clone()));
    }
    {
        let tools = ensure_section(&mut root, "local_tools");
        tools.insert(Value::String("pdf_text_command".into()), Value::String(clean.pdf_text_command.clone()));
        tools.insert(Value::String("ocr_command".into()), Value::String(clean.ocr_command.clone()));
        tools.insert(Value::String("guidance".into()), Value::String(clean.local_tools_guidance.clone()));
    }
    {
        let corpus = ensure_section(&mut root, "corpus");
        corpus.insert(Value::String("default_scope".into()), Value::String(clean.default_scope.clone()));
    }
    {
        let limits = ensure_section(&mut root, "limits");
        limits.insert(Value::String("max_batch_questions".into()), Value::Number(clean.max_batch_questions.into()));
        limits.insert(Value::String("max_span_chars".into()), Value::Number(clean.max_span_chars.into()));
        limits.insert(Value::String("max_concurrent_verifiers".into()), Value::Number(clean.max_concurrent_verifiers.into()));
        limits.insert(Value::String("max_concurrent_scanners".into()), Value::Number(clean.max_concurrent_scanners.into()));
        limits.insert(Value::String("tool_preview_chars".into()), Value::Number(clean.tool_preview_chars.into()));
        limits.insert(Value::String("max_reader_inline_chars".into()), Value::Number(clean.max_reader_inline_chars.into()));
    }
    {
        let blobs = ensure_section(&mut root, "blobs");
        blobs.insert(
            Value::String("track_binary_artifacts".into()),
            Value::Bool(clean.blobs.track_binary_artifacts),
        );
        blobs.insert(
            Value::String("remote_backend".into()),
            Value::String(clean.blobs.remote_backend.clone()),
        );
        blobs.insert(
            Value::String("remote_root".into()),
            Value::String(clean.blobs.remote_root.clone()),
        );
        blobs.insert(
            Value::String("compress_text".into()),
            Value::Bool(clean.blobs.compress_text),
        );
        if clean.blobs.push_command.is_empty() {
            blobs.remove(Value::String("push_command".into()));
        } else {
            blobs.insert(
                Value::String("push_command".into()),
                Value::String(clean.blobs.push_command.clone()),
            );
        }
        if clean.blobs.pull_command.is_empty() {
            blobs.remove(Value::String("pull_command".into()));
        } else {
            blobs.insert(
                Value::String("pull_command".into()),
                Value::String(clean.blobs.pull_command.clone()),
            );
        }
    }
    {
        let storage = ensure_section(&mut root, "storage");
        storage.insert(
            Value::String("journal_mode".into()),
            Value::String(clean.storage.journal_mode.clone()),
        );
    }

    let rendered = serde_yaml::to_string(&Value::Mapping(root))
        .map_err(|e| format!("serialize config yaml: {e}"))?;
    let seq = CFG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = config_dir.join(format!(".config.yaml.tmp-{}-{seq}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| format!("create temp config '{}': {e}", tmp.display()))?;
        f.write_all(rendered.as_bytes())
            .map_err(|e| format!("write temp config: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("fsync temp config: {e}"))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, &path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("commit config '{}': {e}", path.display())
    })?;
    if let Ok(df) = File::open(config_dir) {
        let _ = df.sync_all();
    }
    Ok((clean, path))
}

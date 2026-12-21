#![forbid(unsafe_code)]

//! Pluggable storage layer for Science Workbench:
//! - `BlobStore` & `RemoteBlobBackend` traits (256-way sharded CAS local store + tiered remote sync seam for Box/rclone/rsync/object stores)
//! - `CorpusStore` trait & `SqliteCorpusStore` implementation (WAL/DELETE, FTS5, JSON1, ACID verifier pool, unbounded provenance, optional binary artifact tracking, driver-side scan plans)
//! - Seamless automatic migrator for legacy `manifest.json` + `blobs/*.txt` + `bindings/*.json` corpora
//! - YAML `config.yaml` loader/saver preserving unknown user keys

pub mod blob;
pub mod config;
pub mod migrate;
pub mod store;

pub use blob::{
    BlobMeta, BlobPutResult, BlobStore, CommandRemoteBackend, LocalFsBlobStore, RemoteBlobBackend,
    TieredBlobStore,
};
pub use config::{load_config, save_config};
pub use migrate::migrate_legacy_project_if_needed;
pub use store::{CorpusStore, SqliteCorpusStore};

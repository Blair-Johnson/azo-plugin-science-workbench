#![forbid(unsafe_code)]

mod corpus_ops;
mod databases;
mod file_clip;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use azo_driver_sdk::{
    BoxFuture, DriverContext, IpcDriverHandler, OpContext, OpOutcome, ShutdownMode, run_driver,
};
use science_core::model::ScienceConfig;
use science_core::normalize::{generate_bibtex_document, validate_corpus_segment};
use science_core::protocol::{EFFECT_SCIENCE_FS, EFFECT_SCIENCE_SEARCH, EFFECT_SCIENCE_STORE};
use science_storage::blob::{
    BlobStore, CommandRemoteBackend, LocalFsBlobStore, RemoteBlobBackend, TieredBlobStore,
};
use science_storage::config::{load_config, save_config};
use science_storage::migrate::migrate_legacy_project_if_needed;
use science_storage::store::{CorpusStore, SqliteCorpusStore};
use serde_json::{Value, json};

use crate::corpus_ops::{
    bool_field, build_detail_snapshot, build_panel_snapshot, handle_export_corpus_inspector,
    handle_fetch_scan_batch, handle_finalize_scan, handle_get_source, handle_get_source_for_reader,
    handle_list_sources, handle_mutate, handle_panel_page, handle_plan_scan,
    handle_record_scan_result, handle_render_virtual_buffer, handle_search_corpus,
    ingest_candidate_work, opt_i64, opt_str, str_field, str_vec,
};
use crate::databases::{
    DbSearchRequest, format_db_search_markdown, parse_rerank_weights, run_database_search,
    run_doi_search,
};
use crate::file_clip::resolve_user_path;

struct DriverState {
    config_dir: PathBuf,
    project_plugin_dir: PathBuf,
    store: Arc<dyn CorpusStore>,
    blobs: Arc<dyn BlobStore>,
    config: ScienceConfig,
    config_path: PathBuf,
}

impl DriverState {
    fn open(ctx: &DriverContext) -> Result<Self, String> {
        let state_root = if ctx.state_root.as_os_str().is_empty() {
            std::env::var("AZO_PLUGIN_STATE_ROOT")
                .or_else(|_| std::env::var("AZO_STATE_ROOT"))
                .map(PathBuf::from)
                .unwrap_or_else(|_| {
                    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| String::from(".")))
                        .join(".agent-zoo")
                })
        } else {
            ctx.state_root.clone()
        };
        let config_dir = if !ctx.config_dir.as_os_str().is_empty() {
            ctx.config_dir.clone()
        } else {
            state_root.join("plugin-configs").join("science-workbench")
        };
        let project = if ctx.project.trim().is_empty() {
            String::from("default")
        } else {
            validate_corpus_segment(&ctx.project, "project").unwrap_or_else(|_| {
                let slug: String = ctx
                    .project
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                    .take(32)
                    .collect();
                let hash = &science_core::normalize::sha256_hex(ctx.project.as_bytes())[..8];
                format!("p_{}_{hash}", slug.trim_matches('_'))
            })
        };
        let project_plugin_dir = state_root
            .join("projects")
            .join(&project)
            .join("plugins")
            .join("science-workbench");
        fs::create_dir_all(&project_plugin_dir)
            .map_err(|e| format!("create project plugin dir: {e}"))?;

        let (config, config_path) = load_config(&config_dir).unwrap_or_else(|_| {
            (
                ScienceConfig::default(),
                config_dir.join("config.yaml"),
            )
        });

        let db_path = project_plugin_dir.join("science.db");
        let store: Arc<dyn CorpusStore> = Arc::new(SqliteCorpusStore::open(
            db_path,
            &project,
            &config.storage.journal_mode,
        )?);
        let blobs = build_blob_store(&project_plugin_dir, &config)?;

        // Idempotently migrate any legacy manifest.json / blobs/*.txt / bindings/*.json on first open
        let _ = migrate_legacy_project_if_needed(
            &project_plugin_dir,
            store.as_ref(),
            &blobs,
            config.blobs.compress_text,
        );

        Ok(Self {
            config_dir,
            project_plugin_dir,
            store,
            blobs,
            config,
            config_path,
        })
    }

    fn reload_blob_store(&mut self) -> Result<(), String> {
        self.blobs = build_blob_store(&self.project_plugin_dir, &self.config)?;
        Ok(())
    }
}

fn build_blob_store(
    project_plugin_dir: &PathBuf,
    cfg: &ScienceConfig,
) -> Result<Arc<dyn BlobStore>, String> {
    let local = LocalFsBlobStore::new(project_plugin_dir.join("blobs"))?;
    let remote: Option<Arc<dyn RemoteBlobBackend>> =
        CommandRemoteBackend::from_config(&cfg.blobs).map(|b| Arc::new(b) as Arc<dyn RemoteBlobBackend>);
    Ok(Arc::new(TieredBlobStore::new(local, remote)))
}

struct ScienceDriver {
    state: Arc<Mutex<Option<DriverState>>>,
}

impl ScienceDriver {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(None)),
        }
    }

    fn snapshot_handles(
        &self,
    ) -> Result<(Arc<dyn CorpusStore>, Arc<dyn BlobStore>, ScienceConfig, PathBuf, PathBuf), String> {
        let guard = self.state.lock().map_err(|_| String::from("driver state poisoned"))?;
        let st = guard
            .as_ref()
            .ok_or_else(|| String::from("science-driver not initialized"))?;
        Ok((
            Arc::clone(&st.store),
            Arc::clone(&st.blobs),
            st.config.clone(),
            st.config_dir.clone(),
            st.config_path.clone(),
        ))
    }
}

fn corpus_key_from(req: &Value) -> Result<String, String> {
    let raw = opt_str(req, "corpus_key").unwrap_or_else(|| String::from("default"));
    validate_corpus_segment(&raw, "corpus_key")
}

impl IpcDriverHandler for ScienceDriver {
    fn effects(&self) -> Vec<String> {
        vec![
            String::from(EFFECT_SCIENCE_STORE),
            String::from(EFFECT_SCIENCE_SEARCH),
            String::from(EFFECT_SCIENCE_FS),
        ]
    }

    fn initialize(&self, ctx: DriverContext) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let st = DriverState::open(&ctx)?;
            let mut guard = self
                .state
                .lock()
                .map_err(|_| String::from("driver state poisoned"))?;
            *guard = Some(st);
            Ok(())
        })
    }

    fn execute(&self, op: OpContext, req: Value) -> BoxFuture<'_, OpOutcome> {
        let effect = op.effect_id().to_string();
        let cancel = op.cancel_token().clone();
        let state_arc = Arc::clone(&self.state);
        Box::pin(async move {
            let res = match effect.as_str() {
                EFFECT_SCIENCE_STORE => {
                    let action = str_field(&req, "action");
                    let handles = match self.snapshot_handles() {
                        Ok(h) => h,
                        Err(e) => return OpOutcome::Failed(e),
                    };
                    let (store, blobs, cfg, config_dir, _config_path) = handles;
                    let req_clone = req.clone();
                    let state_for_cfg = Arc::clone(&state_arc);
                    let handle = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                        match action.as_str() {
                            "config_load" => {
                                let (fresh, path) = load_config(&config_dir)?;
                                if let Ok(mut g) = state_for_cfg.lock()
                                    && let Some(st) = g.as_mut()
                                {
                                    st.config = fresh.clone();
                                    st.config_path = path.clone();
                                    let _ = st.reload_blob_store();
                                }
                                Ok(json!({
                                    "ok": true,
                                    "config": fresh,
                                    "config_path": path.to_string_lossy(),
                                }))
                            }
                            "config_save" => {
                                let incoming: ScienceConfig = serde_json::from_value(
                                    req_clone.get("config").cloned().unwrap_or(Value::Null),
                                )
                                .map_err(|e| format!("invalid config payload: {e}"))?;
                                let (saved, path) = save_config(&config_dir, &incoming)?;
                                if let Ok(mut g) = state_for_cfg.lock()
                                    && let Some(st) = g.as_mut()
                                {
                                    st.config = saved.clone();
                                    st.config_path = path.clone();
                                    let _ = st.reload_blob_store();
                                }
                                Ok(json!({
                                    "ok": true,
                                    "config": saved,
                                    "config_path": path.to_string_lossy(),
                                }))
                            }
                            "sync" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let _ = store.ensure_corpus(&ck)?;
                                let include_ids = store.corpus_stats(&ck)?.sources <= 2000;
                                let summary = store.corpus_summary(&ck, include_ids)?;
                                let panel_snapshot = if bool_field(&req_clone, "include_panel_snapshot", false) {
                                    Some(build_panel_snapshot(store.as_ref(), &ck, &req_clone)?)
                                } else {
                                    None
                                };
                                Ok(json!({
                                    "ok": true,
                                    "summary": summary,
                                    "panel_snapshot": panel_snapshot,
                                }))
                            }
                            "binding_resolve" => {
                                let root_sid = str_field(&req_clone, "root_session_id");
                                if let Some(b) = store.resolve_binding(&root_sid)? {
                                    let include_ids = store.corpus_stats(&b.corpus_key)?.sources <= 2000;
                                    let summary = store.corpus_summary(&b.corpus_key, include_ids)?;
                                    let (fresh_cfg, cfg_path) = load_config(&config_dir)
                                        .unwrap_or_else(|_| (cfg.clone(), config_dir.join("config.yaml")));
                                    Ok(json!({
                                        "ok": true,
                                        "bound": b.mode == "science",
                                        "corpus_key": b.corpus_key,
                                        "mode": b.mode,
                                        "summary": summary,
                                        "config": fresh_cfg,
                                        "config_path": cfg_path.to_string_lossy(),
                                    }))
                                } else {
                                    Ok(json!({ "ok": true, "bound": false }))
                                }
                            }
                            "binding_write" => {
                                let root_sid = str_field(&req_clone, "root_session_id");
                                let mode = opt_str(&req_clone, "mode").unwrap_or_else(|| String::from("science"));
                                let ck = corpus_key_from(&req_clone)?;
                                let b = store.write_binding(&root_sid, &mode, &ck)?;
                                Ok(json!({ "ok": true, "binding": b }))
                            }
                            "transcript_write" => {
                                let sid = str_field(&req_clone, "session_id");
                                let text = req_clone.get("text").and_then(Value::as_str).unwrap_or("");
                                let sha = str_field(&req_clone, "sha256");
                                let seq = opt_i64(&req_clone, "seq").unwrap_or(0);
                                store.write_transcript(&sid, text, &sha, seq)?;
                                Ok(json!({ "ok": true }))
                            }
                            "transcript_read" => {
                                let parent_sid = str_field(&req_clone, "parent_session_id");
                                let root_sid = str_field(&req_clone, "root_session_id");
                                let text = if !parent_sid.is_empty() {
                                    store.read_transcript(&parent_sid)?
                                } else {
                                    None
                                }
                                .or_else(|| {
                                    if !root_sid.is_empty() {
                                        store.read_transcript(&root_sid).ok().flatten()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_default();
                                Ok(json!({ "ok": true, "text": text }))
                            }
                            "verifier_pool" => {
                                let pool_act = str_field(&req_clone, "pool_action");
                                let root_sid = str_field(&req_clone, "root_session_id");
                                let ck = corpus_key_from(&req_clone)?;
                                let owner_sid = str_field(&req_clone, "owner_session_id");
                                let max_c = opt_i64(&req_clone, "max_concurrent").unwrap_or(-1);
                                let dec = match pool_act.as_str() {
                                    "submit" | "acquire" if !str_field(&req_clone, "source_id").is_empty() => {
                                        store.verifier_pool_submit(
                                            &root_sid,
                                            &ck,
                                            &str_field(&req_clone, "job_id"),
                                            &str_field(&req_clone, "source_id"),
                                            &owner_sid,
                                            &str_field(&req_clone, "child_session_id"),
                                            &str_field(&req_clone, "notes"),
                                            max_c,
                                        )?
                                    }
                                    "claim_next" | "acquire" => {
                                        store.verifier_pool_claim_next(&root_sid, &ck, &owner_sid, max_c)?
                                    }
                                    "release" => {
                                        store.verifier_pool_release(&root_sid, &str_field(&req_clone, "job_id"))?
                                    }
                                    "reconcile" => {
                                        let live = str_vec(&req_clone, "live_job_ids");
                                        store.verifier_pool_reconcile(&root_sid, &owner_sid, &live)?
                                    }
                                    "set_limit" => {
                                        let lim = opt_i64(&req_clone, "limit").unwrap_or(4);
                                        store.verifier_pool_set_limit(&root_sid, lim)?
                                    }
                                    _ => store.verifier_pool_status(&root_sid)?,
                                };
                                let source = if dec.action == "launch" && !dec.source_id.is_empty() {
                                    store.get_source(&ck, &dec.source_id)?
                                } else {
                                    None
                                };
                                let claimed = if let Some(ref c) = dec.claimed {
                                    let c_src = store.get_source(&ck, &c.source_id)?;
                                    vec![json!({
                                        "job_id": c.job_id,
                                        "source_id": c.source_id,
                                        "missing_source": c_src.is_none(),
                                        "source": c_src,
                                    })]
                                } else {
                                    Vec::new()
                                };
                                Ok(json!({
                                    "ok": true,
                                    "status": dec.action,
                                    "job_id": dec.job_id,
                                    "source_id": dec.source_id,
                                    "child_session_id": dec.child_session_id,
                                    "queue_position": dec.queue_position,
                                    "active_count": dec.active_count,
                                    "queued_count": dec.queued_count,
                                    "owner_has_queued": dec.owner_has_queued,
                                    "limit": dec.effective_limit,
                                    "max_concurrent": dec.effective_limit,
                                    "effective_limit": dec.effective_limit,
                                    "message": dec.message,
                                    "source": source,
                                    "claimed": claimed,
                                    "decision": dec,
                                }))
                            }
                            "list_sources" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let md = handle_list_sources(store.as_ref(), &ck, &req_clone)?;
                                Ok(json!({ "ok": true, "text": md }))
                            }
                            "get_source" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let sid = str_field(&req_clone, "source_id");
                                let preview = opt_i64(&req_clone, "tool_preview_chars")
                                    .unwrap_or(cfg.tool_preview_chars)
                                    .max(0) as usize;
                                let (md, is_err) = handle_get_source(store.as_ref(), &ck, &sid, preview)?;
                                Ok(json!({ "ok": !is_err, "is_error": is_err, "text": md }))
                            }
                            "search_corpus" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let md = handle_search_corpus(store.as_ref(), &blobs, &ck, &req_clone)?;
                                Ok(json!({ "ok": true, "text": md }))
                            }
                            "list_corpora" => {
                                let list = store.list_corpora()?;
                                let mut md = format!("# Saved Corpora in Project `{}` ({})\n\n", store.project_name(), list.len());
                                for c in &list {
                                    md.push_str(&format!(
                                        "- `{}`: {} sources ({} verified, {} full text), {} spans, {} notes (updated {})\n",
                                        c.corpus_key, c.sources, c.verified_sources, c.fulltext_sources, c.spans, c.notes, c.updated_at
                                    ));
                                }
                                Ok(json!({ "ok": true, "text": md, "corpora": list }))
                            }
                            "panel_snapshot" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let snap = build_panel_snapshot(store.as_ref(), &ck, &req_clone)?;
                                Ok(json!({ "ok": true, "panel_snapshot": snap }))
                            }
                            "panel_page" => {
                                let ck = corpus_key_from(&req_clone)?;
                                handle_panel_page(store.as_ref(), &ck, &req_clone)
                            }
                            "detail_snapshot" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let kind = str_field(&req_clone, "kind");
                                let item_id = str_field(&req_clone, "item_id");
                                let detail = build_detail_snapshot(store.as_ref(), &ck, &kind, &item_id)?;
                                Ok(json!({ "ok": true, "detail": detail }))
                            }
                            "get_source_for_reader" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let sid = str_field(&req_clone, "source_id");
                                let allow_abs = bool_field(&req_clone, "allow_abstract_only", false);
                                let max_chars = opt_i64(&req_clone, "max_reader_inline_chars")
                                    .unwrap_or(cfg.max_reader_inline_chars)
                                    .max(0) as usize;
                                let payload = handle_get_source_for_reader(
                                    store.as_ref(),
                                    &blobs,
                                    &ck,
                                    &sid,
                                    allow_abs,
                                    max_chars,
                                )?;
                                let src_rec = store.get_source(&ck, &sid)?;
                                let mut v = serde_json::to_value(&payload).map_err(|e| e.to_string())?;
                                if let Some(obj) = v.as_object_mut() {
                                    obj.insert(String::from("is_error"), json!(!payload.ok));
                                    if let Some(s) = src_rec {
                                        obj.insert(
                                            String::from("source"),
                                            serde_json::to_value(s).unwrap_or(Value::Null),
                                        );
                                    }
                                }
                                Ok(v)
                            }
                            "render_virtual_buffer" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let bid = str_field(&req_clone, "buffer_id");
                                let (text, found) = handle_render_virtual_buffer(store.as_ref(), &blobs, &ck, &bid)?;
                                Ok(json!({ "ok": true, "found": found, "text": text }))
                            }
                            "export_bibtex" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let target_ids = str_vec(&req_clone, "source_ids");
                                let sources = if target_ids.is_empty() {
                                    store.list_sources(&ck)?
                                } else {
                                    let mut seen = std::collections::BTreeSet::new();
                                    let mut v = Vec::new();
                                    for id in &target_ids {
                                        let resolved_sid = if id.starts_with("span_") {
                                            store
                                                .get_span(&ck, id)?
                                                .map(|sp| sp.source_id)
                                                .unwrap_or_default()
                                        } else {
                                            id.clone()
                                        };
                                        if !resolved_sid.is_empty()
                                            && seen.insert(resolved_sid.clone())
                                            && let Some(s) = store.get_source(&ck, &resolved_sid)?
                                        {
                                            v.push(s);
                                        }
                                    }
                                    v
                                };
                                let bib = generate_bibtex_document(&sources);
                                if let Some(ep) = opt_str(&req_clone, "export_path") {
                                    let cwd = str_field(&req_clone, "cwd");
                                    let dest = resolve_user_path(&ep, &cwd);
                                    if let Some(parent) = dest.parent() {
                                        let _ = fs::create_dir_all(parent);
                                    }
                                    fs::write(&dest, &bib)
                                        .map_err(|e| format!("write BibTeX '{}': {e}", dest.display()))?;
                                    Ok(json!({
                                        "ok": true,
                                        "count": sources.len(),
                                        "export_path": dest.to_string_lossy(),
                                        "bibtex": bib,
                                    }))
                                } else {
                                    Ok(json!({
                                        "ok": true,
                                        "count": sources.len(),
                                        "bibtex": bib,
                                    }))
                                }
                            }
                            "export_corpus_inspector" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let md = handle_export_corpus_inspector(store.as_ref(), &blobs, &ck, &cfg)?;
                                Ok(json!({ "ok": true, "markdown": md }))
                            }
                            "list_artifacts" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let sid = opt_str(&req_clone, "source_id");
                                let arts = if let Some(ref s) = sid {
                                    store.list_artifacts_for_source(&ck, s)?
                                } else {
                                    store.list_all_artifacts(&ck)?
                                };
                                Ok(json!({ "ok": true, "artifacts": arts }))
                            }
                            "plan_scan" => {
                                let ck = corpus_key_from(&req_clone)?;
                                handle_plan_scan(store.as_ref(), &ck, &req_clone)
                            }
                            "fetch_scan_batch" => {
                                let pid = str_field(&req_clone, "plan_id");
                                let lim = opt_i64(&req_clone, "limit").unwrap_or(8).max(1) as usize;
                                handle_fetch_scan_batch(store.as_ref(), &pid, lim)
                            }
                            "record_scan_result" => handle_record_scan_result(store.as_ref(), &req_clone),
                            "finalize_scan" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let pid = str_field(&req_clone, "plan_id");
                                let ro = bool_field(&req_clone, "rlm_readonly", false);
                                handle_finalize_scan(store.as_ref(), &ck, &pid, ro, &req_clone)
                            }
                            "cancel_scan_plan" => {
                                let pid = str_field(&req_clone, "plan_id");
                                store.set_scan_plan_status(&pid, "cancelled")?;
                                Ok(json!({ "ok": true }))
                            }
                            "mutate" => {
                                let ck = corpus_key_from(&req_clone)?;
                                let op_name = str_field(&req_clone, "op");
                                let payload = req_clone.get("payload").unwrap_or(&Value::Null);
                                let outcome = handle_mutate(
                                    store.as_ref(),
                                    &blobs,
                                    &ck,
                                    &op_name,
                                    payload,
                                    &req_clone,
                                    &cfg,
                                )?;
                                serde_json::to_value(outcome).map_err(|e| e.to_string())
                            }
                            other => Err(format!("unknown science.store action '{other}'")),
                        }
                    });
                    tokio::select! {
                        _ = cancel.cancelled() => return OpOutcome::Cancelled,
                        joined = handle => match joined {
                            Ok(r) => r,
                            Err(e) => Err(format!("store worker panicked: {e}")),
                        }
                    }
                }

                EFFECT_SCIENCE_SEARCH => {
                    let handles = match self.snapshot_handles() {
                        Ok(h) => h,
                        Err(e) => return OpOutcome::Failed(e),
                    };
                    let (store, blobs, cfg, _, _) = handles;
                    let ck = match corpus_key_from(&req) {
                        Ok(k) => k,
                        Err(e) => return OpOutcome::Failed(e),
                    };
                    let op_name = str_field(&req, "op");
                    let contact_email = opt_str(&req, "contact_email")
                        .unwrap_or_else(|| cfg.contact_email.clone());
                    let ingest = bool_field(&req, "ingest", true);
                    let extra_tags = str_vec(&req, "tags");

                    let search_res = match op_name.as_str() {
                        "search_doi" => {
                            let doi = str_field(&req, "doi");
                            let query = str_field(&req, "query");
                            let max_res = opt_i64(&req, "max_results").unwrap_or(20).clamp(1, 100) as usize;
                            run_doi_search(
                                &doi,
                                &query,
                                max_res,
                                opt_i64(&req, "year_from"),
                                opt_i64(&req, "year_to"),
                                &contact_email,
                                &cancel,
                            )
                            .await
                        }
                        _ => {
                            let mut queries = str_vec(&req, "queries");
                            if let Some(q) = opt_str(&req, "query")
                                && !queries.contains(&q)
                            {
                                queries.insert(0, q);
                            }
                            let providers = str_vec(&req, "sources");
                            let max_per = opt_i64(&req, "max_results_per_source")
                                .unwrap_or(25)
                                .clamp(1, 200) as usize;
                            let sort = opt_str(&req, "sort").unwrap_or_else(|| String::from("relevance"));
                            let weights = match parse_rerank_weights(opt_str(&req, "rerank_weights").as_deref()) {
                                Ok(w) => w,
                                Err(e) => return OpOutcome::Failed(e),
                            };
                            let snowball_ids = str_vec(&req, "snowball_from");
                            let snowball_dir = opt_str(&req, "snowball_direction")
                                .unwrap_or_else(|| String::from("both"));
                            let snowball_max = opt_i64(&req, "snowball_max_per_seed")
                                .unwrap_or(25)
                                .clamp(1, 100) as usize;

                            let store_r = Arc::clone(&store);
                            let ck_r = ck.clone();
                            let sb_ids = snowball_ids.clone();
                            let (corpus_sources, snowball_seeds) = tokio::task::spawn_blocking(move || {
                                let cs = store_r.list_sources(&ck_r).unwrap_or_default();
                                let seeds: Vec<_> = sb_ids
                                    .iter()
                                    .filter_map(|sid| store_r.get_source(&ck_r, sid).ok().flatten())
                                    .collect();
                                (cs, seeds)
                            })
                            .await
                            .unwrap_or_default();
                            let db_req = DbSearchRequest {
                                queries,
                                providers,
                                max_results_per_source: max_per,
                                year_from: opt_i64(&req, "year_from"),
                                year_to: opt_i64(&req, "year_to"),
                                sort,
                                rerank_weights: weights,
                                snowball_seeds,
                                snowball_direction: snowball_dir,
                                snowball_max_per_seed: snowball_max,
                                contact_email,
                                corpus_sources,
                            };
                            run_database_search(&db_req, &cancel).await
                        }
                    };

                    match search_res {
                        Err(e) if e == "cancelled" => return OpOutcome::Cancelled,
                        Err(e) => Err(e),
                        Ok(out) => {
                            let cancel_ingest = cancel.clone();
                            let store_w = Arc::clone(&store);
                            let blobs_w = Arc::clone(&blobs);
                            let ck_w = ck.clone();
                            let compress_text = cfg.blobs.compress_text;
                            let op_name_w = op_name.clone();
                            let handle = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                                let mut ingested_ids = BTreeMap::new();
                                let mut new_cnt = 0usize;
                                let mut dup_cnt = 0usize;
                                if ingest {
                                    for (idx, cand) in out.candidates.iter().enumerate() {
                                        if cancel_ingest.is_cancelled() {
                                            return Err(String::from("cancelled"));
                                        }
                                        if let Ok((sid, is_new)) = ingest_candidate_work(
                                            store_w.as_ref(),
                                            &blobs_w,
                                            &ck_w,
                                            cand,
                                            &extra_tags,
                                            compress_text,
                                        ) {
                                            if is_new {
                                                new_cnt += 1;
                                            } else {
                                                dup_cnt += 1;
                                            }
                                            ingested_ids.insert(idx, (sid, is_new));
                                        }
                                    }
                                }
                                let heading = if op_name_w == "search_doi" {
                                    "DOI / Crossref Lookup Results"
                                } else {
                                    "Scholarly Database Search Results"
                                };
                                let md = format_db_search_markdown(
                                    heading,
                                    &out.candidates,
                                    &ingested_ids,
                                    &out.warnings,
                                );
                                let mut summary_text = format!(
                                    "Found **{}** candidate work(s).",
                                    out.candidates.len()
                                );
                                if ingest {
                                    summary_text.push_str(&format!(
                                        " Ingested **{new_cnt}** new source(s) ({dup_cnt} already in corpus)."
                                    ));
                                }
                                if !out.warnings.is_empty() {
                                    summary_text.push_str(&format!(
                                        "\nWarnings: {}",
                                        out.warnings.join(" | ")
                                    ));
                                }
                                if !out.candidates.is_empty() {
                                    summary_text.push_str("\n\nTop results:");
                                    for (idx, cand) in out.candidates.iter().take(10).enumerate() {
                                        let yr = cand.year.map(|y| y.to_string()).unwrap_or_else(|| String::from("n.d."));
                                        let sid_tag = ingested_ids
                                            .get(&idx)
                                            .map(|(sid, is_new)| {
                                                if *is_new {
                                                    format!(" [{sid} new]")
                                                } else {
                                                    format!(" [{sid} existing]")
                                                }
                                            })
                                            .unwrap_or_default();
                                        let doi_bit = if cand.doi.is_empty() {
                                            String::new()
                                        } else {
                                            format!(" · DOI: {}", cand.doi)
                                        };
                                        summary_text.push_str(&format!(
                                            "\n{}.{sid_tag} ({yr}) {}{doi_bit}",
                                            idx + 1,
                                            cand.title
                                        ));
                                    }
                                    if out.candidates.len() > 10 {
                                        summary_text.push_str(&format!(
                                            "\n... and {} more in the full results scratch buffer.",
                                            out.candidates.len() - 10
                                        ));
                                    }
                                }
                                let include_ids = store_w.corpus_stats(&ck_w).map(|s| s.sources <= 2000).unwrap_or(true);
                                let summary = store_w.corpus_summary(&ck_w, include_ids).ok();
                                Ok(json!({
                                    "ok": true,
                                    "mutated": new_cnt > 0,
                                    "result_text": summary_text,
                                    "results_buffer_markdown": md,
                                    "candidate_count": out.candidates.len(),
                                    "ingested_new": new_cnt,
                                    "ingested_existing": dup_cnt,
                                    "warnings": out.warnings,
                                    "summary": summary,
                                }))
                            });
                            match handle.await {
                                Ok(Err(e)) if e == "cancelled" => return OpOutcome::Cancelled,
                                Ok(r) => r,
                                Err(e) => Err(format!("search ingest worker panicked: {e}")),
                            }
                        }
                    }
                }

                EFFECT_SCIENCE_FS => {
                    let handles = match self.snapshot_handles() {
                        Ok(h) => h,
                        Err(e) => return OpOutcome::Failed(e),
                    };
                    let (store, blobs, cfg, _, _) = handles;
                    let req_clone = req.clone();
                    let handle = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                        let ck = corpus_key_from(&req_clone)?;
                        let op_name = str_field(&req_clone, "op");
                        let payload = req_clone.get("payload").unwrap_or(&req_clone);
                        let outcome = handle_mutate(
                            store.as_ref(),
                            &blobs,
                            &ck,
                            &op_name,
                            payload,
                            &req_clone,
                            &cfg,
                        )?;
                        serde_json::to_value(outcome).map_err(|e| e.to_string())
                    });
                    tokio::select! {
                        _ = cancel.cancelled() => return OpOutcome::Cancelled,
                        joined = handle => match joined {
                            Ok(r) => r,
                            Err(e) => Err(format!("fs worker panicked: {e}")),
                        }
                    }
                }

                other => Err(format!("unsupported effect '{other}'")),
            };

            match res {
                Ok(v) => OpOutcome::Completed(v),
                Err(e) => OpOutcome::Failed(e),
            }
        })
    }

    fn close(&self, _mode: ShutdownMode) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}

#[tokio::main]
async fn main() {
    let driver = ScienceDriver::new();
    if let Err(e) = run_driver(driver).await {
        eprintln!("science-driver fatal error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use science_core::normalize::sha256_hex;

    #[test]
    fn end_to_end_driver_store_search_spans_artifacts_and_paging() {
        let dir = tempfile::tempdir().unwrap();
        let store: Arc<dyn CorpusStore> = Arc::new(
            SqliteCorpusStore::open(dir.path().join("science.db"), "proj", "wal").unwrap(),
        );
        let blobs: Arc<dyn BlobStore> = Arc::new(TieredBlobStore::new(
            LocalFsBlobStore::new(dir.path().join("blobs")).unwrap(),
            None,
        ));
        let mut cfg = ScienceConfig::default();
        cfg.blobs.track_binary_artifacts = true;

        // 1. Register source
        let reg = handle_mutate(
            store.as_ref(),
            &blobs,
            "my_corpus",
            "register_source",
            &json!({
                "title": "Neural Scaling Laws",
                "authors": "Kaplan et al.",
                "year": 2020,
                "doi": "10.48550/arXiv.2001.08361",
                "abstract": "Performance scales predictably with compute and dataset size.",
                "tags": ["scaling", "llm"],
                "pinned": true
            }),
            &json!({ "include_panel_snapshot": true }),
            &cfg,
        )
        .unwrap();
        assert!(reg.ok && reg.mutated);
        let snap = reg.panel_snapshot.unwrap();
        assert_eq!(snap.stats.sources, 1);
        assert_eq!(snap.stats.pinned_sources, 1);
        assert_eq!(snap.sources.items.len(), 1);

        // 2. Store fulltext + attach binary PDF artifact
        let pdf_path = dir.path().join("paper.pdf");
        fs::write(&pdf_path, b"%PDF-1.7 fake pdf content for test").unwrap();
        let ft_res = handle_mutate(
            store.as_ref(),
            &blobs,
            "my_corpus",
            "set_source_text",
            &json!({
                "source_id": "src_01",
                "kind": "fulltext",
                "text": "Introduction.\n\nWe observe power-law scaling across 7 orders of magnitude.\n\nConclusion.",
                "source_artifact_path": pdf_path.to_string_lossy(),
            }),
            &json!({}),
            &cfg,
        )
        .unwrap();
        assert!(ft_res.ok && ft_res.mutated);
        let src = store.get_source("my_corpus", "src_01").unwrap().unwrap();
        assert_eq!(src.access_tier, "full_text");
        assert_eq!(src.artifacts.len(), 1);
        assert_eq!(src.artifacts[0].media_type, "application/pdf");
        assert_eq!(src.artifacts[0].sha256, sha256_hex(b"%PDF-1.7 fake pdf content for test"));

        // 3. Attribute span with paragraph expansion
        let sp_res = handle_mutate(
            store.as_ref(),
            &blobs,
            "my_corpus",
            "attribute_span",
            &json!({
                "source_id": "src_01",
                "claim": "Power-law scaling holds across 7 orders",
                "quote": "power-law scaling across 7 orders",
                "expand_paragraphs": true
            }),
            &json!({}),
            &cfg,
        )
        .unwrap();
        assert!(sp_res.ok && sp_res.mutated);

        // 4. Search corpus
        let hit = handle_search_corpus(
            store.as_ref(),
            &blobs,
            "my_corpus",
            &json!({ "pattern": "7 orders", "literal": true }),
        )
        .unwrap();
        assert!(hit.contains("ref_src_01_fulltext"));

        // 5. Server-side panel page filter
        let page_val = handle_panel_page(
            store.as_ref(),
            "my_corpus",
            &json!({
                "widget_id": "sources_table",
                "page": { "query": "kaplan", "sort_col": "year", "sort_dir": "desc", "offset": 0, "limit": 50 }
            }),
        )
        .unwrap();
        assert_eq!(page_val["page"]["total_matched"], json!(1));
        assert!(page_val["top_detail"]["found"].as_bool().unwrap());
    }
}

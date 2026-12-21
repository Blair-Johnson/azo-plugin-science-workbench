use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use science_core::model::{
    ReaderRunRecord, ResearchNoteRecord, SourceRecord, SpanRecord, VerificationEvent,
    compute_access_tier, normalize_claim_status, normalize_verification_status,
};
use science_core::normalize::{
    clean_local_path, count_lines, normalize_tags, sanitize_field_value, source_id_sort_key,
    validate_corpus_segment,
};
use serde_json::Value;

use crate::blob::{BlobStore, validate_sha256_hex};
use crate::store::{CorpusStore, now_iso8601};

/// Automatically and idempotently migrates legacy Python-driver on-disk files under
/// `<project_plugin_dir>/` (`corpora/*/manifest.json`, `corpora/*/blobs/*.txt`,
/// `bindings/*.json`, `transcripts/*.md`) into `store` + `blobs` without modifying
/// or deleting any legacy files.
pub fn migrate_legacy_project_if_needed(
    project_plugin_dir: &Path,
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    compress_text: bool,
) -> Result<usize, String> {
    let mut migrated = 0usize;

    // 1. Legacy corpora/<corpus_key>/manifest.json + blobs/*.txt
    let corpora_dir = project_plugin_dir.join("corpora");
    if corpora_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&corpora_dir)
    {
        for entry in entries.flatten() {
            let cdir = entry.path();
            if !cdir.is_dir() {
                continue;
            }
            let manifest_path = cdir.join("manifest.json");
            if !manifest_path.is_file() {
                continue;
            }
            let Some(dir_name) = cdir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Ok(corpus_key) = validate_corpus_segment(dir_name, "corpus_key") else {
                continue;
            };
            let marker = format!("legacy_corpus:{corpus_key}");
            if store.is_legacy_migrated(&marker)? {
                continue;
            }
            // Don't overwrite if the new SQLite store already has sources for this corpus
            let existing_stats = store.corpus_stats(&corpus_key)?;
            if existing_stats.sources > 0 || existing_stats.spans > 0 || existing_stats.notes > 0 {
                store.mark_legacy_migrated(&marker)?;
                continue;
            }
            match migrate_single_manifest(&cdir, &corpus_key, store, blobs, compress_text) {
                Ok(()) => {
                    store.mark_legacy_migrated(&marker)?;
                    migrated += 1;
                }
                Err(e) => {
                    eprintln!("science-storage: legacy migration of corpus '{corpus_key}' failed: {e}");
                    let _ = store.clear_corpus_contents(&corpus_key);
                }
            }
        }
    }

    // 2. Legacy bindings/<root_session_id>.json
    let bindings_dir = project_plugin_dir.join("bindings");
    if bindings_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&bindings_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = p.file_stem().and_then(|n| n.to_str()) else {
                continue;
            };
            let marker = format!("legacy_binding:{stem}");
            if store.is_legacy_migrated(&marker)? {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&p)
                && let Ok(val) = serde_json::from_str::<Value>(&raw)
            {
                let mode = val.get("mode").and_then(Value::as_str).unwrap_or("");
                let root_sid = val
                    .get("root_session_id")
                    .and_then(Value::as_str)
                    .unwrap_or(stem);
                let ckey = val
                    .get("corpus_key")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(root_sid);
                if mode == "science"
                    && store.resolve_binding(root_sid)?.is_none()
                    && let Ok(valid_key) = validate_corpus_segment(ckey, "corpus_key")
                {
                    match store.write_binding(root_sid, "science", &valid_key) {
                        Ok(_) => {
                            migrated += 1;
                            store.mark_legacy_migrated(&marker)?;
                        }
                        Err(e) => {
                            eprintln!("science-storage: legacy binding migration '{stem}' failed: {e}");
                        }
                    }
                } else {
                    store.mark_legacy_migrated(&marker)?;
                }
            } else {
                store.mark_legacy_migrated(&marker)?;
            }
        }
    }

    // 3. Legacy transcripts/<session_id>.md
    let transcripts_dir = project_plugin_dir.join("transcripts");
    if transcripts_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&transcripts_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(sid) = p.file_stem().and_then(|n| n.to_str()) else {
                continue;
            };
            let marker = format!("legacy_transcript:{sid}");
            if store.is_legacy_migrated(&marker)? {
                continue;
            }
            if store.read_transcript(sid)?.is_none()
                && let Ok(text) = fs::read_to_string(&p)
            {
                let sha = science_core::normalize::sha256_hex(text.as_bytes());
                match store.write_transcript(sid, &text, &sha, 0) {
                    Ok(()) => {
                        migrated += 1;
                        store.mark_legacy_migrated(&marker)?;
                    }
                    Err(e) => {
                        eprintln!("science-storage: legacy transcript migration '{sid}' failed: {e}");
                    }
                }
            } else {
                store.mark_legacy_migrated(&marker)?;
            }
        }
    }

    Ok(migrated)
}

fn j_str(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn j_opt_i64(v: &Value, key: &str) -> Option<i64> {
    let field = v.get(key)?;
    field
        .as_i64()
        .or_else(|| field.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

fn j_str_vec(v: &Value, key: &str) -> Vec<String> {
    match v.get(key) {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn ingest_legacy_blob(
    cdir: &Path,
    blob_rel: &str,
    declared_sha: &str,
    blobs: &Arc<dyn BlobStore>,
    compress_text: bool,
) -> Option<(String, String, i64, i64)> {
    let rel = blob_rel.trim();
    let mut candidates = Vec::new();
    if let Some(rest) = rel.strip_prefix("blobs/") {
        let lower_stem = rest.strip_suffix(".txt").unwrap_or("").to_ascii_lowercase();
        if lower_stem.len() == 64 && validate_sha256_hex(&lower_stem).is_ok() {
            candidates.push(cdir.join("blobs").join(rest));
            candidates.push(cdir.join("blobs").join(format!("{lower_stem}.txt")));
        }
    }
    let dec_lc = declared_sha.trim().to_ascii_lowercase();
    if dec_lc.len() == 64 && validate_sha256_hex(&dec_lc).is_ok() {
        candidates.push(cdir.join("blobs").join(format!("{dec_lc}.txt")));
        candidates.push(cdir.join("blobs").join(format!("{}.txt", declared_sha.trim())));
    }
    let text = candidates.into_iter().find_map(|p| fs::read_to_string(&p).ok())?;
    let put = blobs.put_bytes(text.as_bytes(), compress_text).ok()?;
    let chars = text.chars().count() as i64;
    let lines = count_lines(&text);
    Some((text, put.sha256, chars, lines))
}

fn migrate_single_manifest(
    cdir: &Path,
    corpus_key: &str,
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    compress_text: bool,
) -> Result<(), String> {
    let raw = fs::read_to_string(cdir.join("manifest.json"))
        .map_err(|e| format!("read legacy manifest: {e}"))?;
    let val: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse legacy manifest: {e}"))?;
    store.ensure_corpus(corpus_key)?;

    // Migrate sources in deterministic ID order
    if let Some(sources_map) = val.get("sources").and_then(Value::as_object) {
        let mut keys: Vec<String> = sources_map.keys().cloned().collect();
        keys.sort_by_key(|k| source_id_sort_key(k));
        for sid in keys {
            let Some(sv) = sources_map.get(&sid) else {
                continue;
            };
            let title = {
                let t = j_str(sv, "title");
                if t.is_empty() {
                    String::from("(Untitled)")
                } else {
                    t
                }
            };
            let raw_status = {
                let vs = j_str(sv, "verification_status");
                if vs.is_empty() { j_str(sv, "status") } else { vs }
            };
            let mut abstract_text = j_str(sv, "abstract");
            let mut abstract_sha = j_str(sv, "abstract_sha256");
            let mut abstract_chars = j_opt_i64(sv, "abstract_chars").unwrap_or(0);
            let mut abstract_lines = j_opt_i64(sv, "abstract_lines").unwrap_or(0);
            let abs_rel = j_str(sv, "abstract_blob_rel");
            if let Some((txt, sha, ch, ln)) =
                ingest_legacy_blob(cdir, &abs_rel, &abstract_sha, blobs, compress_text)
            {
                if abstract_text.is_empty() {
                    abstract_text = txt;
                }
                abstract_sha = sha;
                abstract_chars = ch;
                abstract_lines = ln;
            } else if !abstract_text.is_empty()
                && let Ok(put) = blobs.put_bytes(abstract_text.as_bytes(), compress_text)
            {
                abstract_sha = put.sha256;
                abstract_chars = abstract_text.chars().count() as i64;
                abstract_lines = count_lines(&abstract_text);
            }

            let mut fulltext_sha = j_str(sv, "fulltext_sha256");
            let mut fulltext_chars = j_opt_i64(sv, "fulltext_chars").unwrap_or(0);
            let mut fulltext_lines = j_opt_i64(sv, "fulltext_lines").unwrap_or(0);
            let ft_rel = j_str(sv, "fulltext_blob_rel");
            if let Some((_txt, sha, ch, ln)) =
                ingest_legacy_blob(cdir, &ft_rel, &fulltext_sha, blobs, compress_text)
            {
                fulltext_sha = sha;
                fulltext_chars = ch;
                fulltext_lines = ln;
            } else if !fulltext_sha.is_empty() && !blobs.exists_local(&fulltext_sha) {
                // Legacy fulltext blob is missing on disk; do not claim full_text tier for a missing blob.
                fulltext_sha.clear();
                fulltext_chars = 0;
                fulltext_lines = 0;
            }

            let mut fields = BTreeMap::new();
            if let Some(fobj) = sv.get("fields").and_then(Value::as_object) {
                for (k, v) in fobj {
                    let kt = k.trim();
                    if !kt.is_empty() && !kt.starts_with('_') {
                        fields.insert(kt.to_string(), sanitize_field_value(v, 0));
                    }
                }
            }

            let mut verification_log = Vec::new();
            if let Some(arr) = sv.get("verification_log").and_then(Value::as_array) {
                for ev in arr {
                    verification_log.push(VerificationEvent {
                        id: 0,
                        timestamp: j_str(ev, "timestamp"),
                        status: normalize_verification_status(&j_str(ev, "status")),
                        access_tier: j_str(ev, "access_tier"),
                        actor: j_str(ev, "actor"),
                        reason: j_str(ev, "reason"),
                        changed_fields: j_str_vec(ev, "changed_fields"),
                        sources_consulted: j_str_vec(ev, "sources_consulted"),
                        blob_sha256: j_str(ev, "blob_sha256"),
                    });
                }
            }

            let mut reader_log = Vec::new();
            if let Some(arr) = sv.get("reader_log").and_then(Value::as_array) {
                for rr in arr {
                    reader_log.push(ReaderRunRecord {
                        id: 0,
                        timestamp: j_str(rr, "timestamp"),
                        job_id: j_str(rr, "job_id"),
                        status: {
                            let s = j_str(rr, "status");
                            if s.is_empty() { String::from("completed") } else { s }
                        },
                        buffer_kind: {
                            let b = j_str(rr, "buffer_kind");
                            if b.is_empty() { String::from("fulltext") } else { b }
                        },
                        question_count: j_opt_i64(rr, "question_count").unwrap_or(0),
                        buffer_id: j_str(rr, "buffer_id"),
                        summary: j_str(rr, "summary"),
                        error: j_str(rr, "error"),
                    });
                }
            }

            let access_tier = compute_access_tier(&fulltext_sha, &abstract_sha, &abstract_text);
            let mut src = SourceRecord {
                id: sid.clone(),
                title,
                authors: j_str(sv, "authors"),
                year: j_opt_i64(sv, "year"),
                venue: j_str(sv, "venue"),
                url: j_str(sv, "url"),
                doi: j_str(sv, "doi"),
                local_path: clean_local_path(&j_str(sv, "local_path")),
                abstract_text,
                findings: j_str(sv, "findings"),
                tags: normalize_tags(&j_str_vec(sv, "tags")),
                fields,
                verification_status: normalize_verification_status(&raw_status),
                access_tier,
                source_format: j_str(sv, "source_format"),
                abstract_sha256: abstract_sha,
                abstract_chars,
                abstract_lines,
                fulltext_sha256: fulltext_sha,
                fulltext_chars,
                fulltext_lines,
                verification_sources: j_str_vec(sv, "verification_sources"),
                verification_summary: j_str(sv, "verification_summary"),
                verification_log,
                reader_log,
                last_reader_session_id: j_str(sv, "last_reader_session_id"),
                last_reader_text_sha256: j_str(sv, "last_reader_text_sha256"),
                last_reader_buffer: j_str(sv, "last_reader_buffer"),
                pinned: sv.get("pinned").and_then(Value::as_bool).unwrap_or(false),
                citations: j_opt_i64(sv, "citations"),
                notes: j_str(sv, "notes"),
                created_at: {
                    let ca = j_str(sv, "created_at");
                    if ca.is_empty() { now_iso8601() } else { ca }
                },
                updated_at: now_iso8601(),
                row_version: 1,
                artifacts: Vec::new(),
            };
            store.insert_source(corpus_key, &mut src)?;
        }
    }

    // Migrate spans
    let span_buffers = val.get("span_buffers").and_then(Value::as_object);
    if let Some(spans_map) = val.get("spans").and_then(Value::as_object) {
        let mut keys: Vec<String> = spans_map.keys().cloned().collect();
        keys.sort_by_key(|k| source_id_sort_key(k));
        for spid in keys {
            let Some(spv) = spans_map.get(&spid) else {
                continue;
            };
            let source_id = j_str(spv, "source_id");
            if source_id.is_empty() || store.get_source(corpus_key, &source_id)?.is_none() {
                continue;
            }
            let verifier_notes = {
                let vn = j_str(spv, "verifier_notes");
                if vn.is_empty() {
                    j_str(spv, "verification_rationale")
                } else {
                    vn
                }
            };
            let mode = {
                let m = j_str(spv, "mode");
                if m.is_empty() { String::from("regex_buffer") } else { m }
            };
            let raw_buf = if mode == "exact_file" {
                span_buffers
                    .and_then(|m| m.get(&format!("scispan_{spid}")))
                    .and_then(Value::as_str)
                    .map(String::from)
            } else {
                None
            };
            let mut span = SpanRecord {
                id: spid.clone(),
                source_id,
                claim: j_str(spv, "claim"),
                quote: j_str(spv, "quote"),
                location: j_str(spv, "location"),
                mode,
                target_buffer: j_str(spv, "target_buffer"),
                start_regex: j_str(spv, "start_regex"),
                end_regex: j_str(spv, "end_regex"),
                occurrence: j_opt_i64(spv, "occurrence"),
                buffer_sha256: j_str(spv, "buffer_sha256"),
                match_status: {
                    let ms = j_str(spv, "match_status");
                    if ms.is_empty() { String::from("matched") } else { ms }
                },
                stale_reason: j_str(spv, "stale_reason"),
                char_start: j_opt_i64(spv, "char_start"),
                char_end: j_opt_i64(spv, "char_end"),
                file_path: spv
                    .get("file_path")
                    .and_then(Value::as_str)
                    .map(String::from),
                file_sha256: spv
                    .get("file_sha256")
                    .and_then(Value::as_str)
                    .map(String::from),
                byte_start: j_opt_i64(spv, "byte_start"),
                byte_end: j_opt_i64(spv, "byte_end"),
                line_start: j_opt_i64(spv, "line_start"),
                line_end: j_opt_i64(spv, "line_end"),
                verification_status: normalize_claim_status(&j_str(spv, "verification_status")),
                verifier_notes,
                created_at: {
                    let ca = j_str(spv, "created_at");
                    if ca.is_empty() { now_iso8601() } else { ca }
                },
                raw_buffer_json: raw_buf,
            };
            store.insert_span(corpus_key, &mut span)?;
        }
    }

    // Migrate notes
    if let Some(notes_map) = val.get("notes").and_then(Value::as_object) {
        let mut keys: Vec<String> = notes_map.keys().cloned().collect();
        keys.sort_by_key(|k| source_id_sort_key(k));
        for nid in keys {
            let Some(nv) = notes_map.get(&nid) else {
                continue;
            };
            let mut valid_sids = Vec::new();
            for sid in j_str_vec(nv, "source_ids") {
                if store.get_source(corpus_key, &sid)?.is_some() {
                    valid_sids.push(sid);
                }
            }
            let mut note = ResearchNoteRecord {
                id: nid.clone(),
                title: j_str(nv, "title"),
                body: j_str(nv, "body"),
                source_ids: valid_sids,
                created_at: {
                    let ca = j_str(nv, "created_at");
                    if ca.is_empty() { now_iso8601() } else { ca }
                },
            };
            store.insert_note(corpus_key, &mut note)?;
        }
    }

    store.set_corpus_counters(
        corpus_key,
        j_opt_i64(&val, "cas_version"),
        j_opt_i64(&val, "next_source_num"),
        j_opt_i64(&val, "next_span_num"),
        j_opt_i64(&val, "next_note_num"),
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blob::{LocalFsBlobStore, TieredBlobStore};
    use crate::store::{SqliteCorpusStore, read_source_tracked_text};
    use science_core::normalize::sha256_hex;
    use serde_json::json;

    #[test]
    fn migrates_legacy_manifest_blobs_and_bindings_idempotently() {
        let dir = tempfile::tempdir().unwrap();
        let proj = dir.path();
        let cdir = proj.join("corpora").join("lit_review_test");
        fs::create_dir_all(cdir.join("blobs")).unwrap();
        fs::create_dir_all(proj.join("bindings")).unwrap();

        let fulltext = "Section 1: Scaling laws hold across modalities.\n";
        let ft_sha = sha256_hex(fulltext.as_bytes());
        fs::write(cdir.join("blobs").join(format!("{ft_sha}.txt")), fulltext).unwrap();

        let manifest = json!({
            "schema": "azo.science-corpus",
            "version": 2,
            "cas_version": 7,
            "corpus_key": "lit_review_test",
            "sources": {
                "src_01": {
                    "id": "src_01",
                    "title": "Scaling Laws for Generative Modeling",
                    "authors": "Henighan et al.",
                    "year": 2020,
                    "doi": "10.48550/arXiv.2010.14701",
                    "abstract": "We study empirical scaling laws.",
                    "fulltext_sha256": ft_sha,
                    "fulltext_blob_rel": format!("blobs/{ft_sha}.txt"),
                    "verification_status": "verified",
                    "tags": ["scaling", "llm"],
                    "pinned": true
                }
            },
            "spans": {
                "span_01": {
                    "id": "span_01",
                    "source_id": "src_01",
                    "claim": "Scaling holds",
                    "quote": "Scaling laws hold across modalities.",
                    "mode": "regex_buffer",
                    "target_buffer": "fulltext",
                    "start_regex": "Scaling",
                    "end_regex": "modalities\\.",
                    "verification_status": "supported"
                }
            },
            "notes": {
                "note_01": {
                    "id": "note_01",
                    "title": "Synthesis",
                    "body": "See [src_01] and [span_01].",
                    "source_ids": ["src_01"]
                }
            }
        });
        fs::write(cdir.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap())
            .unwrap();
        fs::write(
            proj.join("bindings").join("root_sess_1.json"),
            serde_json::to_string(&json!({
                "mode": "science",
                "root_session_id": "root_sess_1",
                "corpus_key": "lit_review_test"
            }))
            .unwrap(),
        )
        .unwrap();

        let store = SqliteCorpusStore::open(proj.join("science.db"), "proj", "wal").unwrap();
        let blobs: Arc<dyn BlobStore> = Arc::new(TieredBlobStore::new(
            LocalFsBlobStore::new(proj.join("blobs")).unwrap(),
            None,
        ));

        let n1 = migrate_legacy_project_if_needed(proj, &store, &blobs, true).unwrap();
        assert_eq!(n1, 2); // 1 corpus + 1 binding
        // Idempotent second run
        let n2 = migrate_legacy_project_if_needed(proj, &store, &blobs, true).unwrap();
        assert_eq!(n2, 0);

        let src = store.get_source("lit_review_test", "src_01").unwrap().unwrap();
        assert_eq!(src.title, "Scaling Laws for Generative Modeling");
        assert!(src.pinned);
        assert_eq!(src.access_tier, "full_text");
        let ft = read_source_tracked_text(&blobs, &src, "fulltext").unwrap().unwrap();
        assert_eq!(ft, fulltext);
        let binding = store.resolve_binding("root_sess_1").unwrap().unwrap();
        assert_eq!(binding.corpus_key, "lit_review_test");
        assert_eq!(store.list_spans("lit_review_test").unwrap().len(), 1);
        assert_eq!(store.list_notes("lit_review_test").unwrap().len(), 1);
    }
}

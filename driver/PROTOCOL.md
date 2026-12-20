# Science Workbench IPC Driver Protocol (`driver/ipc_driver.py`)

This document specifies the exact wire protocol and JSON request/response schemas for the
standalone Science Workbench Python IPC driver (`scripts/run-driver.sh` → `python -u -m driver.ipc_driver`).
It is designed to be consumed directly by the `azo-rs` Rust/WASM plugin (Part 2) via
`azo-plugin-host`'s **Async IPC Driver Protocol v1**.

---

## 1. Transport, Process Lifecycle & Environment

- **Framing:** Newline-delimited JSON-RPC 2.0 (NDJSON) over `stdin` / `stdout` (strict UTF-8, single-line compact JSON, max 16 MiB per line). Diagnostics go strictly to `stderr`.
- **Entrypoint:** `scripts/run-driver.sh` (scrubs host Python/Conda env vars, sets `PYTHONPATH`, runs private `.pixi/envs/default/bin/python -u -m driver.ipc_driver`).
- **Concurrency:** Dual `ThreadPoolExecutor`s:
  - **CAS/Disk Pool** (`science-cas`, 4 workers): `cas_sync`, `cas_mutate`, `query`, `verifier_pool`, `binding`, `transcript`, `config`, `clip_span`.
  - **HTTP Pool** (`science-http`, 4 workers): `db_search` (slow OpenAlex/arXiv/Crossref/DataCite calls and arXiv rate-limit sleeps never block local CAS/query/config ops).
- **Environment Variables** (all injected by `azo-plugin-host` and used as defaults when omitted in requests):
  - `AZO_PLUGIN_STATE_ROOT` — root state directory (`<state_root>/projects/<project>/plugins/science-workbench/...`)
  - `AZO_PLUGIN_PROJECT` — active project slug (defaults to `"default"`)
  - `AZO_PLUGIN_CONFIG_DIR` — plugin config directory containing `config.yaml` (fallback: `<state_root>/plugin-configs/science-workbench`)
  - `AZO_PLUGIN_SCRATCH_DIR` — private `0o700` scratch directory
  - `OPENALEX_API_KEY` — optional user env var for OpenAlex personal quota + cursor paging (never written to `config.yaml`)

### IPC Driver Protocol v1 Handshake & Control Messages

| Direction | Kind | Method | Params / Result |
|---|---|---|---|
| Host → Driver | Request | `initialize` | params: `{"protocol_version": 1, "session_id": "...", "driver_id": "...", "effects": [...], "posts": [...]}`<br>result: `{"protocol_version": 1, "effects": ["science.corpus.cas_sync", ...]}` |
| Host → Driver | Notification | `driver/start` | params: `{}` |
| Host → Driver | Request | `driver/execute` | params: `{"op_id": "<str>", "effect_id": "<str>", "req": { ... }}`<br>result: `{"ok": true}` (or JSON-RPC `error` on invalid effect/params) |
| Driver → Host | Notification | `driver/progress` | params: `{"op_id": "<str>", "effect_id": "<str>", "item": { ... }}` |
| Driver → Host | Notification | `driver/terminal` | params: `{"op_id": "<str>", "effect_id": "<str>", "outcome": IoOutcome}` |
| Host → Driver | Notification | `driver/cancel` | params: `{"op_id": "<str>", "effect_id": "<str>"}` |
| Host → Driver | Request | `driver/reconcile` | params: `{"ops": [{"op_id": "...", "effect_id": "...", "cancelling": false}], "timeout_ms": 15000}`<br>result: `{"results": [{"op_id": "...", "status": "still_active"|"terminal"|"interrupted", "outcome"?: IoOutcome}]}` |
| Host → Driver | Notification | `driver/close` | params: `{"mode": "leave"|"terminate"}` (shuts down pools immediately and exits `0` within grace window) |

### `IoOutcome` JSON Encoding (matches `azo_plugin_contracts::decode_io_outcome_json`)
- Completed: `{"status": "completed", "res": <object>}`
- Failed: `{"status": "failed", "error": "<message>", "source": "driver"}`
- Cancelled: `{"status": "cancelled"}`
- Interrupted: `{"status": "interrupted"}`

### Error Convention
- **Domain/validation errors** (e.g. unknown `source_id`, bad `where` syntax, regex no-match, protected batch removal, binary PDF passed to `set_source_text`) settle as `IoOutcome::Completed` with `{"is_error": true, "result_text": "ERROR: ..."}` (or `"text": "ERROR: ..."` for `query`), preserving exact agent-facing error text.
- **Unexpected driver/protocol errors** (malformed request, unknown effect/op, unexpected I/O failure) settle as `IoOutcome::Failed` (`source: "driver"`).

---

## 2. Registered Effect IDs (9 Total)

Exact effect list reported during `initialize` (must match `plugin.toml` driver `effects`):

1. `science.corpus.cas_sync`
2. `science.corpus.cas_mutate`
3. `science.corpus.query`
4. `science.corpus.db_search`
5. `science.corpus.verifier_pool`
6. `science.corpus.binding`
7. `science.corpus.transcript`
8. `science.corpus.config`
9. `science.corpus.clip_span`

### Common Optional Request Fields
Every corpus-scoped effect accepts optional overrides (falling back to env vars / `"default"`):
- `state_root?: string`
- `project_name?: string` (alias: `project`)
- `corpus_key?: string` (defaults to `"default"`)
- `config_dir?: string`

### Common Compact `summary` Object
Returned by `cas_sync`, `cas_mutate`, `db_search`, and `binding(resolve)` so the WASM plugin can
refresh citation auto-linking ID sets and status badges without transferring full manifests or blobs:
```json
{
  "corpus_key": "sess_abc",
  "cas_version": 5,
  "stats": {
    "sources": 12,
    "verified_sources": 4,
    "verifying_sources": 1,
    "fulltext_sources": 3,
    "pinned_sources": 2,
    "spans": 7,
    "supported_spans": 5,
    "disputed_spans": 1,
    "stale_spans": 0,
    "notes": 2
  },
  "source_ids": ["src_01", "src_02"],
  "span_ids": ["span_01"],
  "note_ids": ["note_01"]
}
```

---

## 3. Effect Schemas

### 3.1 `science.corpus.cas_sync`
Read-through CAS sync with optional legacy pre-CAS migration, delta blobs, virtual buffer rendering,
parent transcript mirroring, and `ui:panels-v1` panel data generation.

**Request:**
```json
{
  "corpus_key": "sess_01",
  "known_version": 0,
  "known_blob_shas": {"ref_src_01_fulltext": "<sha256>"},
  "seed_manifest": null,
  "seed_blobs": {},
  "mirror_transcript_session_id": "",
  "mirror_transcript_text": "",
  "include_manifest": true,
  "include_blobs": true,
  "include_panel_data": false,
  "active_view": "split",
  "active_sources_tab": "sources",
  "active_catalog_tab": "all",
  "opened_seq": 1,
  "focus_sources": false,
  "focus_catalog": true,
  "active_jobs": {},
  "panels": ["science.sources", "science.catalog"],
  "render_buffers": ["science_sources", "ref_src_01_abstract"]
}
```

**Response:**
```json
{
  "status": "complete",
  "exists": true,
  "unchanged": false,
  "corpus_key": "sess_01",
  "cas_version": 3,
  "summary": { "...": "..." },
  "removed_buffers": [],
  "manifest": { "...": "present when changed && include_manifest" },
  "blobs": {"ref_src_01_abstract": "..."},
  "rendered_buffers": {"science_sources": "# Science Workbench Sources Index..."},
  "panel_data": { "...": "present when include_panel_data=true" }
}
```

---

### 3.2 `science.corpus.cas_mutate`
Executes an atomic CAS mutation under `.corpus.lock` with delta-blob persistence, substantive-edit
verification downgrade, and automatic regex-span revalidation.

**Request:**
```json
{
  "corpus_key": "sess_01",
  "op": "<op_name>",
  "payload": { ... },
  "max_span_chars": 16000,
  "expected_version": null,
  "known_blob_shas": {},
  "include_manifest": false,
  "include_blobs": false,
  "include_panel_data": false,
  "active_view": "split",
  "active_sources_tab": "sources",
  "active_catalog_tab": "all",
  "opened_seq": 0,
  "active_jobs": {}
}
```

**Supported `op` values:**
- `register_source` — `payload`: `{title, authors?, year?, venue?, url?, doi?, local_path?, abstract?, findings?, tags?, pinned?, citations?, notes?}`
- `update_source` — single (`source_id`) OR batch (`source_ids` | `where`); `payload`: `{source_id?, source_ids?, where?, dry_run?, verification_status?, status_reason?, pinned?, notes?, append_notes?, findings?, append_findings?, tags?, add_tags?, remove_tags?, fields?, clear_fields?, citations?, title?, authors?, year?, venue?, doi?, url?, local_path?, abstract?}`
- `set_source_text` — `payload`: `{source_id, kind: "fulltext"|"abstract", text? | path?, cwd?, source_format?, reason?, ocr_command?, pdf_text_command?}` (validates & rejects binary PDFs/NUL files before locking!)
- `remove_source` — single (`source_id`) OR batch (`source_ids` | `where`); `payload`: `{source_id?, source_ids?, where?, dry_run?, force?}` (protects `verified`/`partial`/`verifying` or span/note-linked sources unless `force: true`)
- `attribute_span` — `payload`: `{source_id, claim, quote? | (start_text + end_text) | (start_regex + end_regex) | (path + prefix + suffix, cwd?), expand_paragraphs?, target_buffer?: "fulltext"|"abstract", occurrence?, location?}`
- `update_claim_status` — `payload`: `{span_id, verification_status: "unverified"|"supported"|"disputed", verifier_notes?}`
- `add_research_note` — `payload`: `{title, body, source_ids?: ["src_01"]}`
- `save_corpus` — `payload`: `{target_corpus_key: "..."}` (snapshots active corpus + all blobs)
- `import_corpus` (alias: `apply_import`) — `payload`: `{source_corpus_key, mode?: "merge"|"replace"}`
- `ingest_verification` — `payload`: `{source_id, job_id?, outcome?: "complete"|"failed", verification_status?, reason?, sources_consulted?, source_format?, content_matches_metadata?, canonical_metadata?, acquired_abstract?, acquired_fulltext?, fulltext_path?, cwd?, ocr_command?, pdf_text_command?, fallback_status?}`
- `record_reader_run` (alias: `append_reader_log`) — `payload`: `{source_id, job_id, status?, buffer_kind?, question_count?, buffer_id?, summary?, error?, child_session_id?, text_sha256?}`
- `save_scan_fields` (alias: `batch_tag_sources`) — `payload`: `{source_ids?, add_tags?, fields_by_source?: {"src_01": {...}}, field_prefix?}`
- `batch_ingest_sources` — `payload`: `{candidates: [...], tags?, ingest?: true}`
- `populate_demo` — `payload`: `{}` (idempotently populates scaling-laws demo sources, spans, and notes)
- `panel_mutation` — `payload`: `{action: "toggle_pin"|"cycle_status"|"set_source_status"|"set_span_status"|"delete_sources"|"delete_spans", target_ids: [...], status?, statuses?, actor?, reason?}`
- Top-level panel aliases: `toggle_pin`, `cycle_verification`, `set_source_status`, `set_span_status`, `delete_sources`, `delete_spans`, `delete_span_buffer` (accepts `target_ids`, `source_id`, `span_id`, or `buffer_id`).

**Response:**
```json
{
  "status": "complete",
  "mutated": true,
  "is_error": false,
  "result_text": "Registered [src_01] (unverified, access=abstract_only | buffer=ref_src_01_abstract)",
  "corpus_key": "sess_01",
  "cas_version": 2,
  "summary": { "...": "..." },
  "removed_buffers": [],
  "extra": {"source_id": "src_01", "duplicate": false}
}
```
(If `expected_version` mismatches on disk, returns `{"status": "conflict", "expected_version": N, "actual_version": M, "corpus_key": "..."}`.)

---

### 3.3 `science.corpus.query`
Read-only queries, rendering, exports, and abstract-scan planning/validation/formatting.
Arguments can be passed either top-level or nested under `"args": { ... }`.

**Actions:**
1. **`list_sources`** — `args`: `{verification_status?, access_tier?, pinned_only?, incomplete_only?, tag?, exclude_tags?, query?, where?, sort_by?, group_by?, limit?: 100}`
   → `{status, cas_version, is_error, text, matched_ids, matched_count, shown_count, total, sort_by, group_by}`
2. **`get_source`** — `args`: `{source_id, tool_preview_chars?}`
   → `{status, cas_version, is_error, text, source}`
3. **`search_corpus`** — `args`: `{pattern, scope?: "all", source_ids?, verification_status?, access_tier?, where?, case_sensitive?: false, literal?: false, context_lines?: 1, max_matches_per_item?: 5, max_items?: 40}`
   → `{status, cas_version, is_error, text, total_hits, matching_items, shown_items}`
4. **`list_corpora`** — `args`: `{}`
   → `{status, is_error, project_name, corpora: [{corpus_key, updated_at, sources, verified_sources, fulltext_sources, spans, notes}], text}`
5. **`render_virtual_buffer`** — `args`: `{buffer_id}` (`science_sources`, `science_spans`, `science_notes`, `ref_src_XX_fulltext`, `ref_src_XX_abstract`, `scispan_span_XX`, `scinote_note_XX`)
   → `{status, is_error, buffer_id, exists, text, sha256, chars, lines, cas_version}`
6. **`render_panel_data`** — `args`: `{active_view?, active_sources_tab?, active_catalog_tab?, opened_seq?, focus_sources?, focus_catalog?, active_jobs?, panels?}`
   → `{status, cas_version, is_error, corpus_key, active_view, stats, badge, collapsed_summary, source_ids, span_ids, note_ids, sources_panel: PanelSpecJson|null, catalog_panel: PanelSpecJson|null}`
7. **`export_bibtex`** — `args`: `{source_ids?, export_path?}`
   → `{status, cas_version, is_error, bibtex, count, path}`
8. **`export_corpus_inspector`** — `args`: `{}`
   → `{status, cas_version, is_error, title, subtitle, body, format: "markdown", corpora, stats}`
9. **`plan_scan`** — `args`: `{prompt, schema?, filter_field?, tag_matches?, sort_by?, group_by?, save_fields?: true, field_prefix?, source_ids?, tags?, exclude_tags?, year_from?, year_to?, min_citations?, verification_status?, access_tier?, pinned_only?, query?, where?, limit?, rlm_readonly?: false, include_prompts?: true}`
   → `{status, cas_version, is_error, empty, plan_id, plan, cost, items: [{source_id, title, year, citations, user_prompt}], plan_buffer_markdown, text}`
10. **`validate_scan_output`** — `args`: `{raw_text, json_schema}`
   → `{status, valid, error, data}`
11. **`format_scan_results`** — `args`: `{plan_id, prompt, json_schema, results: [{source_id, title, year, citations, data}], errors?, skipped_no_abstract?, removed_ids?, filter_field?, tag_matches?, tagged_ids?, fields_saved_ids?, field_prefix?, tag_error?, sort_by?, group_by?, scanner_profile?, planned_count?, results_buffer_id?, circuit_broken_reason?}`
   → `{status, is_error, ordered_results, matched_ids, fields_by_source, breakdowns, results_buffer_markdown, text}`
12. **`get_source_for_reader`** — `args`: `{source_id, allow_abstract_only?: false, max_reader_inline_chars?}`
   → `{status, cas_version, is_error, code?, error?, source_id, source, buffer_kind, buffer_id, text, text_sha256, chars, inline_fits, can_resume_last, last_reader_session_id}`
13. **`expand_citations`** — `args`: `{text}`
   → `{status, is_error, text, changed, cas_version}`

---

### 3.4 `science.corpus.db_search`
Runs on the isolated HTTP `ThreadPoolExecutor`. Executes scholarly API queries (OpenAlex works +
backward/forward citation snowballing + Rocchio LOO TF-IDF + OpenAlex citation graph + RRF reranking,
arXiv Atom XML, Crossref + DataCite DOI fallback) and atomically ingests new hits into the CAS corpus.

**Request:**
```json
{
  "corpus_key": "sess_01",
  "op": "search_databases",
  "payload": {
    "query": "scaling laws",
    "queries": ["compute optimal language models"],
    "sources": ["openalex", "arxiv", "crossref"],
    "max_results_per_source": 50,
    "year_from": 2020,
    "year_to": 2026,
    "sort": "corpus",
    "snowball_from": ["src_01"],
    "snowball_direction": "both",
    "snowball_max_per_seed": 25,
    "rerank_weights": {"citation": 1.35, "coupling": 0.45, "lexical": 1.0, "provider": 0.45, "rrf_k": 10, "neg_beta": 0.35},
    "tags": ["wave1"],
    "ingest": true,
    "contact_email": ""
  },
  "results_buffer_id": "",
  "include_manifest": false,
  "include_panel_data": false
}
```
(For DOI lookup: `"op": "search_doi"`, `"payload": {"doi": "10.48550/arXiv.2203.15556"}` or `{"query": "...", "max_results": 10}`.)

**Progress frames (`driver/progress`):**
- `{"stage": "searching", "op": "search_databases", "corpus_key": "sess_01"}`
- `{"stage": "complete", "op": "search_databases", "ingested": 15, "existing": 2}`

**Response:**
```json
{
  "status": "complete",
  "op": "search_databases",
  "mutated": true,
  "is_error": false,
  "result_text": "Ingested 15 new unverified source(s) (14 with abstracts), 2 already in corpus.",
  "summary_text": "search_databases: +15 new unverified source(s)...",
  "results_buffer_markdown": "# search_databases results\n...",
  "corpus_key": "sess_01",
  "cas_version": 4,
  "summary": { "...": "..." },
  "extra": {"ingested_ids": [...], "existing_ids": [...], "abstracts_added": 14, "rows": [...], "search_meta": {...}, "warnings": [...]}
}
```

---

### 3.5 `science.corpus.verifier_pool`
Tree-scoped (`root_session_id`) concurrency cap & strict FIFO queue (`verifier_pool.json`) with
lock-ordering invariant `.pool.lock` → `.corpus.lock`.

**Request:**
```json
{
  "root_session_id": "sess_root",
  "corpus_key": "sess_root",
  "action": "acquire",
  "job_id": "scijob_001",
  "source_id": "src_01",
  "owner_session_id": "sess_child",
  "child_session_id": "verif_001",
  "notes": "",
  "max_concurrent": 4,
  "live_job_ids": []
}
```
**Actions:**
- `acquire` — if `source_id` is non-empty, submits/acquires a slot (marks source `verifying` in CAS if slot available → `status: "launch"`, else enqueues FIFO → `status: "queued"`, or `status: "duplicate"` / `"not_found"`); if `source_id` is empty, claims next FIFO entry for `owner_session_id` (`claim_next`).
- `submit` / `claim_next` — explicit aliases for the two `acquire` phases.
- `release` — removes `job_id` from active/queue; returns `released`, `active_count`, `queued_count`, `owner_has_queued`, `other_owners_active`.
- `reconcile` — prunes dead entries owned by `owner_session_id` not in `live_job_ids`; returns `removed`, `active_count`, `queued_count`.
- `status` — returns `active_count`, `queued_count`, `active`, `queue`, `limit`.
- `set_limit` — persists `limit_override` (`max_concurrent` / `limit`, `0` = unlimited) in `verifier_pool.json` and returns updated pool status.

---

### 3.6 `science.corpus.binding`
Root `science` session → active `corpus_key` binding (`bindings/<root_session_id>.json`) for
conditional `science_rlm_bridge` activation in descendant RLMs.

- `action: "write"` — `{root_session_id, corpus_key, mode?: "science"}` → `{status: "complete", root_session_id, corpus_key}`
- `action: "resolve"` — `{root_session_id, include_manifest?: false, include_blobs?: false}` → `{status: "complete", bound: bool, root_session_id?, corpus_key?, config?, config_path?, warning?, cas_version?, summary?, manifest?, blobs?}`

---

### 3.7 `science.corpus.transcript`
Atomic persistence & live retrieval of the parent session's prose-only transcript (`transcripts/<session_id>.md`) for `science-reader`'s `parent_transcript` virtual buffer.

- `action: "write"` — `{session_id, text, seq?: 0}` → `{status: "complete", session_id, seq, path}`
- `action: "read"` — `{parent_session_id, root_session_id?}` → `{status: "complete", found: bool, session_id, text}`

---

### 3.8 `science.corpus.config`
Materializes richly commented default `config.yaml` on first load and merge-preserves unrelated keys on save.

- `action: "load"` — `{config_dir?, state_root?}` → `{status: "complete", config, path, created: bool, warning, local_tools_guidance}`
- `action: "save"` — `{config: {...}, config_dir?, state_root?}` → `{status: "complete", config, path, local_tools_guidance}`

---

### 3.9 `science.corpus.clip_span`
Streaming UTF-8 + SHA-256 exact file span clipper (checks file stability, UTF-8 strictness, and unique prefix/suffix anchors).

- Request: `{path, prefix, suffix, cwd?: ""}`
- Response (ok): `{status: "complete", citation: {...}, citation_json: "..."}`
- Response (error): `{status: "error", code: "no_match"|"ambiguous"|"invalid_file"|"file_changed"|"span_too_large"|"invalid_utf8"|"io_error", message: "..."}`

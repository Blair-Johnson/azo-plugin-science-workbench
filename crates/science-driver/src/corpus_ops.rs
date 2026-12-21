use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use regex::RegexBuilder;
use science_core::model::{
    ArtifactRecord, ArtifactRole, BlobStorageState, CorpusStats, DOWNGRADE_ELIGIBLE_STATUSES,
    ReaderRunRecord, ResearchNoteRecord, SUBSTANTIVE_METADATA_FIELDS, ScienceConfig, SourceRecord,
    SpanRecord, VerificationEvent, compute_access_tier, normalize_claim_status,
    normalize_target_buffer, normalize_verification_status,
};
use science_core::normalize::{
    clean_local_path, count_lines, extract_referenced_ids, extract_source_arxiv_id,
    format_bytes_human, generate_bibtex_document, generate_bibtex_entry, merge_source_fields,
    merge_tags, normalize_tags, ref_abstract_buffer_id, ref_fulltext_buffer_id, sanitize_md_inline,
    sha256_hex, validate_corpus_segment,
};
use science_core::protocol::{
    DetailSnapshotPayload, PanelPageQuery, PanelSnapshotPayload, ReaderSourcePayload, ScanItemWork,
    StoreMutationOutcome,
};
use science_core::query_expr::{
    CompiledWhere, SourceEvalContext, compute_sources_breakdown, group_source_records,
    sort_source_records,
};
use science_core::scanner::{
    ScanItemResultRow, build_scan_item_prompt, format_scan_results_markdown, normalize_scan_schema,
};
use science_core::spans::{
    build_span_buffer_json, resolve_attribute_span_anchors, revalidate_span_inplace,
};
use science_storage::blob::BlobStore;
use science_storage::store::{
    CorpusStore, ScanPlanRecord, import_jsonl_bundle, now_iso8601, read_source_tracked_text,
};
use serde_json::{Value, json};

use crate::databases::CandidateWork;
use crate::file_clip::{
    extract_file_span, guess_media_type, read_validated_text_file, resolve_user_path,
};

pub fn str_field(v: &Value, k: &str) -> String {
    v.get(k)
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

pub fn opt_str(v: &Value, k: &str) -> Option<String> {
    v.get(k)
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn opt_i64(v: &Value, k: &str) -> Option<i64> {
    let val = v.get(k)?;
    val.as_i64()
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

pub fn bool_field(v: &Value, k: &str, default: bool) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(default)
}

pub fn str_vec(v: &Value, k: &str) -> Vec<String> {
    match v.get(k) {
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

fn collect_referenced_ids_from_source(
    src: &SourceRecord,
    spans: &[SpanRecord],
    notes: &[ResearchNoteRecord],
) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
    let mut srcs = BTreeSet::new();
    let mut sps = BTreeSet::new();
    let mut nts = BTreeSet::new();
    srcs.insert(src.id.clone());
    for sp in spans {
        sps.insert(sp.id.clone());
        srcs.insert(sp.source_id.clone());
    }
    for n in notes {
        nts.insert(n.id.clone());
        for sid in &n.source_ids {
            srcs.insert(sid.clone());
        }
    }
    let mut scan = |t: &str| {
        let (a, b, c) = extract_referenced_ids(t);
        srcs.extend(a);
        sps.extend(b);
        nts.extend(c);
    };
    scan(&src.abstract_text);
    scan(&src.findings);
    scan(&src.notes);
    scan(&src.verification_summary);
    for sp in spans {
        scan(&sp.claim);
        scan(&sp.quote);
        scan(&sp.verifier_notes);
    }
    for n in notes {
        scan(&n.title);
        scan(&n.body);
    }
    (srcs, sps, nts)
}

pub fn build_panel_snapshot(
    store: &dyn CorpusStore,
    corpus_key: &str,
    req: &Value,
) -> Result<PanelSnapshotPayload, String> {
    let meta = store.ensure_corpus(corpus_key)?;
    let stats = store.corpus_stats(corpus_key)?;

    let parse_pq = |key: &str, pinned_only: bool, default_sort_col: &str, default_sort_dir: &str| {
        let mut pq = req
            .get(key)
            .and_then(|v| serde_json::from_value::<PanelPageQuery>(v.clone()).ok())
            .unwrap_or_default();
        pq.pinned_only = pinned_only;
        if pq.limit == 0 {
            pq.limit = 200;
        }
        if pq.sort_col.is_empty() && !default_sort_col.is_empty() {
            pq.sort_col = default_sort_col.to_string();
            pq.sort_dir = default_sort_dir.to_string();
        }
        pq
    };

    let src_q = parse_pq("sources_page", false, "year", "desc");
    let pin_q = parse_pq("pinned_page", true, "year", "desc");
    let sp_q = parse_pq("spans_page", false, "", "");
    let nt_q = parse_pq("notes_page", false, "", "");

    let sources_page = store.query_sources_page(corpus_key, &src_q)?;
    let pinned_page = store.query_sources_page(corpus_key, &pin_q)?;
    let spans_page = store.query_spans_page(corpus_key, &sp_q)?;
    let notes_page = store.query_notes_page(corpus_key, &nt_q)?;

    // Determine which detail items to pre-hydrate (selected_ids + first visible row of each tab)
    let mut want_sources = BTreeSet::new();
    let mut want_spans = BTreeSet::new();
    let mut want_notes = BTreeSet::new();
    for id in str_vec(req, "selected_ids") {
        if id.starts_with("src_") {
            want_sources.insert(id);
        } else if id.starts_with("span_") {
            want_spans.insert(id);
        } else if id.starts_with("note_") {
            want_notes.insert(id);
        }
    }
    if let Some(first) = sources_page.items.first() {
        want_sources.insert(first.id.clone());
    }
    if let Some(first) = pinned_page.items.first() {
        want_sources.insert(first.id.clone());
    }
    if let Some(first) = spans_page.items.first() {
        want_spans.insert(first.id.clone());
    }
    if let Some(first) = notes_page.items.first() {
        want_notes.insert(first.id.clone());
    }

    let mut detail_sources = BTreeMap::new();
    let mut detail_spans = BTreeMap::new();
    let mut detail_notes = BTreeMap::new();
    let mut detail_spans_by_source = BTreeMap::new();
    let mut detail_notes_by_source = BTreeMap::new();
    let mut detail_artifacts_by_source = BTreeMap::new();
    let mut bibtex_by_source = BTreeMap::new();

    let mut ref_srcs = BTreeSet::new();
    let mut ref_sps = BTreeSet::new();
    let mut ref_nts = BTreeSet::new();

    for sid in &want_sources {
        if let Some(src) = store.get_source(corpus_key, sid)? {
            let sps = store.list_spans_for_source(corpus_key, sid)?;
            let nts = store.list_notes_for_source(corpus_key, sid)?;
            let arts = store.list_artifacts_for_source(corpus_key, sid)?;
            let (rs, rp, rn) = collect_referenced_ids_from_source(&src, &sps, &nts);
            ref_srcs.extend(rs);
            ref_sps.extend(rp);
            ref_nts.extend(rn);
            bibtex_by_source.insert(sid.clone(), generate_bibtex_entry(&src));
            detail_spans_by_source.insert(sid.clone(), sps);
            detail_notes_by_source.insert(sid.clone(), nts);
            if !arts.is_empty() {
                detail_artifacts_by_source.insert(sid.clone(), arts);
            }
            detail_sources.insert(sid.clone(), src);
        }
    }
    for spid in &want_spans {
        if let Some(sp) = store.get_span(corpus_key, spid)? {
            ref_sps.insert(sp.id.clone());
            ref_srcs.insert(sp.source_id.clone());
            if !detail_sources.contains_key(&sp.source_id)
                && let Some(src) = store.get_source(corpus_key, &sp.source_id)?
            {
                bibtex_by_source.insert(src.id.clone(), generate_bibtex_entry(&src));
                detail_sources.insert(src.id.clone(), src);
            }
            detail_spans.insert(spid.clone(), sp);
        }
    }
    for nid in &want_notes {
        if let Some(n) = store.get_note(corpus_key, nid)? {
            ref_nts.insert(n.id.clone());
            for sid in &n.source_ids {
                ref_srcs.insert(sid.clone());
            }
            let (rs, rp, rn) = extract_referenced_ids(&n.body);
            ref_srcs.extend(rs);
            ref_sps.extend(rp);
            ref_nts.extend(rn);
            detail_notes.insert(nid.clone(), n);
        }
    }

    let (source_ids, span_ids, note_ids) =
        store.existing_ids_in_set(corpus_key, &ref_srcs, &ref_sps, &ref_nts)?;

    let include_bibtex_doc = bool_field(req, "include_bibtex_doc", false);
    let (bibtex_document, bibtex_hydrated) = if include_bibtex_doc {
        let all = store.list_sources(corpus_key)?;
        (generate_bibtex_document(&all), true)
    } else {
        (String::new(), false)
    };

    Ok(PanelSnapshotPayload {
        corpus_key: corpus_key.to_string(),
        cas_version: meta.cas_version,
        stats,
        source_ids,
        span_ids,
        note_ids,
        sources: sources_page,
        pinned_sources: pinned_page,
        spans: spans_page,
        notes: notes_page,
        detail_sources,
        detail_spans,
        detail_notes,
        detail_spans_by_source,
        detail_notes_by_source,
        detail_artifacts_by_source,
        bibtex_by_source,
        bibtex_document,
        bibtex_hydrated,
    })
}

pub fn build_detail_snapshot(
    store: &dyn CorpusStore,
    corpus_key: &str,
    kind: &str,
    item_id: &str,
) -> Result<DetailSnapshotPayload, String> {
    match kind {
        "bibtex" => {
            let all = store.list_sources(corpus_key)?;
            Ok(DetailSnapshotPayload {
                kind: String::from("bibtex"),
                found: true,
                bibtex_document: generate_bibtex_document(&all),
                ..DetailSnapshotPayload::default()
            })
        }
        "source" => {
            let Some(src) = store.get_source(corpus_key, item_id)? else {
                return Ok(DetailSnapshotPayload {
                    kind: String::from("source"),
                    found: false,
                    ..DetailSnapshotPayload::default()
                });
            };
            let spans = store.list_spans_for_source(corpus_key, item_id)?;
            let notes = store.list_notes_for_source(corpus_key, item_id)?;
            let artifacts = store.list_artifacts_for_source(corpus_key, item_id)?;
            let (rs, rp, rn) = collect_referenced_ids_from_source(&src, &spans, &notes);
            let (source_ids, span_ids, note_ids) =
                store.existing_ids_in_set(corpus_key, &rs, &rp, &rn)?;
            let bibtex = generate_bibtex_entry(&src);
            Ok(DetailSnapshotPayload {
                kind: String::from("source"),
                found: true,
                source_ids,
                span_ids,
                note_ids,
                source: Some(src),
                spans,
                notes,
                artifacts,
                bibtex,
                ..DetailSnapshotPayload::default()
            })
        }
        "span" => {
            let Some(span) = store.get_span(corpus_key, item_id)? else {
                return Ok(DetailSnapshotPayload {
                    kind: String::from("span"),
                    found: false,
                    ..DetailSnapshotPayload::default()
                });
            };
            let source = store.get_source(corpus_key, &span.source_id)?;
            let bibtex = source.as_ref().map(generate_bibtex_entry).unwrap_or_default();
            let mut rs = BTreeSet::from([span.source_id.clone()]);
            let mut rp = BTreeSet::from([span.id.clone()]);
            let mut rn = BTreeSet::new();
            for text in [&span.claim, &span.quote, &span.verifier_notes] {
                let (a, b, c) = extract_referenced_ids(text);
                rs.extend(a);
                rp.extend(b);
                rn.extend(c);
            }
            let (source_ids, span_ids, note_ids) =
                store.existing_ids_in_set(corpus_key, &rs, &rp, &rn)?;
            Ok(DetailSnapshotPayload {
                kind: String::from("span"),
                found: true,
                source_ids,
                span_ids,
                note_ids,
                source,
                span: Some(span),
                bibtex,
                ..DetailSnapshotPayload::default()
            })
        }
        "note" => {
            let Some(note) = store.get_note(corpus_key, item_id)? else {
                return Ok(DetailSnapshotPayload {
                    kind: String::from("note"),
                    found: false,
                    ..DetailSnapshotPayload::default()
                });
            };
            let mut rs: BTreeSet<String> = note.source_ids.iter().cloned().collect();
            let mut rp = BTreeSet::new();
            let mut rn = BTreeSet::from([note.id.clone()]);
            let (a, b, c) = extract_referenced_ids(&note.body);
            rs.extend(a);
            rp.extend(b);
            rn.extend(c);
            let (source_ids, span_ids, note_ids) =
                store.existing_ids_in_set(corpus_key, &rs, &rp, &rn)?;
            Ok(DetailSnapshotPayload {
                kind: String::from("note"),
                found: true,
                source_ids,
                span_ids,
                note_ids,
                note: Some(note),
                ..DetailSnapshotPayload::default()
            })
        }
        other => Err(format!("unknown detail_snapshot kind '{other}'")),
    }
}

pub fn handle_panel_page(
    store: &dyn CorpusStore,
    corpus_key: &str,
    req: &Value,
) -> Result<Value, String> {
    let widget_id = str_field(req, "widget_id");
    let mut pq: PanelPageQuery = req
        .get("page")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    if pq.limit == 0 {
        pq.limit = 200;
    }
    let stats = store.corpus_stats(corpus_key)?;
    match widget_id.as_str() {
        "sources_table" | "catalog_table" => {
            pq.pinned_only = false;
            let page = store.query_sources_page(corpus_key, &pq)?;
            let top_detail = if pq.offset == 0 {
                if let Some(first) = page.items.first() {
                    Some(build_detail_snapshot(store, corpus_key, "source", &first.id)?)
                } else {
                    None
                }
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "widget_id": widget_id,
                "kind": "source",
                "stats": stats,
                "page": page,
                "top_detail": top_detail,
            }))
        }
        "pinned_table" => {
            pq.pinned_only = true;
            let page = store.query_sources_page(corpus_key, &pq)?;
            let top_detail = if pq.offset == 0 {
                if let Some(first) = page.items.first() {
                    Some(build_detail_snapshot(store, corpus_key, "source", &first.id)?)
                } else {
                    None
                }
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "widget_id": widget_id,
                "kind": "source",
                "stats": stats,
                "page": page,
                "top_detail": top_detail,
            }))
        }
        "claims_table" | "catalog_claims_table" => {
            let page = store.query_spans_page(corpus_key, &pq)?;
            let top_detail = if pq.offset == 0 {
                if let Some(first) = page.items.first() {
                    Some(build_detail_snapshot(store, corpus_key, "span", &first.id)?)
                } else {
                    None
                }
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "widget_id": widget_id,
                "kind": "span",
                "stats": stats,
                "page": page,
                "top_detail": top_detail,
            }))
        }
        "notes_table" => {
            let page = store.query_notes_page(corpus_key, &pq)?;
            let top_detail = if pq.offset == 0 {
                if let Some(first) = page.items.first() {
                    Some(build_detail_snapshot(store, corpus_key, "note", &first.id)?)
                } else {
                    None
                }
            } else {
                None
            };
            Ok(json!({
                "ok": true,
                "widget_id": widget_id,
                "kind": "note",
                "stats": stats,
                "page": page,
                "top_detail": top_detail,
            }))
        }
        other => Err(format!("unknown panel widget_id '{other}'")),
    }
}

fn filter_sources<'a>(
    sources: &'a [SourceRecord],
    req: &Value,
    ctx: &SourceEvalContext<'_>,
) -> Result<Vec<&'a SourceRecord>, String> {
    let verif_filter = opt_str(req, "verification_status").map(|s| s.to_ascii_lowercase());
    let access_filter = opt_str(req, "access_tier").map(|s| s.to_ascii_lowercase());
    let pinned_only = bool_field(req, "pinned_only", false);
    let incomplete_only = bool_field(req, "incomplete_only", false);
    let tag_filter = opt_str(req, "tag").map(|s| s.to_ascii_lowercase());
    let tags_filter: Vec<String> = str_vec(req, "tags")
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let exclude_tags: BTreeSet<String> = str_vec(req, "exclude_tags")
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let source_ids_filter: BTreeSet<String> = str_vec(req, "source_ids").into_iter().collect();
    let year_from = opt_i64(req, "year_from");
    let year_to = opt_i64(req, "year_to");
    let min_citations = opt_i64(req, "min_citations");
    let query_lc = opt_str(req, "query").map(|s| s.to_ascii_lowercase());
    let compiled_where = match opt_str(req, "where") {
        Some(w) => Some(CompiledWhere::compile(&w)?),
        None => None,
    };

    let mut out = Vec::new();
    for s in sources {
        if !source_ids_filter.is_empty() && !source_ids_filter.contains(&s.id) {
            continue;
        }
        if let Some(ref vf) = verif_filter
            && s.verification_status.to_ascii_lowercase() != *vf
        {
            continue;
        }
        if let Some(ref af) = access_filter
            && s.access_tier.to_ascii_lowercase() != *af
        {
            continue;
        }
        if pinned_only && !s.pinned {
            continue;
        }
        if incomplete_only && s.missing_core_fields().is_empty() {
            continue;
        }
        let s_tags_lc: BTreeSet<String> = s
            .tags
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .collect();
        if let Some(ref tf) = tag_filter
            && !s_tags_lc.contains(tf)
        {
            continue;
        }
        if !tags_filter.is_empty() && !tags_filter.iter().any(|t| s_tags_lc.contains(t)) {
            continue;
        }
        if !exclude_tags.is_empty() && s_tags_lc.iter().any(|t| exclude_tags.contains(t)) {
            continue;
        }
        if let Some(yf) = year_from
            && s.year.is_none_or(|y| y < yf)
        {
            continue;
        }
        if let Some(yt) = year_to
            && s.year.is_none_or(|y| y > yt)
        {
            continue;
        }
        if let Some(mc) = min_citations
            && s.citations.is_none_or(|c| c < mc)
        {
            continue;
        }
        if let Some(ref q) = query_lc {
            let hay = format!(
                "{} {} {} {} {} {} {} {}",
                s.id,
                s.title,
                s.authors,
                s.venue,
                s.doi,
                s.abstract_text,
                s.findings,
                s.notes
            )
            .to_ascii_lowercase();
            if !hay.contains(q) && !s_tags_lc.iter().any(|t| t.contains(q)) {
                continue;
            }
        }
        if let Some(ref cw) = compiled_where
            && !cw.matches(s, ctx)
        {
            continue;
        }
        out.push(s);
    }
    Ok(out)
}

pub fn handle_list_sources(
    store: &dyn CorpusStore,
    corpus_key: &str,
    req: &Value,
) -> Result<String, String> {
    let sources = store.list_sources(corpus_key)?;
    let span_counts = store.span_counts_by_source(corpus_key)?;
    let note_counts = store.note_counts_by_source(corpus_key)?;
    let ctx = SourceEvalContext {
        span_counts: &span_counts,
        note_counts: &note_counts,
    };

    let filtered = filter_sources(&sources, req, &ctx)?;
    let sort_by = opt_str(req, "sort_by");
    let group_by = opt_str(req, "group_by");
    let (sorted, norm_sort) = if let Some(ref sb) = sort_by {
        let (v, n) = sort_source_records(filtered, sb, &ctx)?;
        (v, Some(n))
    } else {
        (filtered, None)
    };

    let total_matched = sorted.len();
    let limit = opt_i64(req, "limit").unwrap_or(50).clamp(0, 500) as usize;
    let breakdowns = compute_sources_breakdown(&sorted, group_by.as_deref(), &ctx);

    let mut md = format!(
        "Corpus `{corpus_key}`: **{total_matched}** matching source(s) (of {} total)",
        sources.len()
    );
    if let Some(ref ns) = norm_sort {
        md.push_str(&format!(" · sorted by `{ns}`"));
    }
    if let Some(ref gb) = group_by {
        md.push_str(&format!(" · grouped by `{gb}`"));
    }
    md.push_str(".\n");

    if !breakdowns.is_empty() {
        md.push_str("\n**Breakdown:**\n");
        for b in &breakdowns {
            let items: Vec<String> = b
                .counts
                .iter()
                .map(|(k, c)| format!("{k}: {c}"))
                .collect();
            md.push_str(&format!("- `{}`: {}\n", b.field_label, items.join(", ")));
        }
    }

    if limit == 0 || sorted.is_empty() {
        return Ok(md);
    }

    let format_row = |s: &SourceRecord| -> String {
        let pin = if s.pinned { "★ " } else { "" };
        let yr = s
            .year
            .map(|y| y.to_string())
            .unwrap_or_else(|| String::from("n.d."));
        let sc = *span_counts.get(&s.id).unwrap_or(&0);
        let cites = s
            .citations
            .map(|c| format!(" · {c} cites"))
            .unwrap_or_default();
        let tags = if s.tags.is_empty() {
            String::new()
        } else {
            format!(" · tags: {}", s.tags.join(", "))
        };
        format!(
            "- {pin}[{}] ({yr}) **{}** — {} · `{}` / `{}` · {sc} span(s){cites}{tags}",
            s.id,
            sanitize_md_inline(&s.title, 120),
            sanitize_md_inline(&s.authors, 60),
            s.verification_status,
            s.access_tier,
        )
    };

    md.push('\n');
    if let Some(ref gb) = group_by {
        let (buckets, _) = group_source_records(&sorted, gb, &ctx)?;
        let mut shown = 0usize;
        for b in buckets {
            if shown >= limit {
                break;
            }
            md.push_str(&format!("### {} ({})\n", b.label, b.items.len()));
            for s in b.items {
                if shown >= limit {
                    break;
                }
                md.push_str(&format_row(s));
                md.push('\n');
                shown += 1;
            }
        }
    } else {
        for s in sorted.iter().take(limit) {
            md.push_str(&format_row(s));
            md.push('\n');
        }
    }
    if total_matched > limit {
        md.push_str(&format!(
            "\n_(Showing {limit} of {total_matched} matching sources; raise `limit` up to 500 or narrow with `where`.)_\n"
        ));
    }
    Ok(md)
}

pub fn handle_get_source(
    store: &dyn CorpusStore,
    corpus_key: &str,
    source_id: &str,
    preview_chars: usize,
) -> Result<(String, bool), String> {
    let Some(src) = store.get_source(corpus_key, source_id)? else {
        return Ok((format!("Source '{source_id}' not found in corpus '{corpus_key}'."), true));
    };
    let spans = store.list_spans_for_source(corpus_key, source_id)?;
    let notes = store.list_notes_for_source(corpus_key, source_id)?;

    let mut md = format!("# [{}] {}\n\n", src.id, src.title);
    if !src.authors.is_empty() {
        md.push_str(&format!("- **Authors:** {}\n", src.authors));
    }
    if let Some(y) = src.year {
        md.push_str(&format!("- **Year:** {y}\n"));
    }
    if !src.venue.is_empty() {
        md.push_str(&format!("- **Venue:** {}\n", src.venue));
    }
    if !src.doi.is_empty() {
        md.push_str(&format!("- **DOI:** {}\n", src.doi));
    }
    if !src.url.is_empty() {
        md.push_str(&format!("- **URL:** {}\n", src.url));
    }
    if let Some(c) = src.citations {
        md.push_str(&format!("- **Citations:** {c}\n"));
    }
    md.push_str(&format!(
        "- **Status:** `{}` · **Access tier:** `{}` · **Pinned:** {}\n",
        src.verification_status, src.access_tier, src.pinned
    ));
    if !src.tags.is_empty() {
        md.push_str(&format!("- **Tags:** {}\n", src.tags.join(", ")));
    }
    if !src.local_path.is_empty() {
        md.push_str(&format!("- **Local path:** `{}`\n", src.local_path));
    }
    if !src.fields.is_empty() {
        md.push_str(&format!(
            "- **Custom fields:** `{}`\n",
            serde_json::to_string(&src.fields).unwrap_or_default()
        ));
    }
    if src.has_fulltext() {
        md.push_str(&format!(
            "- **Full-text buffer:** `{}` ({} chars, {} lines, sha256 `{}`)\n",
            ref_fulltext_buffer_id(&src.id),
            src.fulltext_chars,
            src.fulltext_lines,
            &src.fulltext_sha256[..src.fulltext_sha256.len().min(12)]
        ));
    }
    if src.has_abstract() {
        md.push_str(&format!(
            "- **Abstract buffer:** `{}` ({} chars, {} lines)\n",
            ref_abstract_buffer_id(&src.id),
            src.abstract_chars,
            src.abstract_lines
        ));
    }
    if !src.artifacts.is_empty() {
        md.push_str("\n## Tracked Artifacts\n");
        for a in &src.artifacts {
            let remote = if !a.remote_uri.is_empty() {
                format!(" · remote: `{}`", a.remote_uri)
            } else {
                String::new()
            };
            md.push_str(&format!(
                "- `{}` [{}] `{}` ({}, {}, state=`{}`{remote})\n",
                a.id,
                a.role.as_str(),
                a.filename,
                a.media_type,
                format_bytes_human(a.byte_len),
                a.storage_state.as_str()
            ));
        }
    }
    if !src.abstract_text.is_empty() {
        let preview: String = if preview_chars > 0 && src.abstract_text.chars().count() > preview_chars {
            let cut: String = src.abstract_text.chars().take(preview_chars).collect();
            format!("{cut}… (use `view(\"{}\")` for full abstract)", ref_abstract_buffer_id(&src.id))
        } else {
            src.abstract_text.clone()
        };
        md.push_str(&format!("\n## Abstract\n{preview}\n"));
    }
    if !src.findings.is_empty() {
        md.push_str(&format!("\n## Findings\n{}\n", src.findings));
    }
    if !src.notes.is_empty() {
        md.push_str(&format!("\n## Notes\n{}\n", src.notes));
    }
    if !spans.is_empty() {
        md.push_str(&format!("\n## Attributed Spans ({})\n", spans.len()));
        for sp in &spans {
            md.push_str(&format!(
                "- [{}] `{}` ({}) — {}\n",
                sp.id, sp.verification_status, sp.location, sp.claim
            ));
        }
    }
    if !notes.is_empty() {
        md.push_str(&format!("\n## Linked Research Notes ({})\n", notes.len()));
        for n in &notes {
            md.push_str(&format!("- [{}] {}\n", n.id, n.title));
        }
    }
    if !src.verification_summary.is_empty() || !src.verification_log.is_empty() {
        md.push_str(&format!(
            "\n## Verification Provenance ({} event(s))\n",
            src.verification_log.len()
        ));
        if !src.verification_summary.is_empty() {
            md.push_str(&format!("- Summary: {}\n", src.verification_summary));
        }
        if src.verification_log.len() > 10 {
            md.push_str(&format!(
                "- *(showing most recent 10 of {} events)*\n",
                src.verification_log.len()
            ));
        }
        for ev in src.verification_log.iter().rev().take(10) {
            md.push_str(&format!(
                "- {} `{}` via `{}`{}\n",
                ev.timestamp,
                ev.status,
                ev.actor,
                if ev.reason.is_empty() {
                    String::new()
                } else {
                    format!(": {}", ev.reason)
                }
            ));
        }
    }
    Ok((md, false))
}

pub fn handle_search_corpus(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    req: &Value,
) -> Result<String, String> {
    let pattern = str_field(req, "pattern");
    if pattern.is_empty() {
        return Err(String::from("pattern must not be empty"));
    }
    let scope = opt_str(req, "scope")
        .unwrap_or_else(|| String::from("all"))
        .to_ascii_lowercase();
    let case_sensitive = bool_field(req, "case_sensitive", false);
    let literal = bool_field(req, "literal", false);
    let context_lines = opt_i64(req, "context_lines").unwrap_or(1).clamp(0, 5) as usize;
    let max_per_item = opt_i64(req, "max_matches_per_item")
        .unwrap_or(5)
        .clamp(1, 25) as usize;
    let max_items = opt_i64(req, "max_items").unwrap_or(50).clamp(1, 200) as usize;

    let pat_str = if literal {
        regex::escape(&pattern)
    } else {
        pattern.clone()
    };
    let re = RegexBuilder::new(&pat_str)
        .case_insensitive(!case_sensitive)
        .multi_line(true)
        .build()
        .map_err(|e| format!("invalid search regex: {e}"))?;

    let all_sources = store.list_sources(corpus_key)?;
    let span_counts = store.span_counts_by_source(corpus_key)?;
    let note_counts = store.note_counts_by_source(corpus_key)?;
    let ctx = SourceEvalContext {
        span_counts: &span_counts,
        note_counts: &note_counts,
    };
    let filtered = filter_sources(&all_sources, req, &ctx)?;

    let mut sections = Vec::new();
    let mut matched_items = 0usize;
    let mut truncated_items = false;

    let search_text_lines = |text: &str, label: &str| -> Option<String> {
        let lines: Vec<&str> = text.lines().collect();
        let mut hit_lines = Vec::new();
        let mut total_hits = 0usize;
        for (idx, line) in lines.iter().enumerate() {
            if re.is_match(line) {
                total_hits += 1;
                if hit_lines.len() < max_per_item {
                    hit_lines.push(idx);
                }
            }
        }
        if hit_lines.is_empty() {
            return None;
        }
        let more_note = if total_hits > hit_lines.len() {
            format!(" — showing first {} of {total_hits}", hit_lines.len())
        } else {
            String::new()
        };
        let mut out = format!("### `{label}` ({total_hits} match(es){more_note})\n");
        for hl in hit_lines {
            let start = hl.saturating_sub(context_lines);
            let end = (hl + context_lines + 1).min(lines.len());
            for (li, line) in lines.iter().enumerate().take(end).skip(start) {
                let marker = if li == hl { ">" } else { " " };
                out.push_str(&format!("{marker} L{}: {}\n", li + 1, line));
            }
        }
        Some(out)
    };

    for src in &filtered {
        if matched_items >= max_items {
            truncated_items = true;
            break;
        }
        if matches!(scope.as_str(), "all" | "fulltext" | "fulltexts")
            && src.has_fulltext()
            && let Ok(Some(ft)) = read_source_tracked_text(blobs, src, "fulltext")
            && let Some(sec) = search_text_lines(&ft, &ref_fulltext_buffer_id(&src.id))
        {
            sections.push(sec);
            matched_items += 1;
            if matched_items >= max_items {
                truncated_items = true;
                break;
            }
        }
        if matches!(scope.as_str(), "all" | "abstract" | "abstracts")
            && src.has_abstract()
            && let Ok(Some(abs)) = read_source_tracked_text(blobs, src, "abstract")
            && let Some(sec) = search_text_lines(&abs, &ref_abstract_buffer_id(&src.id))
        {
            sections.push(sec);
            matched_items += 1;
            if matched_items >= max_items {
                truncated_items = true;
                break;
            }
        }
        if matches!(scope.as_str(), "all" | "metadata") {
            let meta_blob = format!(
                "Title: {}\nAuthors: {}\nVenue: {}\nFindings: {}\nNotes: {}\nTags: {}",
                src.title,
                src.authors,
                src.venue,
                src.findings,
                src.notes,
                src.tags.join(", ")
            );
            if let Some(sec) = search_text_lines(&meta_blob, &format!("{} (metadata)", src.id)) {
                sections.push(sec);
                matched_items += 1;
            }
        }
    }

    if matched_items < max_items && matches!(scope.as_str(), "all" | "spans") {
        for sp in store.list_spans(corpus_key)? {
            if matched_items >= max_items {
                truncated_items = true;
                break;
            }
            let blob = format!(
                "Claim: {}\nQuote: {}\nNotes: {}",
                sp.claim, sp.quote, sp.verifier_notes
            );
            if let Some(sec) = search_text_lines(&blob, &format!("scispan_{}", sp.id)) {
                sections.push(sec);
                matched_items += 1;
            }
        }
    }

    if matched_items < max_items && matches!(scope.as_str(), "all" | "notes") {
        for n in store.list_notes(corpus_key)? {
            if matched_items >= max_items {
                truncated_items = true;
                break;
            }
            let blob = format!("Title: {}\n{}", n.title, n.body);
            if let Some(sec) = search_text_lines(&blob, &format!("scinote_{}", n.id)) {
                sections.push(sec);
                matched_items += 1;
            }
        }
    }

    if sections.is_empty() {
        Ok(format!(
            "No matches for `{pattern}` in corpus `{corpus_key}` (scope=`{scope}`)."
        ))
    } else {
        let cap_note = if truncated_items {
            format!(" *(stopped at max_items={max_items}; narrow filters or raise max_items for more)*")
        } else {
            String::new()
        };
        Ok(format!(
            "Found matches across **{matched_items}** item(s) for `{pattern}` (scope=`{scope}`){cap_note}:\n\n{}",
            sections.join("\n")
        ))
    }
}

pub fn handle_get_source_for_reader(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    source_id: &str,
    allow_abstract_only: bool,
    max_inline_chars: usize,
) -> Result<ReaderSourcePayload, String> {
    let resolved_sid = if source_id.starts_with("span_") {
        match store.get_span(corpus_key, source_id)? {
            Some(sp) => sp.source_id,
            None => {
                return Ok(ReaderSourcePayload {
                    ok: false,
                    error: format!("Span '{source_id}' not found in corpus '{corpus_key}'."),
                    ..ReaderSourcePayload::default()
                });
            }
        }
    } else {
        source_id.to_string()
    };
    let Some(src) = store.get_source(corpus_key, &resolved_sid)? else {
        return Ok(ReaderSourcePayload {
            ok: false,
            error: format!("Source '{resolved_sid}' not found in corpus '{corpus_key}'."),
            ..ReaderSourcePayload::default()
        });
    };

    let (buffer_kind, raw_text, sha) = if src.has_fulltext() {
        match read_source_tracked_text(blobs, &src, "fulltext")? {
            Some(t) if !t.trim().is_empty() => (String::from("fulltext"), t, src.fulltext_sha256.clone()),
            _ => (String::new(), String::new(), String::new()),
        }
    } else {
        (String::new(), String::new(), String::new())
    };

    let (buffer_kind, raw_text, sha) = if !raw_text.is_empty() {
        (buffer_kind, raw_text, sha)
    } else if allow_abstract_only && src.has_abstract() {
        let t = read_source_tracked_text(blobs, &src, "abstract")?.unwrap_or_else(|| src.abstract_text.clone());
        let s = if src.abstract_sha256.is_empty() {
            sha256_hex(t.as_bytes())
        } else {
            src.abstract_sha256.clone()
        };
        (String::from("abstract"), t, s)
    } else {
        return Ok(ReaderSourcePayload {
            ok: false,
            error: if src.has_abstract() {
                format!(
                    "Source '{source_id}' has only an abstract (no full text). Acquire full text first or pass allow_abstract_only=true."
                )
            } else {
                format!("Source '{source_id}' has no tracked full text or abstract.")
            },
            ..ReaderSourcePayload::default()
        });
    };

    let total_chars = raw_text.chars().count();
    let (text, truncated) = if max_inline_chars > 0 && total_chars > max_inline_chars {
        let cut: String = raw_text.chars().take(max_inline_chars).collect();
        (cut, true)
    } else {
        (raw_text, false)
    };

    let header = format!(
        "Source: {} — {}\nAuthors: {}\nYear: {}\nVenue: {}\nDOI: {}\nBuffer: {} ({} chars{})",
        src.id,
        src.title,
        src.authors,
        src.year.map(|y| y.to_string()).unwrap_or_else(|| "n.d.".into()),
        src.venue,
        src.doi,
        buffer_kind,
        total_chars,
        if truncated { ", truncated to max_reader_inline_chars" } else { "" }
    );

    Ok(ReaderSourcePayload {
        ok: true,
        error: String::new(),
        source_id: src.id,
        title: src.title,
        buffer_kind,
        text_sha256: sha,
        text,
        header,
        truncated,
        total_chars: total_chars as i64,
        access_tier: src.access_tier,
    })
}

pub fn handle_render_virtual_buffer(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    buffer_id: &str,
) -> Result<(String, bool), String> {
    match buffer_id {
        "science_sources" => {
            let sources = store.list_sources(corpus_key)?;
            let mut out = format!(
                "# Science Workbench Sources (`{corpus_key}` — {} source(s))\n\n",
                sources.len()
            );
            for s in &sources {
                let yr = s.year.map(|y| y.to_string()).unwrap_or_else(|| "n.d.".into());
                out.push_str(&format!(
                    "- **{}** ({yr}) {} — {} [`{}` / `{}`]\n",
                    s.id, s.title, s.authors, s.verification_status, s.access_tier
                ));
            }
            Ok((out, true))
        }
        "science_spans" => {
            let spans = store.list_spans(corpus_key)?;
            let mut out = format!(
                "# Science Workbench Spans (`{corpus_key}` — {} span(s))\n\n",
                spans.len()
            );
            for sp in &spans {
                out.push_str(&format!(
                    "- **{}** ({}, `{}`) {} — {}\n",
                    sp.id, sp.source_id, sp.verification_status, sp.location, sp.claim
                ));
            }
            Ok((out, true))
        }
        "science_notes" => {
            let notes = store.list_notes(corpus_key)?;
            let mut out = format!(
                "# Science Workbench Notes (`{corpus_key}` — {} note(s))\n\n",
                notes.len()
            );
            for n in &notes {
                out.push_str(&format!(
                    "## {} — {}\nSources: {}\n\n{}\n\n",
                    n.id,
                    n.title,
                    n.source_ids.join(", "),
                    n.body
                ));
            }
            Ok((out, true))
        }
        _ if buffer_id.starts_with("ref_") && buffer_id.ends_with("_fulltext") => {
            let sid = &buffer_id[4..buffer_id.len() - 9];
            let Some(src) = store.get_source(corpus_key, sid)? else {
                return Ok((format!("Source '{sid}' not found."), false));
            };
            let text = read_source_tracked_text(blobs, &src, "fulltext")?.unwrap_or_default();
            Ok((text, true))
        }
        _ if buffer_id.starts_with("ref_") && buffer_id.ends_with("_abstract") => {
            let sid = &buffer_id[4..buffer_id.len() - 9];
            let Some(src) = store.get_source(corpus_key, sid)? else {
                return Ok((format!("Source '{sid}' not found."), false));
            };
            let text = read_source_tracked_text(blobs, &src, "abstract")?.unwrap_or(src.abstract_text);
            Ok((text, true))
        }
        _ if buffer_id.starts_with("scispan_") => {
            let spid = &buffer_id[8..];
            let Some(sp) = store.get_span(corpus_key, spid)? else {
                return Ok((format!("Span '{spid}' not found."), false));
            };
            Ok((build_span_buffer_json(&sp), true))
        }
        _ if buffer_id.starts_with("scinote_") => {
            let nid = &buffer_id[8..];
            let Some(n) = store.get_note(corpus_key, nid)? else {
                return Ok((format!("Note '{nid}' not found."), false));
            };
            let out = format!(
                "# [{}] {}\n\nLinked sources: {}\n\n{}\n",
                n.id,
                n.title,
                n.source_ids.join(", "),
                n.body
            );
            Ok((out, true))
        }
        _ => Ok((format!("Unknown virtual buffer '{buffer_id}'."), false)),
    }
}

pub fn handle_export_corpus_inspector(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    cfg: &ScienceConfig,
) -> Result<String, String> {
    let stats = store.corpus_stats(corpus_key)?;
    let corpora = store.list_corpora()?;
    let artifacts = store.list_all_artifacts(corpus_key)?;
    let total_art_bytes: u64 = artifacts.iter().map(|a| a.byte_len).sum();
    let local_arts = artifacts
        .iter()
        .filter(|a| matches!(a.storage_state, BlobStorageState::Local | BlobStorageState::LocalAndRemote))
        .count();
    let remote_arts = artifacts
        .iter()
        .filter(|a| matches!(a.storage_state, BlobStorageState::RemoteOnly | BlobStorageState::LocalAndRemote))
        .count();

    let mut md = format!("# Science Workbench Corpus Inspector\n\n");
    md.push_str(&format!("- **Active project:** `{}`\n", store.project_name()));
    md.push_str(&format!("- **Active corpus:** `{corpus_key}`\n"));
    md.push_str(&format!(
        "- **Sources:** {} ({} verified, {} full text, {} pinned)\n",
        stats.sources, stats.verified_sources, stats.fulltext_sources, stats.pinned_sources
    ));
    md.push_str(&format!(
        "- **Claims & Spans:** {} ({} supported, {} disputed, {} stale)\n",
        stats.spans, stats.supported_spans, stats.disputed_spans, stats.stale_spans
    ));
    md.push_str(&format!("- **Notes:** {}\n", stats.notes));
    md.push_str(&format!(
        "- **Storage backend:** SQLite (`journal_mode={}`) · **Binary artifact tracking:** `{}` · **Remote blob backend:** `{}`\n",
        cfg.storage.journal_mode,
        cfg.blobs.track_binary_artifacts,
        blobs.remote_backend_name().unwrap_or("none (local only)")
    ));
    if !artifacts.is_empty() {
        md.push_str(&format!(
            "- **Binary artifacts:** {} ({}, {} local, {} synced remote)\n",
            artifacts.len(),
            format_bytes_human(total_art_bytes),
            local_arts,
            remote_arts
        ));
    }

    md.push_str(&format!("\n## Project Corpora ({})\n", corpora.len()));
    for c in corpora {
        let cur = if c.corpus_key == corpus_key { " **(active)**" } else { "" };
        md.push_str(&format!(
            "- `{}`{cur}: {} sources ({} verified, {} full text), {} spans, {} notes (updated {})\n",
            c.corpus_key, c.sources, c.verified_sources, c.fulltext_sources, c.spans, c.notes, c.updated_at
        ));
    }
    Ok(md)
}

fn finish_mutation(
    store: &dyn CorpusStore,
    corpus_key: &str,
    req: &Value,
    mutated: bool,
    is_error: bool,
    result_text: String,
    extra: Value,
) -> Result<StoreMutationOutcome, String> {
    let include_ids = store.corpus_stats(corpus_key)?.sources <= 2000;
    let summary = Some(store.corpus_summary(corpus_key, include_ids)?);
    let panel_snapshot = if bool_field(req, "include_panel_snapshot", false) {
        Some(build_panel_snapshot(store, corpus_key, req)?)
    } else {
        None
    };
    Ok(StoreMutationOutcome {
        ok: !is_error,
        is_error,
        mutated,
        result_text,
        summary,
        panel_snapshot,
        extra,
    })
}

fn maybe_downgrade_source(src: &mut SourceRecord, changed_substantive: &[String], actor: &str) -> Option<VerificationEvent> {
    if changed_substantive.is_empty()
        || !DOWNGRADE_ELIGIBLE_STATUSES.contains(&src.verification_status.as_str())
    {
        return None;
    }
    let prev = src.verification_status.clone();
    src.verification_status = String::from("unverified");
    let reason = format!(
        "Downgraded from '{prev}' to 'unverified' after substantive change to: {}",
        changed_substantive.join(", ")
    );
    src.verification_summary = reason.clone();
    Some(VerificationEvent {
        id: 0,
        timestamp: now_iso8601(),
        status: String::from("unverified"),
        access_tier: src.access_tier.clone(),
        actor: actor.to_string(),
        reason,
        changed_fields: changed_substantive.to_vec(),
        sources_consulted: Vec::new(),
        blob_sha256: String::new(),
    })
}

pub fn ingest_candidate_work(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    cand: &CandidateWork,
    extra_tags: &[String],
    compress_text: bool,
) -> Result<(String, bool), String> {
    let mut tags = cand.tags.clone();
    tags.extend(extra_tags.iter().cloned());
    let tags = normalize_tags(&tags);
    let arxiv = if cand.arxiv_id.is_empty() {
        None
    } else {
        Some(cand.arxiv_id.as_str())
    };
    if let Some(mut dup) = store.find_duplicate_source(corpus_key, &cand.doi, arxiv, &cand.title)? {
        let mut changed = false;
        let merged_tags = merge_tags(&dup.tags, &tags, &[]);
        if merged_tags != dup.tags {
            dup.tags = merged_tags;
            changed = true;
        }
        if dup.citations.is_none() && cand.citations.is_some() {
            dup.citations = cand.citations;
            changed = true;
        }
        for (k, val) in [
            ("seed_overlap", cand.seed_overlap),
            ("corpus_links", cand.corpus_links),
            ("shared_refs", cand.shared_refs),
        ] {
            if val > 0 {
                let prev = dup.fields.get(k).and_then(Value::as_i64).unwrap_or(0);
                if val > prev {
                    dup.fields.insert(k.to_string(), json!(val));
                    changed = true;
                }
            }
        }
        if let Some(aff) = cand.corpus_affinity {
            let is_pos = science_core::normalize::classify_corpus_polarity(&dup)
                == science_core::normalize::CorpusPolarity::Positive;
            if !is_pos && (!cand.abstract_text.is_empty() || !dup.fields.contains_key("corpus_affinity")) {
                dup.fields.insert(String::from("corpus_affinity"), json!(aff));
                changed = true;
            }
        }
        if changed {
            store.update_source(corpus_key, &dup)?;
        }
        return Ok((dup.id, false));
    }

    let mut abstract_sha = String::new();
    let mut abstract_chars = 0i64;
    let mut abstract_lines = 0i64;
    if !cand.abstract_text.trim().is_empty() {
        let put = blobs.put_bytes(cand.abstract_text.as_bytes(), compress_text)?;
        abstract_sha = put.sha256;
        abstract_chars = cand.abstract_text.chars().count() as i64;
        abstract_lines = count_lines(&cand.abstract_text);
    }
    let mut fields = BTreeMap::new();
    if cand.seed_overlap > 0 {
        fields.insert(String::from("seed_overlap"), json!(cand.seed_overlap));
    }
    if cand.corpus_links > 0 {
        fields.insert(String::from("corpus_links"), json!(cand.corpus_links));
    }
    if cand.shared_refs > 0 {
        fields.insert(String::from("shared_refs"), json!(cand.shared_refs));
    }
    if let Some(aff) = cand.corpus_affinity {
        fields.insert(String::from("corpus_affinity"), json!(aff));
    }

    let mut src = SourceRecord {
        id: String::new(),
        title: cand.title.clone(),
        authors: cand.authors.clone(),
        year: cand.year,
        venue: cand.venue.clone(),
        url: cand.url.clone(),
        doi: cand.doi.clone(),
        local_path: String::new(),
        abstract_text: cand.abstract_text.clone(),
        findings: String::new(),
        tags,
        fields,
        verification_status: String::from("unverified"),
        access_tier: compute_access_tier("", &abstract_sha, &cand.abstract_text),
        source_format: String::new(),
        abstract_sha256: abstract_sha,
        abstract_chars,
        abstract_lines,
        citations: cand.citations,
        notes: cand.notes.clone(),
        created_at: now_iso8601(),
        updated_at: now_iso8601(),
        row_version: 1,
        ..SourceRecord::default()
    };
    store.insert_source(corpus_key, &mut src)?;
    Ok((src.id, true))
}

#[allow(clippy::too_many_arguments)]
pub fn handle_mutate(
    store: &dyn CorpusStore,
    blobs: &Arc<dyn BlobStore>,
    corpus_key: &str,
    op: &str,
    payload: &Value,
    req: &Value,
    cfg: &ScienceConfig,
) -> Result<StoreMutationOutcome, String> {
    let max_span_chars = opt_i64(req, "max_span_chars")
        .unwrap_or(cfg.max_span_chars)
        .clamp(256, 100_000) as usize;
    let compress = cfg.blobs.compress_text;

    match op {
        "register_source" => {
            let title = str_field(payload, "title");
            if title.is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, "title is required".into(), Value::Null);
            }
            let abstract_text = str_field(payload, "abstract");
            let mut abstract_sha = String::new();
            let mut abstract_chars = 0i64;
            let mut abstract_lines = 0i64;
            if !abstract_text.is_empty() {
                let put = blobs.put_bytes(abstract_text.as_bytes(), compress)?;
                abstract_sha = put.sha256;
                abstract_chars = abstract_text.chars().count() as i64;
                abstract_lines = count_lines(&abstract_text);
            }
            let mut src = SourceRecord {
                id: String::new(),
                title,
                authors: str_field(payload, "authors"),
                year: opt_i64(payload, "year"),
                venue: str_field(payload, "venue"),
                url: str_field(payload, "url"),
                doi: str_field(payload, "doi"),
                local_path: clean_local_path(&str_field(payload, "local_path")),
                abstract_text: abstract_text.clone(),
                findings: str_field(payload, "findings"),
                tags: normalize_tags(&str_vec(payload, "tags")),
                verification_status: String::from("unverified"),
                access_tier: compute_access_tier("", &abstract_sha, &abstract_text),
                abstract_sha256: abstract_sha,
                abstract_chars,
                abstract_lines,
                pinned: bool_field(payload, "pinned", false),
                citations: opt_i64(payload, "citations"),
                notes: str_field(payload, "notes"),
                ..SourceRecord::default()
            };
            store.insert_source(corpus_key, &mut src)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!("Registered source `{}`: {} (status: unverified).", src.id, src.title),
                json!({ "source_id": src.id }),
            )
        }

        "update_source" => {
            let dry_run = bool_field(payload, "dry_run", false);
            let single_id = opt_str(payload, "source_id");
            let mut targets: Vec<SourceRecord> = Vec::new();
            if let Some(ref sid) = single_id {
                let Some(src) = store.get_source(corpus_key, sid)? else {
                    return finish_mutation(store, corpus_key, req, false, true, format!("Source '{sid}' not found."), Value::Null);
                };
                targets.push(src);
            } else {
                let all = store.list_sources(corpus_key)?;
                let sc = store.span_counts_by_source(corpus_key)?;
                let nc = store.note_counts_by_source(corpus_key)?;
                let ctx = SourceEvalContext { span_counts: &sc, note_counts: &nc };
                let filtered = filter_sources(&all, payload, &ctx)?;
                for s in filtered {
                    if let Some(full) = store.get_source(corpus_key, &s.id)? {
                        targets.push(full);
                    }
                }
            }
            if targets.is_empty() {
                return finish_mutation(store, corpus_key, req, false, false, "No sources matched update criteria.".into(), Value::Null);
            }
            if dry_run {
                let ids: Vec<&str> = targets.iter().map(|s| s.id.as_str()).collect();
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    false,
                    format!("Dry run: would update {} source(s): {}", ids.len(), ids.join(", ")),
                    Value::Null,
                );
            }

            let fields_updates: BTreeMap<String, Value> = match payload.get("fields") {
                Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str(s)
                    .map_err(|e| format!("invalid fields JSON: {e}"))?,
                Some(Value::Object(m)) => m.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                _ => BTreeMap::new(),
            };
            let clear_fields = str_vec(payload, "clear_fields");

            let mut updated_ids = Vec::new();
            let mut downgraded_ids = Vec::new();
            for mut src in targets {
                let mut subst_changed = Vec::new();
                let mut any_changed = false;

                macro_rules! set_str_field {
                    ($key:expr, $field:expr, $subst:expr) => {
                        if let Some(v) = payload.get($key).and_then(Value::as_str) {
                            let clean = v.trim().to_string();
                            if $field != clean {
                                $field = clean;
                                any_changed = true;
                                if $subst {
                                    subst_changed.push(String::from($key));
                                }
                            }
                        }
                    };
                }

                set_str_field!("title", src.title, true);
                set_str_field!("authors", src.authors, true);
                set_str_field!("venue", src.venue, true);
                set_str_field!("doi", src.doi, true);
                set_str_field!("url", src.url, true);
                if let Some(v) = payload.get("local_path").and_then(Value::as_str) {
                    let clean = clean_local_path(v);
                    if src.local_path != clean {
                        src.local_path = clean;
                        any_changed = true;
                        subst_changed.push(String::from("local_path"));
                    }
                }
                if let Some(y) = opt_i64(payload, "year")
                    && src.year != Some(y)
                {
                    src.year = Some(y);
                    any_changed = true;
                    subst_changed.push(String::from("year"));
                }
                if let Some(c) = opt_i64(payload, "citations")
                    && src.citations != Some(c)
                {
                    src.citations = Some(c);
                    any_changed = true;
                }
                if let Some(p) = payload.get("pinned").and_then(Value::as_bool)
                    && src.pinned != p
                {
                    src.pinned = p;
                    any_changed = true;
                }
                set_str_field!("notes", src.notes, false);
                if let Some(ap) = opt_str(payload, "append_notes") {
                    if src.notes.is_empty() {
                        src.notes = ap;
                    } else {
                        src.notes = format!("{}\n{ap}", src.notes);
                    }
                    any_changed = true;
                }
                set_str_field!("findings", src.findings, false);
                if let Some(ap) = opt_str(payload, "append_findings") {
                    if src.findings.is_empty() {
                        src.findings = ap;
                    } else {
                        src.findings = format!("{}\n{ap}", src.findings);
                    }
                    any_changed = true;
                }
                if payload.get("tags").is_some() {
                    let nt = normalize_tags(&str_vec(payload, "tags"));
                    if nt != src.tags {
                        src.tags = nt;
                        any_changed = true;
                    }
                } else {
                    let add = str_vec(payload, "add_tags");
                    let rem = str_vec(payload, "remove_tags");
                    if !add.is_empty() || !rem.is_empty() {
                        let nt = merge_tags(&src.tags, &add, &rem);
                        if nt != src.tags {
                            src.tags = nt;
                            any_changed = true;
                        }
                    }
                }
                if !fields_updates.is_empty() || !clear_fields.is_empty() {
                    let changed_f = merge_source_fields(&mut src.fields, &fields_updates, &clear_fields)?;
                    if !changed_f.is_empty() {
                        any_changed = true;
                    }
                }
                let mut abs_updated = false;
                if let Some(abs) = payload.get("abstract").and_then(Value::as_str) {
                    let clean = abs.trim().to_string();
                    if src.abstract_text != clean {
                        src.abstract_text = clean.clone();
                        if clean.is_empty() {
                            src.abstract_sha256.clear();
                            src.abstract_chars = 0;
                            src.abstract_lines = 0;
                        } else {
                            let put = blobs.put_bytes(clean.as_bytes(), compress)?;
                            src.abstract_sha256 = put.sha256;
                            src.abstract_chars = clean.chars().count() as i64;
                            src.abstract_lines = count_lines(&clean);
                        }
                        src.access_tier = compute_access_tier(&src.fulltext_sha256, &src.abstract_sha256, &src.abstract_text);
                        any_changed = true;
                        abs_updated = true;
                        subst_changed.push(String::from("abstract"));
                    }
                }
                if let Some(vs) = opt_str(payload, "verification_status") {
                    let norm = normalize_verification_status(&vs);
                    if norm == "verified" {
                        return finish_mutation(
                            store,
                            corpus_key,
                            req,
                            false,
                            true,
                            "Cannot set verification_status='verified' directly via update_source; use verify_source.".into(),
                            Value::Null,
                        );
                    }
                    if src.verification_status != norm {
                        src.verification_status = norm.clone();
                        let reason = opt_str(payload, "status_reason").unwrap_or_default();
                        if !reason.is_empty() {
                            src.verification_summary = reason.clone();
                        }
                        store.append_verification_event(
                            corpus_key,
                            &src.id,
                            &VerificationEvent {
                                id: 0,
                                timestamp: now_iso8601(),
                                status: norm,
                                access_tier: src.access_tier.clone(),
                                actor: String::from("agent"),
                                reason,
                                changed_fields: Vec::new(),
                                sources_consulted: Vec::new(),
                                blob_sha256: String::new(),
                            },
                        )?;
                        any_changed = true;
                    }
                }
                if let Some(ev) = maybe_downgrade_source(&mut src, &subst_changed, "agent") {
                    store.append_verification_event(corpus_key, &src.id, &ev)?;
                    downgraded_ids.push(src.id.clone());
                }
                if any_changed {
                    store.update_source(corpus_key, &src)?;
                    updated_ids.push(src.id.clone());
                    if abs_updated {
                        let abs_opt = (!src.abstract_text.is_empty()).then_some(src.abstract_text.as_str());
                        for mut sp in store.list_spans_for_source(corpus_key, &src.id)? {
                            if sp.target_buffer == "abstract" {
                                revalidate_span_inplace(&mut sp, abs_opt, max_span_chars);
                                store.update_span(corpus_key, &sp)?;
                            }
                        }
                    }
                }
            }
            let mut msg = format!("Updated {} source(s): {}.", updated_ids.len(), updated_ids.join(", "));
            if !downgraded_ids.is_empty() {
                msg.push_str(&format!(" Downgraded to unverified: {}.", downgraded_ids.join(", ")));
            }
            finish_mutation(store, corpus_key, req, !updated_ids.is_empty(), false, msg, Value::Null)
        }

        "set_source_text" => {
            let source_id = str_field(payload, "source_id");
            let kind = normalize_target_buffer(&str_field(payload, "kind")).unwrap_or("fulltext");
            let Some(mut src) = store.get_source(corpus_key, &source_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Source '{source_id}' not found."), Value::Null);
            };
            let cwd = str_field(payload, "cwd");
            let pdf_cmd = opt_str(payload, "pdf_text_command").unwrap_or_else(|| cfg.pdf_text_command.clone());
            let ocr_cmd = opt_str(payload, "ocr_command").unwrap_or_else(|| cfg.ocr_command.clone());

            let text = if let Some(path) = opt_str(payload, "path") {
                let (t, canon) = read_validated_text_file(&path, &cwd, &pdf_cmd, &ocr_cmd)?;
                let clean = clean_local_path(&canon.to_string_lossy());
                if !clean.is_empty() && kind == "fulltext" {
                    src.local_path = clean;
                }
                t
            } else {
                payload.get("text").and_then(Value::as_str).unwrap_or("").to_string()
            };

            if text.trim().is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, "Provided text is empty.".into(), Value::Null);
            }

            // Optional binary source artifact attachment (e.g. original PDF alongside extracted text)
            let mut attached_art_id: Option<String> = None;
            let mut art_warning = String::new();
            if let Some(art_path) = opt_str(payload, "source_artifact_path") {
                if !cfg.blobs.track_binary_artifacts {
                    art_warning = format!(
                        " (note: binary artifact tracking is disabled; enable `blobs.track_binary_artifacts` or use `attach_artifact(store_blob=true)` to store '{art_path}')"
                    );
                } else {
                    let resolved = resolve_user_path(&art_path, &cwd);
                    if resolved.is_file() {
                        let mtype = guess_media_type(&resolved);
                        let inferred_role = if mtype == "application/pdf" {
                            ArtifactRole::Pdf
                        } else if mtype.starts_with("image/") {
                            ArtifactRole::Figure
                        } else if mtype == "text/html" {
                            ArtifactRole::RawHtml
                        } else if mtype == "application/x-tex" {
                            ArtifactRole::LatexSource
                        } else {
                            ArtifactRole::Other
                        };
                        let put = blobs.put_file(&resolved, false)?;
                        let mut art = ArtifactRecord {
                            id: String::new(),
                            source_id: src.id.clone(),
                            role: inferred_role,
                            media_type: mtype.to_string(),
                            filename: resolved
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| String::from("source.bin")),
                            sha256: put.sha256,
                            byte_len: put.byte_len,
                            storage_state: BlobStorageState::Local,
                            external_path: clean_local_path(&resolved.to_string_lossy()),
                            ..ArtifactRecord::default()
                        };
                        store.insert_artifact(corpus_key, &mut art)?;
                        attached_art_id = Some(art.id);
                    } else {
                        art_warning = format!(
                            " (warning: source_artifact_path '{}' not found on disk)",
                            resolved.display()
                        );
                    }
                }
            }

            let put = blobs.put_bytes(text.as_bytes(), compress)?;
            let chars = text.chars().count() as i64;
            let lines = count_lines(&text);
            let old_sha = if kind == "fulltext" {
                src.fulltext_sha256.clone()
            } else {
                src.abstract_sha256.clone()
            };
            if kind == "fulltext" {
                src.fulltext_sha256 = put.sha256.clone();
                src.fulltext_chars = chars;
                src.fulltext_lines = lines;
                if let Some(sf) = opt_str(payload, "source_format") {
                    src.source_format = sf;
                }
                if src.last_reader_buffer == "fulltext" && src.last_reader_text_sha256 != put.sha256 {
                    src.last_reader_session_id.clear();
                    src.last_reader_text_sha256.clear();
                    src.last_reader_buffer.clear();
                }
            } else {
                src.abstract_text = text.clone();
                src.abstract_sha256 = put.sha256.clone();
                src.abstract_chars = chars;
                src.abstract_lines = lines;
                if src.last_reader_buffer == "abstract" && src.last_reader_text_sha256 != put.sha256 {
                    src.last_reader_session_id.clear();
                    src.last_reader_text_sha256.clear();
                    src.last_reader_buffer.clear();
                }
            }
            src.access_tier = compute_access_tier(&src.fulltext_sha256, &src.abstract_sha256, &src.abstract_text);
            if old_sha != put.sha256
                && let Some(ev) = maybe_downgrade_source(&mut src, &[kind.to_string()], "agent")
            {
                store.append_verification_event(corpus_key, &src.id, &ev)?;
            }
            store.update_source(corpus_key, &src)?;

            // Revalidate spans targeting this buffer
            let mut stale_cnt = 0usize;
            for mut sp in store.list_spans_for_source(corpus_key, &src.id)? {
                if sp.target_buffer == kind {
                    if revalidate_span_inplace(&mut sp, Some(&text), max_span_chars) {
                        stale_cnt += 1;
                    }
                    store.update_span(corpus_key, &sp)?;
                }
            }

            let buf_id = if kind == "fulltext" {
                ref_fulltext_buffer_id(&src.id)
            } else {
                ref_abstract_buffer_id(&src.id)
            };
            let mut msg = format!(
                "Stored {kind} for `{}` in `{buf_id}` ({chars} chars, {lines} lines, sha256 `{}`).",
                src.id,
                &put.sha256[..12]
            );
            if let Some(aid) = attached_art_id {
                msg.push_str(&format!(" Attached binary artifact `{aid}`."));
            }
            if !art_warning.is_empty() {
                msg.push_str(&art_warning);
            }
            if stale_cnt > 0 {
                msg.push_str(&format!(" Warning: {stale_cnt} span(s) became stale."));
            }
            finish_mutation(store, corpus_key, req, true, false, msg, Value::Null)
        }

        "remove_source" => {
            let dry_run = bool_field(payload, "dry_run", false);
            let force = bool_field(payload, "force", false);
            let single_id = opt_str(payload, "source_id");
            let sc = store.span_counts_by_source(corpus_key)?;
            let nc = store.note_counts_by_source(corpus_key)?;
            let targets: Vec<SourceRecord> = if let Some(ref sid) = single_id {
                match store.get_source(corpus_key, sid)? {
                    Some(s) => vec![s],
                    None => {
                        return finish_mutation(store, corpus_key, req, false, true, format!("Source '{sid}' not found."), Value::Null);
                    }
                }
            } else {
                let all = store.list_sources(corpus_key)?;
                let ctx = SourceEvalContext { span_counts: &sc, note_counts: &nc };
                filter_sources(&all, payload, &ctx)?.into_iter().cloned().collect()
            };

            let is_batch = single_id.is_none();
            let mut removable = Vec::new();
            let mut protected = Vec::new();
            for s in targets {
                let is_prot = is_batch
                    && !force
                    && (matches!(s.verification_status.as_str(), "verified" | "partial" | "verifying")
                        || *sc.get(&s.id).unwrap_or(&0) > 0
                        || *nc.get(&s.id).unwrap_or(&0) > 0);
                if is_prot {
                    protected.push(s.id);
                } else {
                    removable.push(s.id);
                }
            }
            if dry_run {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    false,
                    format!(
                        "Dry run: would remove {} source(s) ({}); skipped {} protected ({}).",
                        removable.len(),
                        removable.join(", "),
                        protected.len(),
                        protected.join(", ")
                    ),
                    Value::Null,
                );
            }
            for sid in &removable {
                store.delete_source(corpus_key, sid)?;
            }
            let mut msg = format!("Removed {} source(s): {}.", removable.len(), removable.join(", "));
            if !protected.is_empty() {
                msg.push_str(&format!(
                    " Protected {} source(s) (pass force=true to override): {}.",
                    protected.len(),
                    protected.join(", ")
                ));
            }
            finish_mutation(store, corpus_key, req, !removable.is_empty(), false, msg, Value::Null)
        }

        "attribute_span" => {
            let source_id = str_field(payload, "source_id");
            let claim = str_field(payload, "claim");
            if source_id.is_empty() || claim.is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, "source_id and claim are required.".into(), Value::Null);
            }
            let Some(src) = store.get_source(corpus_key, &source_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Source '{source_id}' not found."), Value::Null);
            };

            // Exact file clip mode if `path` + `prefix` + `suffix` are provided
            if let Some(path) = opt_str(payload, "path") {
                let prefix = str_field(payload, "prefix");
                let suffix = str_field(payload, "suffix");
                let cwd = str_field(payload, "cwd");
                let clip = match extract_file_span(&path, &prefix, &suffix, &cwd, max_span_chars) {
                    Ok(c) => c,
                    Err(e) => return finish_mutation(store, corpus_key, req, false, true, e.to_string(), Value::Null),
                };
                let loc = opt_str(payload, "location").unwrap_or_else(|| {
                    let fname = Path::new(&clip.file_path)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| clip.file_path.clone());
                    format!("{fname}:L{}-L{}", clip.line_start, clip.line_end)
                });
                let mut sp = SpanRecord {
                    id: String::new(),
                    source_id: src.id.clone(),
                    claim,
                    quote: clip.text,
                    location: loc,
                    mode: String::from("exact_file"),
                    match_status: String::from("matched"),
                    char_start: Some(clip.char_start),
                    char_end: Some(clip.char_end),
                    file_path: Some(clip.file_path),
                    file_sha256: Some(clip.file_sha256),
                    byte_start: Some(clip.byte_start),
                    byte_end: Some(clip.byte_end),
                    line_start: Some(clip.line_start),
                    line_end: Some(clip.line_end),
                    verification_status: String::from("unverified"),
                    raw_buffer_json: Some(clip.buffer_json),
                    ..SpanRecord::default()
                };
                store.insert_span(corpus_key, &mut sp)?;
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    true,
                    false,
                    format!("Attributed exact-file span `{}` on `{}` ({}).", sp.id, sp.source_id, sp.location),
                    json!({ "span_id": sp.id }),
                );
            }

            // Tracked buffer regex/literal/quote mode
            let target_buf = opt_str(payload, "target_buffer")
                .and_then(|s| normalize_target_buffer(&s))
                .unwrap_or_else(|| if src.has_fulltext() { "fulltext" } else { "abstract" });
            let Some(text) = read_source_tracked_text(blobs, &src, target_buf)?
                .filter(|t| !t.trim().is_empty())
            else {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    true,
                    format!("Source '{source_id}' has no tracked {target_buf} buffer."),
                    Value::Null,
                );
            };
            let resolved = match resolve_attribute_span_anchors(
                &text,
                payload.get("quote").and_then(Value::as_str),
                payload.get("start_text").and_then(Value::as_str),
                payload.get("end_text").and_then(Value::as_str),
                payload.get("start_regex").and_then(Value::as_str),
                payload.get("end_regex").and_then(Value::as_str),
                opt_i64(payload, "occurrence"),
                bool_field(payload, "expand_paragraphs", false),
                max_span_chars,
            ) {
                Ok(r) => r,
                Err(e) => return finish_mutation(store, corpus_key, req, false, true, e.to_string(), Value::Null),
            };
            let loc = opt_str(payload, "location").unwrap_or_else(|| {
                format!(
                    "{target_buf}:L{}-L{}",
                    resolved.matched.line_start, resolved.matched.line_end
                )
            });
            let mut sp = SpanRecord {
                id: String::new(),
                source_id: src.id.clone(),
                claim,
                quote: resolved.matched.quote,
                location: loc,
                mode: String::from("regex_buffer"),
                target_buffer: target_buf.to_string(),
                start_regex: resolved.start_regex,
                end_regex: resolved.end_regex,
                occurrence: resolved.occurrence,
                buffer_sha256: resolved.matched.buffer_sha256,
                match_status: String::from("matched"),
                char_start: Some(resolved.matched.char_start as i64),
                char_end: Some(resolved.matched.char_end as i64),
                byte_start: Some(resolved.matched.byte_start as i64),
                byte_end: Some(resolved.matched.byte_end as i64),
                line_start: Some(resolved.matched.line_start),
                line_end: Some(resolved.matched.line_end),
                verification_status: String::from("unverified"),
                ..SpanRecord::default()
            };
            store.insert_span(corpus_key, &mut sp)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!("Attributed span `{}` on `{}` ({}, buffer `scispan_{}`).", sp.id, sp.source_id, sp.location, sp.id),
                json!({ "span_id": sp.id }),
            )
        }

        "update_claim_status" => {
            let span_id = str_field(payload, "span_id");
            let Some(mut sp) = store.get_span(corpus_key, &span_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Span '{span_id}' not found."), Value::Null);
            };
            let status = normalize_claim_status(&str_field(payload, "verification_status"));
            if sp.match_status == "stale" && status == "supported" {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    true,
                    format!("Cannot mark stale span '{span_id}' as supported; re-attribute against current text."),
                    Value::Null,
                );
            }
            sp.verification_status = status.clone();
            if let Some(vn) = payload.get("verifier_notes").and_then(Value::as_str) {
                sp.verifier_notes = vn.trim().to_string();
            }
            store.update_span(corpus_key, &sp)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!("Updated span `{span_id}` status to `{status}`."),
                Value::Null,
            )
        }

        "delete_span_buffer" => {
            let buf_id = str_field(payload, "buffer_id");
            let spid = buf_id.strip_prefix("scispan_").unwrap_or(&buf_id);
            let removed = store.delete_span(corpus_key, spid)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                removed,
                !removed,
                if removed {
                    format!("Deleted span `{spid}`.")
                } else {
                    format!("Span '{spid}' not found.")
                },
                Value::Null,
            )
        }

        "add_research_note" => {
            let title = str_field(payload, "title");
            let body = str_field(payload, "body");
            if title.is_empty() || body.is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, "title and body are required.".into(), Value::Null);
            }
            let sids = str_vec(payload, "source_ids");
            for sid in &sids {
                if store.get_source(corpus_key, sid)?.is_none() {
                    return finish_mutation(store, corpus_key, req, false, true, format!("Linked source '{sid}' not found."), Value::Null);
                }
            }
            let mut note = ResearchNoteRecord {
                id: String::new(),
                title,
                body,
                source_ids: sids,
                created_at: now_iso8601(),
            };
            store.insert_note(corpus_key, &mut note)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!("Added research note `{}`: {}.", note.id, note.title),
                json!({ "note_id": note.id }),
            )
        }

        "ingest_verification" => {
            let source_id = str_field(payload, "source_id");
            let Some(mut src) = store.get_source(corpus_key, &source_id)? else {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    true,
                    format!("Source '{source_id}' not found."),
                    json!({ "source_id": source_id, "missing_source": true }),
                );
            };
            let outcome = str_field(payload, "outcome");
            let mut updated_meta = Vec::new();
            let mut ingest_warning = String::new();
            let mut stale_spans = Vec::new();

            if outcome == "complete" {
                let mut status = normalize_verification_status(&str_field(payload, "verification_status"));
                let mut reason = str_field(payload, "reason");
                let consulted = str_vec(payload, "sources_consulted");
                if !consulted.is_empty() {
                    src.verification_sources = consulted.clone();
                }

                // Rigor invariants (matching original Science Workbench verification protocol)
                if payload.get("content_matches_metadata").and_then(Value::as_bool) == Some(false) {
                    status = String::from("conflict");
                    if !reason.to_ascii_lowercase().contains("mismatch") {
                        let note = "Content did not match registered metadata (forced status=conflict).";
                        reason = if reason.is_empty() {
                            note.to_string()
                        } else {
                            format!("{reason} | {note}")
                        };
                    }
                } else if status == "verified" && consulted.len() < 2 {
                    status = String::from("partial");
                    let note = format!(
                        "Downgraded from 'verified' to 'partial': only {} independent source(s) consulted (minimum 2 required).",
                        consulted.len()
                    );
                    reason = if reason.is_empty() {
                        note
                    } else {
                        format!("{reason} | {note}")
                    };
                }

                src.verification_status = status.clone();
                src.verification_summary = reason.clone();

                // Canonical metadata updates from verifier report
                if let Some(cm) = payload.get("canonical_metadata").and_then(Value::as_object) {
                    macro_rules! apply_meta_str {
                        ($k:expr, $target:expr) => {
                            if let Some(s) = cm.get($k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
                                && $target != s
                            {
                                $target = s.to_string();
                                updated_meta.push(String::from($k));
                            }
                        };
                    }
                    apply_meta_str!("title", src.title);
                    apply_meta_str!("authors", src.authors);
                    apply_meta_str!("venue", src.venue);
                    apply_meta_str!("doi", src.doi);
                    apply_meta_str!("url", src.url);
                    if let Some(lp) = cm.get("local_path").and_then(Value::as_str) {
                        let clean = clean_local_path(lp);
                        if !clean.is_empty() && src.local_path != clean {
                            src.local_path = clean;
                            updated_meta.push(String::from("local_path"));
                        }
                    }
                    if let Some(y) = cm.get("year").and_then(Value::as_i64)
                        && src.year != Some(y)
                    {
                        src.year = Some(y);
                        updated_meta.push(String::from("year"));
                    }
                    if let Some(c) = cm.get("citations").and_then(Value::as_i64)
                        && src.citations != Some(c)
                    {
                        src.citations = Some(c);
                        updated_meta.push(String::from("citations"));
                    }
                }

                // Acquired abstract
                let mut abs_changed = false;
                if let Some(abs) = opt_str(payload, "acquired_abstract") {
                    let put = blobs.put_bytes(abs.as_bytes(), compress)?;
                    src.abstract_text = abs.clone();
                    src.abstract_sha256 = put.sha256;
                    src.abstract_chars = abs.chars().count() as i64;
                    src.abstract_lines = count_lines(&abs);
                    abs_changed = true;
                }

                // Acquired fulltext (inline buffer OR fulltext_path)
                let mut ft_text_opt: Option<String> = None;
                if let Some(ft) = opt_str(payload, "acquired_fulltext") {
                    ft_text_opt = Some(ft);
                } else if let Some(fp) = opt_str(payload, "fulltext_path") {
                    let cwd = str_field(payload, "cwd");
                    let pdf_cmd = opt_str(payload, "pdf_text_command").unwrap_or_else(|| cfg.pdf_text_command.clone());
                    let ocr_cmd = opt_str(payload, "ocr_command").unwrap_or_else(|| cfg.ocr_command.clone());
                    match read_validated_text_file(&fp, &cwd, &pdf_cmd, &ocr_cmd) {
                        Ok((t, canon)) => {
                            let clean = clean_local_path(&canon.to_string_lossy());
                            if !clean.is_empty() {
                                src.local_path = clean;
                            }
                            ft_text_opt = Some(t);
                        }
                        Err(e) => ingest_warning = e,
                    }
                }

                let mut ft_changed = false;
                if let Some(ref ft) = ft_text_opt {
                    let put = blobs.put_bytes(ft.as_bytes(), compress)?;
                    src.fulltext_sha256 = put.sha256;
                    src.fulltext_chars = ft.chars().count() as i64;
                    src.fulltext_lines = count_lines(ft);
                    if let Some(sf) = opt_str(payload, "source_format") {
                        src.source_format = sf;
                    }
                    ft_changed = true;
                }

                src.access_tier = compute_access_tier(&src.fulltext_sha256, &src.abstract_sha256, &src.abstract_text);
                store.update_source(corpus_key, &src)?;
                store.append_verification_event(
                    corpus_key,
                    &src.id,
                    &VerificationEvent {
                        id: 0,
                        timestamp: now_iso8601(),
                        status,
                        access_tier: src.access_tier.clone(),
                        actor: String::from("verifier_worker"),
                        reason,
                        changed_fields: updated_meta.clone(),
                        sources_consulted: consulted,
                        blob_sha256: src.fulltext_sha256.clone(),
                    },
                )?;

                if ft_changed || abs_changed {
                    for mut sp in store.list_spans_for_source(corpus_key, &src.id)? {
                        let new_txt = if sp.target_buffer == "fulltext" && ft_changed {
                            ft_text_opt.as_deref()
                        } else if sp.target_buffer == "abstract" && abs_changed {
                            Some(src.abstract_text.as_str())
                        } else {
                            continue;
                        };
                        if revalidate_span_inplace(&mut sp, new_txt, max_span_chars) {
                            stale_spans.push(sp.id.clone());
                        }
                        store.update_span(corpus_key, &sp)?;
                    }
                }
            } else {
                let fallback = opt_str(payload, "fallback_status").unwrap_or_else(|| String::from("failed"));
                let norm = normalize_verification_status(&fallback);
                let reason = str_field(payload, "reason");
                src.verification_status = norm.clone();
                if !reason.is_empty() {
                    src.verification_summary = reason.clone();
                }
                store.update_source(corpus_key, &src)?;
                store.append_verification_event(
                    corpus_key,
                    &src.id,
                    &VerificationEvent {
                        id: 0,
                        timestamp: now_iso8601(),
                        status: norm,
                        access_tier: src.access_tier.clone(),
                        actor: String::from("verifier_worker"),
                        reason,
                        changed_fields: Vec::new(),
                        sources_consulted: Vec::new(),
                        blob_sha256: String::new(),
                    },
                )?;
            }

            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!("Ingested verification for `{source_id}` (status: {}).", src.verification_status),
                json!({
                    "source_id": src.id,
                    "title": src.title,
                    "status": src.verification_status,
                    "verification_status": src.verification_status,
                    "reason": src.verification_summary,
                    "access_tier": src.access_tier,
                    "updated_meta": updated_meta,
                    "stale_spans": stale_spans,
                    "ingest_warning": ingest_warning,
                    "has_fulltext": src.has_fulltext(),
                    "has_abstract": src.has_abstract(),
                    "missing_source": false,
                    "source": src,
                }),
            )
        }

        "record_reader_run" => {
            let source_id = str_field(payload, "source_id");
            let Some(mut src) = store.get_source(corpus_key, &source_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Source '{source_id}' not found."), Value::Null);
            };
            let run = ReaderRunRecord {
                id: 0,
                timestamp: now_iso8601(),
                job_id: str_field(payload, "job_id"),
                status: opt_str(payload, "status").unwrap_or_else(|| String::from("completed")),
                buffer_kind: opt_str(payload, "buffer_kind").unwrap_or_else(|| String::from("fulltext")),
                question_count: opt_i64(payload, "question_count").unwrap_or(0),
                buffer_id: str_field(payload, "buffer_id"),
                summary: str_field(payload, "summary"),
                error: str_field(payload, "error"),
            };
            store.append_reader_run(corpus_key, &source_id, &run)?;
            if let Some(csid) = opt_str(payload, "child_session_id") {
                src.last_reader_session_id = csid;
                src.last_reader_text_sha256 = str_field(payload, "text_sha256");
                src.last_reader_buffer = run.buffer_kind.clone();
                store.update_source(corpus_key, &src)?;
            }
            finish_mutation(store, corpus_key, req, true, false, format!("Recorded reader run for `{source_id}`."), Value::Null)
        }

        "panel_mutation" => {
            let action = str_field(payload, "action");
            let target_ids = str_vec(payload, "target_ids");
            let mut mutated = false;
            let mut notices = Vec::new();
            match action.as_str() {
                "toggle_pin" => {
                    for sid in &target_ids {
                        if let Some(mut src) = store.get_source(corpus_key, sid)? {
                            src.pinned = !src.pinned;
                            store.update_source(corpus_key, &src)?;
                            mutated = true;
                            notices.push(format!("{} {}", sid, if src.pinned { "pinned" } else { "unpinned" }));
                        }
                    }
                }
                "cycle_status" => {
                    for id in &target_ids {
                        if id.starts_with("span_") {
                            if let Some(mut sp) = store.get_span(corpus_key, id)? {
                                let next = match sp.verification_status.as_str() {
                                    "unverified" => if sp.match_status == "stale" { "disputed" } else { "supported" },
                                    "supported" => "disputed",
                                    _ => "unverified",
                                };
                                sp.verification_status = next.to_string();
                                store.update_span(corpus_key, &sp)?;
                                mutated = true;
                                notices.push(format!("{id} → {next}"));
                            }
                        } else if let Some(mut src) = store.get_source(corpus_key, id)? {
                            let next = match src.verification_status.as_str() {
                                "verified" => "unverified",
                                _ => "verified",
                            };
                            src.verification_status = next.to_string();
                            store.update_source(corpus_key, &src)?;
                            store.append_verification_event(
                                corpus_key,
                                id,
                                &VerificationEvent {
                                    id: 0,
                                    timestamp: now_iso8601(),
                                    status: next.to_string(),
                                    access_tier: src.access_tier.clone(),
                                    actor: String::from("human_override"),
                                    reason: String::from("Toggled via Science Workbench UI"),
                                    ..VerificationEvent::default()
                                },
                            )?;
                            mutated = true;
                            notices.push(format!("{id} → {next}"));
                        }
                    }
                }
                "batch_toggle_verified" => {
                    let mut all_verified = true;
                    let mut loaded = Vec::new();
                    for id in &target_ids {
                        if let Some(src) = store.get_source(corpus_key, id)? {
                            if src.verification_status != "verified" {
                                all_verified = false;
                            }
                            loaded.push(src);
                        }
                    }
                    let next = if all_verified { "unverified" } else { "verified" };
                    for mut src in loaded {
                        src.verification_status = next.to_string();
                        store.update_source(corpus_key, &src)?;
                        store.append_verification_event(
                            corpus_key,
                            &src.id,
                            &VerificationEvent {
                                id: 0,
                                timestamp: now_iso8601(),
                                status: next.to_string(),
                                access_tier: src.access_tier.clone(),
                                actor: String::from("human_override"),
                                reason: String::from("Batch toggled via Science Workbench UI"),
                                ..VerificationEvent::default()
                            },
                        )?;
                        mutated = true;
                    }
                    notices.push(format!("Marked {} source(s) as {next}", target_ids.len()));
                }
                "set_span_status" => {
                    let mut pairs: Vec<(String, String)> = Vec::new();
                    if let Some(map) = payload.get("statuses").and_then(Value::as_object) {
                        for (id, v) in map {
                            if let Some(st_raw) = v.as_str() {
                                pairs.push((id.clone(), normalize_claim_status(st_raw)));
                            }
                        }
                    } else {
                        let status = normalize_claim_status(&str_field(payload, "status"));
                        for id in &target_ids {
                            pairs.push((id.clone(), status.clone()));
                        }
                    }
                    for (id, status) in pairs {
                        if let Some(mut sp) = store.get_span(corpus_key, &id)? {
                            if sp.match_status == "stale" && status == "supported" {
                                notices.push(format!("{id} is stale (cannot mark supported)"));
                                continue;
                            }
                            sp.verification_status = status.clone();
                            store.update_span(corpus_key, &sp)?;
                            mutated = true;
                            notices.push(format!("{id} → {status}"));
                        }
                    }
                }
                "set_source_status" => {
                    let status = normalize_verification_status(&str_field(payload, "status"));
                    for id in &target_ids {
                        if let Some(mut src) = store.get_source(corpus_key, id)? {
                            src.verification_status = status.clone();
                            store.update_source(corpus_key, &src)?;
                            store.append_verification_event(
                                corpus_key,
                                id,
                                &VerificationEvent {
                                    id: 0,
                                    timestamp: now_iso8601(),
                                    status: status.clone(),
                                    access_tier: src.access_tier.clone(),
                                    actor: String::from("human_override"),
                                    reason: String::from("Updated via Science Workbench UI"),
                                    ..VerificationEvent::default()
                                },
                            )?;
                            mutated = true;
                            notices.push(format!("{id} → {status}"));
                        }
                    }
                }
                other => {
                    return finish_mutation(store, corpus_key, req, false, true, format!("Unknown panel_mutation action '{other}'."), Value::Null);
                }
            }
            finish_mutation(store, corpus_key, req, mutated, false, notices.join("; "), Value::Null)
        }

        "save_corpus" => {
            let target = opt_str(payload, "target_corpus_key")
                .or_else(|| opt_str(payload, "corpus_key"))
                .unwrap_or_else(|| corpus_key.to_string());
            let valid = validate_corpus_segment(&target, "corpus_key")?;
            let stats = store.copy_corpus(corpus_key, &valid)?;
            finish_mutation(
                store,
                &valid,
                req,
                true,
                false,
                format!(
                    "Saved corpus `{valid}` ({} sources, {} spans, {} notes).",
                    stats.sources, stats.spans, stats.notes
                ),
                json!({ "corpus_key": valid }),
            )
        }

        "import_corpus" => {
            let src_key = opt_str(payload, "source_corpus_key")
                .or_else(|| opt_str(payload, "corpus_key"))
                .ok_or_else(|| String::from("corpus_key is required"))?;
            let valid_src = validate_corpus_segment(&src_key, "corpus_key")?;
            let mode = opt_str(payload, "mode").unwrap_or_else(|| String::from("merge"));
            if mode == "replace" {
                let stats = store.copy_corpus(&valid_src, corpus_key)?;
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    true,
                    false,
                    format!(
                        "Replaced corpus `{corpus_key}` from `{valid_src}` ({} sources, {} spans, {} notes).",
                        stats.sources, stats.spans, stats.notes
                    ),
                    Value::Null,
                );
            }
            // Merge mode: dedup sources, remap spans/notes/artifacts cleanly
            let incoming_sources = store.list_sources(&valid_src)?;
            let mut id_map = BTreeMap::new();
            let mut added_sources = 0usize;
            for s in incoming_sources {
                let full = store.get_source(&valid_src, &s.id)?.unwrap_or(s);
                let old_id = full.id.clone();
                let arxiv = extract_source_arxiv_id(&full);
                if let Some(dup) = store.find_duplicate_source(corpus_key, &full.doi, arxiv.as_deref(), &full.title)? {
                    id_map.insert(old_id, dup.id);
                } else {
                    let mut cloned = full;
                    cloned.id.clear();
                    cloned.last_reader_session_id.clear();
                    cloned.last_reader_text_sha256.clear();
                    cloned.last_reader_buffer.clear();
                    store.insert_source(corpus_key, &mut cloned)?;
                    id_map.insert(old_id, cloned.id);
                    added_sources += 1;
                }
            }
            let mut added_spans = 0usize;
            for mut sp in store.list_spans(&valid_src)? {
                if let Some(mapped) = id_map.get(&sp.source_id) {
                    sp.source_id = mapped.clone();
                    sp.id.clear();
                    store.insert_span(corpus_key, &mut sp)?;
                    added_spans += 1;
                }
            }
            let mut added_notes = 0usize;
            for mut n in store.list_notes(&valid_src)? {
                n.source_ids = n
                    .source_ids
                    .iter()
                    .filter_map(|sid| id_map.get(sid).cloned())
                    .collect();
                n.id.clear();
                store.insert_note(corpus_key, &mut n)?;
                added_notes += 1;
            }
            for mut a in store.list_all_artifacts(&valid_src)? {
                if let Some(mapped) = id_map.get(&a.source_id) {
                    a.source_id = mapped.clone();
                    a.id.clear();
                    store.insert_artifact(corpus_key, &mut a)?;
                }
            }
            finish_mutation(
                store,
                corpus_key,
                req,
                added_sources > 0 || added_spans > 0 || added_notes > 0,
                false,
                format!(
                    "Merged corpus `{valid_src}` into `{corpus_key}`: +{added_sources} sources, +{added_spans} spans, +{added_notes} notes."
                ),
                Value::Null,
            )
        }

        "save_scan_fields" => {
            let prefix = str_field(payload, "field_prefix");
            let tag_matches = opt_str(payload, "tag_matches");
            let filter_field = opt_str(payload, "filter_field");
            let save_fields = bool_field(payload, "save_fields", true);
            let mut updated = 0usize;
            let mut tagged = 0usize;

            if let Some(items) = payload.get("items").and_then(Value::as_array) {
                for item in items {
                    let sid = str_field(item, "source_id");
                    let Some(mut src) = store.get_source(corpus_key, &sid)? else {
                        continue;
                    };
                    let mut changed = false;
                    if let Some(data) = item.get("data").and_then(Value::as_object) {
                        if save_fields {
                            let mut updates = BTreeMap::new();
                            for (k, v) in data {
                                let key = if prefix.is_empty() {
                                    k.clone()
                                } else {
                                    format!("{prefix}_{k}")
                                };
                                updates.insert(key, v.clone());
                            }
                            if !merge_source_fields(&mut src.fields, &updates, &[])?.is_empty() {
                                changed = true;
                            }
                        }
                        if let Some(ref tm) = tag_matches {
                            let matched = match filter_field.as_deref() {
                                Some(ff) => science_core::scanner::is_truthy_json_value(data.get(ff)),
                                None => true,
                            };
                            if matched {
                                let nt = merge_tags(&src.tags, std::slice::from_ref(tm), &[]);
                                if nt != src.tags {
                                    src.tags = nt;
                                    changed = true;
                                }
                                tagged += 1;
                            }
                        }
                    }
                    if changed {
                        store.update_source(corpus_key, &src)?;
                        updated += 1;
                    }
                }
            }
            finish_mutation(
                store,
                corpus_key,
                req,
                updated > 0,
                false,
                format!("Saved scan fields on {updated} source(s) (tagged {tagged})."),
                json!({ "updated": updated, "tagged": tagged }),
            )
        }

        "attach_artifact" => {
            let source_id = str_field(payload, "source_id");
            let Some(src) = store.get_source(corpus_key, &source_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Source '{source_id}' not found."), Value::Null);
            };
            let role = ArtifactRole::parse(&opt_str(payload, "role").unwrap_or_else(|| String::from("pdf")));
            let raw_path = opt_str(payload, "path").unwrap_or_default();
            let remote_uri_explicit = opt_str(payload, "remote_uri").unwrap_or_default();
            let cwd = str_field(payload, "cwd");
            let store_blob = bool_field(payload, "store_blob", cfg.blobs.track_binary_artifacts);

            let (sha256, byte_len, filename, media_type, storage_state, external_path) =
                if !raw_path.is_empty() {
                    let resolved = resolve_user_path(&raw_path, &cwd);
                    if !resolved.is_file() {
                        return finish_mutation(
                            store,
                            corpus_key,
                            req,
                            false,
                            true,
                            format!("Artifact file '{}' does not exist.", resolved.display()),
                            Value::Null,
                        );
                    }
                    let fname = opt_str(payload, "filename").unwrap_or_else(|| {
                        resolved
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| String::from("artifact.bin"))
                    });
                    let mtype = opt_str(payload, "media_type")
                        .unwrap_or_else(|| guess_media_type(&resolved).to_string());
                    let ext_path = clean_local_path(&resolved.to_string_lossy());
                    if store_blob {
                        let put = blobs.put_file(&resolved, false)?;
                        (put.sha256, put.byte_len, fname, mtype, BlobStorageState::Local, ext_path)
                    } else {
                        let len = fs::metadata(&resolved).map(|m| m.len()).unwrap_or(0);
                        (String::new(), len, fname, mtype, BlobStorageState::PointerOnly, ext_path)
                    }
                } else if !remote_uri_explicit.is_empty() {
                    let fname = opt_str(payload, "filename").unwrap_or_else(|| String::from("remote_artifact"));
                    let mtype = opt_str(payload, "media_type").unwrap_or_else(|| String::from("application/octet-stream"));
                    (
                        str_field(payload, "sha256"),
                        opt_i64(payload, "byte_len").unwrap_or(0).max(0) as u64,
                        fname,
                        mtype,
                        BlobStorageState::RemoteOnly,
                        String::new(),
                    )
                } else {
                    return finish_mutation(
                        store,
                        corpus_key,
                        req,
                        false,
                        true,
                        "Provide 'path' or 'remote_uri' to attach_artifact.".into(),
                        Value::Null,
                    );
                };

            let mut art = ArtifactRecord {
                id: String::new(),
                source_id: src.id.clone(),
                role,
                media_type,
                filename,
                sha256,
                byte_len,
                storage_state,
                remote_backend: if remote_uri_explicit.is_empty() {
                    String::new()
                } else {
                    blobs.remote_backend_name().unwrap_or("external").to_string()
                },
                remote_uri: remote_uri_explicit,
                external_path,
                extracted_from_artifact_id: opt_str(payload, "extracted_from_artifact_id"),
                metadata: BTreeMap::new(),
                created_at: now_iso8601(),
            };
            store.insert_artifact(corpus_key, &mut art)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                true,
                false,
                format!(
                    "Attached artifact `{}` ({}, {}, state=`{}`) to `{}`.",
                    art.id,
                    art.role.as_str(),
                    format_bytes_human(art.byte_len),
                    art.storage_state.as_str(),
                    art.source_id
                ),
                json!({ "artifact": art }),
            )
        }

        "sync_blobs" => {
            let Some(backend_name) = blobs.remote_backend_name() else {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    true,
                    "No remote blob backend configured (set blobs.remote_backend and blobs.remote_root in config.yaml).".into(),
                    Value::Null,
                );
            };
            let evict_after = bool_field(payload, "evict_local", false);
            let mut pushed = 0usize;
            let mut evicted = 0usize;
            for art in store.list_all_artifacts(corpus_key)? {
                if art.sha256.is_empty() || !blobs.exists_local(&art.sha256) {
                    continue;
                }
                if let Some(uri) = blobs.sync_to_remote(&art.sha256)? {
                    pushed += 1;
                    let new_state = if evict_after
                        && !store.sha256_referenced_by_source_text(&art.sha256)?
                    {
                        if blobs.evict_local(&art.sha256, true)? {
                            evicted += 1;
                            BlobStorageState::RemoteOnly
                        } else {
                            BlobStorageState::LocalAndRemote
                        }
                    } else {
                        BlobStorageState::LocalAndRemote
                    };
                    store.update_artifacts_storage_state_by_sha256(
                        &art.sha256,
                        new_state,
                        backend_name,
                        &uri,
                    )?;
                }
            }
            finish_mutation(
                store,
                corpus_key,
                req,
                pushed > 0,
                false,
                format!("Synced {pushed} artifact blob(s) to '{backend_name}' (evicted {evicted} local copies)."),
                json!({ "pushed": pushed, "evicted": evicted }),
            )
        }

        "hydrate_artifact" => {
            let artifact_id = str_field(payload, "artifact_id");
            let Some(art) = store.get_artifact(corpus_key, &artifact_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Artifact '{artifact_id}' not found."), Value::Null);
            };
            if art.sha256.is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, format!("Artifact '{artifact_id}' is pointer-only (no sha256)."), Value::Null);
            }
            let hydrated = blobs.hydrate_from_remote(&art.sha256)?;
            if hydrated {
                let new_state = if art.remote_uri.is_empty() {
                    BlobStorageState::Local
                } else {
                    BlobStorageState::LocalAndRemote
                };
                store.update_artifacts_storage_state_by_sha256(
                    &art.sha256,
                    new_state,
                    &art.remote_backend,
                    &art.remote_uri,
                )?;
                let local = blobs.local_path(&art.sha256)?;
                finish_mutation(
                    store,
                    corpus_key,
                    req,
                    true,
                    false,
                    format!("Hydrated artifact `{artifact_id}` to `{}`.", local.display()),
                    json!({ "local_path": local.to_string_lossy() }),
                )
            } else {
                finish_mutation(store, corpus_key, req, false, true, format!("Could not hydrate artifact '{artifact_id}'."), Value::Null)
            }
        }

        "evict_artifact" => {
            let artifact_id = str_field(payload, "artifact_id");
            let Some(art) = store.get_artifact(corpus_key, &artifact_id)? else {
                return finish_mutation(store, corpus_key, req, false, true, format!("Artifact '{artifact_id}' not found."), Value::Null);
            };
            if art.sha256.is_empty() {
                return finish_mutation(store, corpus_key, req, false, true, format!("Artifact '{artifact_id}' has no local blob."), Value::Null);
            }
            if store.sha256_referenced_by_source_text(&art.sha256)? {
                return finish_mutation(
                    store,
                    corpus_key,
                    req,
                    false,
                    true,
                    format!("Refusing to evict artifact '{artifact_id}': its blob is shared with tracked source text."),
                    Value::Null,
                );
            }
            let evicted = blobs.evict_local(&art.sha256, true)?;
            if evicted {
                let backend = if art.remote_backend.is_empty() {
                    blobs.remote_backend_name().unwrap_or("remote").to_string()
                } else {
                    art.remote_backend.clone()
                };
                store.update_artifacts_storage_state_by_sha256(
                    &art.sha256,
                    BlobStorageState::RemoteOnly,
                    &backend,
                    &art.remote_uri,
                )?;
            }
            finish_mutation(
                store,
                corpus_key,
                req,
                evicted,
                false,
                format!("Evicted local copy of artifact `{artifact_id}` (remote pointer `{}`).", art.remote_uri),
                Value::Null,
            )
        }

        "export_bundle" => {
            let raw_path = opt_str(payload, "path").unwrap_or_else(|| format!("{corpus_key}.jsonl"));
            let cwd = str_field(payload, "cwd");
            let dest = resolve_user_path(&raw_path, &cwd);
            let n = store.export_jsonl_bundle(corpus_key, &dest)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                false,
                false,
                format!("Exported {n} JSONL record(s) from `{corpus_key}` to `{}`.", dest.display()),
                json!({ "path": dest.to_string_lossy(), "records": n }),
            )
        }

        "import_bundle" => {
            let raw_path = str_field(payload, "path");
            let cwd = str_field(payload, "cwd");
            let src_path = resolve_user_path(&raw_path, &cwd);
            let (s, sp, n) = import_jsonl_bundle(store, corpus_key, &src_path)?;
            finish_mutation(
                store,
                corpus_key,
                req,
                s > 0 || sp > 0 || n > 0,
                false,
                format!("Imported bundle `{}` into `{corpus_key}`: +{s} sources, +{sp} spans, +{n} notes.", src_path.display()),
                Value::Null,
            )
        }

        other => Err(format!("unknown mutation op '{other}'")),
    }
}

pub fn handle_plan_scan(
    store: &dyn CorpusStore,
    corpus_key: &str,
    req: &Value,
) -> Result<Value, String> {
    let prompt = str_field(req, "prompt");
    if prompt.is_empty() {
        return Err(String::from("prompt is required to plan an abstract scan"));
    }
    let raw_schema = req
        .get("schema")
        .ok_or_else(|| String::from("schema is required to plan an abstract scan"))?;
    let norm_schema = normalize_scan_schema(raw_schema)?;

    let all_sources = store.list_sources(corpus_key)?;
    let sc = store.span_counts_by_source(corpus_key)?;
    let nc = store.note_counts_by_source(corpus_key)?;
    let ctx = SourceEvalContext {
        span_counts: &sc,
        note_counts: &nc,
    };
    let mut matched = filter_sources(&all_sources, req, &ctx)?;
    if let Some(sb) = opt_str(req, "sort_by") {
        matched = sort_source_records(matched, &sb, &ctx)?.0;
    }
    if let Some(lim) = opt_i64(req, "limit")
        && lim > 0
    {
        matched.truncate(lim as usize);
    }

    let with_abstract: Vec<&SourceRecord> = matched
        .iter()
        .copied()
        .filter(|s| s.has_abstract())
        .collect();
    let skipped_no_abstract = matched.len().saturating_sub(with_abstract.len());
    let target_ids: Vec<String> = with_abstract.iter().map(|s| s.id.clone()).collect();
    let total_chars: usize = with_abstract
        .iter()
        .map(|s| s.abstract_text.len() + s.title.len() + prompt.len() + 300)
        .sum();
    let est_input_tokens = (total_chars / 4).max(1);

    static PLAN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let plan_nonce = PLAN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let seed = format!(
        "{corpus_key}|{}|{}|{}|{plan_nonce}",
        prompt,
        target_ids.join(","),
        now_iso8601()
    );
    let plan_id = format!("scan_{}", &sha256_hex(seed.as_bytes())[..10]);
    let plan = ScanPlanRecord {
        plan_id: plan_id.clone(),
        corpus_key: corpus_key.to_string(),
        prompt: prompt.clone(),
        schema_json: serde_json::to_value(&norm_schema).unwrap_or(Value::Null),
        filter_field: str_field(req, "filter_field"),
        tag_matches: str_field(req, "tag_matches"),
        save_fields: bool_field(req, "save_fields", true),
        field_prefix: str_field(req, "field_prefix"),
        status: String::from("planned"),
        total_items: target_ids.len(),
        created_at: now_iso8601(),
    };
    store.create_scan_plan(&plan, &target_ids)?;

    let preview = format!(
        "# Abstract Scan Plan (`{plan_id}`)\n\n- **Target papers:** {} with abstracts ({} skipped without abstract)\n- **Estimated input tokens:** ~{}\n- **Fields:** `{}`\n- **Save fields:** `{}`{}\n\nCall `scan_abstracts(plan_id=\"{plan_id}\")` to execute.",
        target_ids.len(),
        skipped_no_abstract,
        est_input_tokens,
        norm_schema.field_order.join(", "),
        plan.save_fields,
        if plan.tag_matches.is_empty() {
            String::new()
        } else {
            format!(" · **Tag matches:** `{}`", plan.tag_matches)
        }
    );

    Ok(json!({
        "ok": true,
        "plan_id": plan_id,
        "total_items": target_ids.len(),
        "skipped_no_abstract": skipped_no_abstract,
        "est_input_tokens": est_input_tokens,
        "schema": norm_schema,
        "prompt": prompt,
        "filter_field": plan.filter_field,
        "tag_matches": plan.tag_matches,
        "save_fields": plan.save_fields,
        "field_prefix": plan.field_prefix,
        "preview_markdown": preview,
    }))
}

pub fn handle_fetch_scan_batch(
    store: &dyn CorpusStore,
    plan_id: &str,
    batch_size: usize,
) -> Result<Value, String> {
    let Some(plan) = store.get_scan_plan(plan_id)? else {
        return Err(format!("scan plan '{plan_id}' not found"));
    };
    let norm_schema: science_core::scanner::NormalizedScanSchema =
        serde_json::from_value(plan.schema_json.clone())
            .map_err(|e| format!("decode scan plan schema: {e}"))?;
    let sids = store.fetch_pending_scan_source_ids(plan_id, batch_size.max(1))?;
    let mut items = Vec::with_capacity(sids.len());
    for sid in sids {
        if let Some(src) = store.get_source(&plan.corpus_key, &sid)? {
            let user_prompt = build_scan_item_prompt(&src, &plan.prompt, &norm_schema);
            items.push(ScanItemWork {
                source_id: src.id,
                title: src.title,
                user_prompt,
            });
        }
    }
    Ok(json!({
        "ok": true,
        "plan_id": plan_id,
        "items": items,
    }))
}

pub fn handle_record_scan_result(store: &dyn CorpusStore, req: &Value) -> Result<Value, String> {
    let plan_id = str_field(req, "plan_id");
    let row: ScanItemResultRow = serde_json::from_value(
        req.get("row").cloned().unwrap_or(Value::Null),
    )
    .map_err(|e| format!("invalid scan result row: {e}"))?;
    store.record_scan_item_result(&plan_id, &row)?;
    Ok(json!({ "ok": true }))
}

pub fn handle_finalize_scan(
    store: &dyn CorpusStore,
    corpus_key: &str,
    plan_id: &str,
    rlm_readonly: bool,
    req: &Value,
) -> Result<Value, String> {
    let Some(plan) = store.get_scan_plan(plan_id)? else {
        return Err(format!("scan plan '{plan_id}' not found"));
    };
    let norm_schema: science_core::scanner::NormalizedScanSchema =
        serde_json::from_value(plan.schema_json.clone())
            .map_err(|e| format!("decode scan plan schema: {e}"))?;
    let results = store.list_scan_results(plan_id)?;
    store.set_scan_plan_status(plan_id, "completed")?;

    let mut saved_fields_count = 0usize;
    let mut tagged_count = 0usize;
    if !rlm_readonly && (plan.save_fields || !plan.tag_matches.is_empty()) {
        for row in results.iter().filter(|r| r.ok) {
            if let Some(mut src) = store.get_source(corpus_key, &row.source_id)? {
                let mut changed = false;
                if plan.save_fields {
                    let mut updates = BTreeMap::new();
                    for (k, v) in &row.data {
                        let key = if plan.field_prefix.is_empty() {
                            k.clone()
                        } else {
                            format!("{}_{k}", plan.field_prefix)
                        };
                        updates.insert(key, v.clone());
                    }
                    if !merge_source_fields(&mut src.fields, &updates, &[])?.is_empty() {
                        changed = true;
                        saved_fields_count += 1;
                    }
                }
                if !plan.tag_matches.is_empty() {
                    let matched = if plan.filter_field.is_empty() {
                        true
                    } else {
                        science_core::scanner::is_truthy_json_value(row.data.get(&plan.filter_field))
                    };
                    if matched {
                        let nt = merge_tags(&src.tags, std::slice::from_ref(&plan.tag_matches), &[]);
                        if nt != src.tags {
                            src.tags = nt;
                            changed = true;
                        }
                        tagged_count += 1;
                    }
                }
                if changed {
                    store.update_source(corpus_key, &src)?;
                }
            }
        }
    }

    let markdown = format_scan_results_markdown(
        plan_id,
        &plan.prompt,
        &norm_schema.field_order,
        &results,
        (!plan.filter_field.is_empty()).then_some(plan.filter_field.as_str()),
        (!plan.tag_matches.is_empty()).then_some(plan.tag_matches.as_str()),
        saved_fields_count,
        tagged_count,
    );
    let include_ids = store.corpus_stats(corpus_key)?.sources <= 2000;
    let summary = store.corpus_summary(corpus_key, include_ids)?;
    let panel_snapshot = if bool_field(req, "include_panel_snapshot", false) {
        Some(build_panel_snapshot(store, corpus_key, req)?)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "plan_id": plan_id,
        "markdown": markdown,
        "saved_fields_count": saved_fields_count,
        "tagged_count": tagged_count,
        "mutated": saved_fields_count > 0 || tagged_count > 0,
        "summary": summary,
        "panel_snapshot": panel_snapshot,
    }))
}

#[allow(dead_code)]
fn _unused_stats(_: CorpusStats, _: &[&str]) {
    let _ = SUBSTANTIVE_METADATA_FIELDS;
}

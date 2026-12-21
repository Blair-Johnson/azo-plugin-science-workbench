use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use azo_driver_sdk::CancelToken;
use quick_xml::Reader;
use quick_xml::events::Event;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};
use reqwest::{Client, redirect};
use science_core::model::SourceRecord;
use science_core::normalize::{
    CorpusPolarity, classify_corpus_polarity, extract_arxiv_id, extract_openalex_id,
    extract_source_arxiv_id, normalize_doi, normalize_tags, normalize_title_key,
    sanitize_md_inline, source_id_sort_key, titles_match_conservatively,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

const OPENALEX_BASE: &str = "https://api.openalex.org";
const ARXIV_API_URL: &str = "https://export.arxiv.org/api/query";
const CROSSREF_BASE: &str = "https://api.crossref.org";
const DATACITE_BASE: &str = "https://api.datacite.org";

const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 20;
const MAX_QUERIES_PER_SEARCH: usize = 10;
const MAX_SNOWBALL_SEEDS: usize = 10;
const MAX_BACKWARD_SNOWBALL_BATCHES: usize = 4;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CandidateWork {
    pub title: String,
    pub authors: String,
    pub year: Option<i64>,
    pub venue: String,
    pub url: String,
    pub doi: String,
    pub abstract_text: String,
    pub citations: Option<i64>,
    pub notes: String,
    pub tags: Vec<String>,
    pub providers: Vec<String>,
    pub arxiv_id: String,
    pub openalex_id: String,
    pub referenced_works: Vec<String>,
    pub seed_links: Vec<String>,
    pub provider_rank: Option<usize>,
    pub seed_overlap: i64,
    pub corpus_links: i64,
    pub shared_refs: i64,
    pub corpus_affinity: Option<f64>,
    pub rrf_score: Option<f64>,
    pub rrf_parts: BTreeMap<String, f64>,
    pub excluded_in_corpus: bool,
}

#[derive(Clone, Debug)]
pub struct RerankWeights {
    pub citation: f64,
    pub coupling: f64,
    pub lexical: f64,
    pub provider: f64,
    pub neg_beta: f64,
    pub rrf_k: f64,
}

impl Default for RerankWeights {
    fn default() -> Self {
        Self {
            citation: 1.35,
            coupling: 0.45,
            lexical: 1.0,
            provider: 0.45,
            neg_beta: 0.35,
            rrf_k: 10.0,
        }
    }
}

pub fn parse_rerank_weights(raw: Option<&str>) -> Result<RerankWeights, String> {
    let mut w = RerankWeights::default();
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(w);
    };
    let val: Value = serde_json::from_str(s)
        .map_err(|e| format!("invalid rerank_weights JSON: {e}"))?;
    let Some(map) = val.as_object() else {
        return Err(String::from("rerank_weights must be a JSON object"));
    };
    for (k, v) in map {
        let f = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("rerank_weights.{k} must be a finite number"))?;
        match k.as_str() {
            "citation" => w.citation = f.clamp(0.0, 100.0),
            "coupling" => w.coupling = f.clamp(0.0, 100.0),
            "lexical" => w.lexical = f.clamp(0.0, 100.0),
            "provider" => w.provider = f.clamp(0.0, 100.0),
            "neg_beta" => w.neg_beta = f.clamp(0.0, 0.95),
            "rrf_k" => w.rrf_k = f.clamp(1.0, 200.0),
            other => return Err(format!("unknown rerank_weights key '{other}'")),
        }
    }
    if w.citation + w.coupling + w.lexical + w.provider <= 0.0 {
        return Err(String::from(
            "at least one of citation/coupling/lexical/provider weights must be > 0",
        ));
    }
    Ok(w)
}

fn resolve_contact_email(explicit: &str) -> String {
    let e = explicit.trim();
    if !e.is_empty() {
        return e.to_string();
    }
    for key in ["OPENALEX_EMAIL", "CROSSREF_MAILTO"] {
        if let Ok(v) = std::env::var(key)
            && !v.trim().is_empty()
        {
            return v.trim().to_string();
        }
    }
    String::new()
}

fn openalex_api_key() -> Option<String> {
    std::env::var("OPENALEX_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn arxiv_delay_secs() -> f64 {
    std::env::var("AZO_SCIENCE_ARXIV_DELAY_S")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(3.0)
}

fn build_http_client(contact_email: &str) -> Result<Client, String> {
    let ua = if contact_email.is_empty() {
        String::from("azo-science-workbench/0.3")
    } else {
        format!("azo-science-workbench/0.3 (mailto:{contact_email})")
    };
    let mut headers = HeaderMap::new();
    if let Ok(v) = HeaderValue::from_str(&ua) {
        headers.insert(USER_AGENT, v);
    }
    // Safe redirect policy: allow up to 5 HTTPS-only redirects (prevents TLS downgrade with Bearer tokens).
    let policy = redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects");
        }
        let scheme = attempt.url().scheme();
        if scheme != "https" {
            return attempt.error("disallowed non-HTTPS redirect URL scheme");
        }
        attempt.follow()
    });
    Client::builder()
        .default_headers(headers)
        .redirect(policy)
        .timeout(Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS))
        .build()
        .map_err(|e| format!("build HTTP client: {e}"))
}

async fn get_json_cancellable(
    client: &Client,
    url: &str,
    bearer: Option<&str>,
    cancel: &CancelToken,
) -> Result<Value, String> {
    let mut req = client.get(url);
    if let Some(tok) = bearer
        && let Ok(hv) = HeaderValue::from_str(&format!("Bearer {tok}"))
    {
        req = req.header(AUTHORIZATION, hv);
    }
    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err(String::from("cancelled")),
        r = req.send() => r.map_err(|e| format!("HTTP request failed ({url}): {e}"))?,
    };
    let status = resp.status();
    let text = tokio::select! {
        _ = cancel.cancelled() => return Err(String::from("cancelled")),
        t = resp.text() => t.map_err(|e| format!("read HTTP body: {e}"))?,
    };
    if !status.is_success() {
        let preview: String = text.chars().take(240).collect();
        return Err(format!("HTTP {status} from {url}: {preview}"));
    }
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON from {url}: {e}"))
}

async fn get_text_cancellable(
    client: &Client,
    url: &str,
    cancel: &CancelToken,
) -> Result<String, String> {
    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err(String::from("cancelled")),
        r = client.get(url).send() => r.map_err(|e| format!("HTTP request failed ({url}): {e}"))?,
    };
    let status = resp.status();
    let text = tokio::select! {
        _ = cancel.cancelled() => return Err(String::from("cancelled")),
        t = resp.text() => t.map_err(|e| format!("read HTTP body: {e}"))?,
    };
    if !status.is_success() {
        let preview: String = text.chars().take(240).collect();
        return Err(format!("HTTP {status} from {url}: {preview}"));
    }
    Ok(text)
}

fn reconstruct_openalex_abstract(inv: &Value) -> String {
    let Some(map) = inv.as_object() else {
        return String::new();
    };
    let mut pairs: Vec<(usize, &str)> = Vec::new();
    for (word, positions) in map {
        if let Some(arr) = positions.as_array() {
            for p in arr {
                if let Some(idx) = p.as_u64() {
                    pairs.push((idx as usize, word.as_str()));
                }
            }
        }
    }
    pairs.sort_unstable_by_key(|(pos, _)| *pos);
    pairs
        .into_iter()
        .map(|(_, w)| w)
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_citation_header_abstract(abs: &str, authors: &str) -> bool {
    let trimmed = abs.trim();
    if trimmed.is_empty() || trimmed.len() > 650 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    for cue in [
        "we propose",
        "we present",
        "we introduce",
        "we show",
        "we study",
        "we investigate",
        "this paper",
        "this work",
        "this study",
        "in this paper",
        "abstract",
    ] {
        if lower.contains(cue) {
            return false;
        }
    }
    let has_year = (1900..=2099).any(|y| lower.contains(&y.to_string()));
    let has_stub = lower.contains("proceedings")
        || lower.contains("vol.")
        || lower.contains("pp.")
        || lower.contains("doi:")
        || lower.contains("ieee")
        || lower.contains("acm");
    if !(has_year && has_stub) {
        return false;
    }
    let surnames: Vec<String> = authors
        .split([',', ';'])
        .filter_map(|a| a.split_whitespace().last())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() >= 3)
        .collect();
    let matches = surnames.iter().filter(|sn| lower.contains(sn.as_str())).count();
    matches >= 2 || (trimmed.len() <= 320 && surnames.iter().any(|sn| lower[..lower.len().min(120)].contains(sn.as_str())))
}

fn parse_openalex_work(item: &Value, rank: Option<usize>) -> Option<CandidateWork> {
    let title = item
        .get("display_name")
        .or_else(|| item.get("title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let oa_id_raw = item.get("id").and_then(Value::as_str).unwrap_or("");
    let oa_id = oa_id_raw
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let doi = item
        .get("doi")
        .and_then(Value::as_str)
        .map(normalize_doi)
        .unwrap_or_default();
    let year = item.get("publication_year").and_then(Value::as_i64);
    let citations = item.get("cited_by_count").and_then(Value::as_i64);

    let mut author_names = Vec::new();
    if let Some(arr) = item.get("authorships").and_then(Value::as_array) {
        for a in arr {
            if let Some(name) = a
                .get("author")
                .and_then(|au| au.get("display_name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                author_names.push(name.to_string());
            }
        }
    }
    let authors = if author_names.len() > 25 {
        format!(
            "{}, et al. ({} authors)",
            author_names[..25].join(", "),
            author_names.len()
        )
    } else {
        author_names.join(", ")
    };

    let venue = item
        .get("primary_location")
        .and_then(|p| p.get("source"))
        .and_then(|s| s.get("display_name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let landing_url = item
        .get("primary_location")
        .and_then(|p| p.get("landing_page_url"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let oa_url = item
        .get("open_access")
        .and_then(|o| o.get("oa_url"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let pdf_url = item
        .get("primary_location")
        .and_then(|p| p.get("pdf_url"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");

    let url = if !landing_url.is_empty() {
        landing_url.to_string()
    } else if !oa_url.is_empty() {
        oa_url.to_string()
    } else if !doi.is_empty() {
        format!("https://doi.org/{doi}")
    } else {
        oa_id_raw.to_string()
    };

    let mut abstract_text = item
        .get("abstract_inverted_index")
        .map(reconstruct_openalex_abstract)
        .unwrap_or_default();
    if is_citation_header_abstract(&abstract_text, &authors) {
        abstract_text.clear();
    }

    let arxiv_id = extract_arxiv_id(&doi)
        .or_else(|| extract_arxiv_id(&url))
        .or_else(|| extract_arxiv_id(oa_url))
        .unwrap_or_default();

    let mut note_parts = Vec::new();
    if !oa_id.is_empty() {
        note_parts.push(format!("OpenAlex: {oa_id}"));
    }
    if !arxiv_id.is_empty() {
        note_parts.push(format!("arXiv: {arxiv_id}"));
    }
    if !oa_url.is_empty() {
        note_parts.push(format!("OA URL: {oa_url}"));
    }
    if !pdf_url.is_empty() && pdf_url != oa_url {
        note_parts.push(format!("PDF URL: {pdf_url}"));
    }

    let referenced_works: Vec<String> = item
        .get("referenced_works")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .filter_map(|s| s.rsplit('/').next())
                .map(|s| s.to_ascii_uppercase())
                .collect()
        })
        .unwrap_or_default();

    Some(CandidateWork {
        title,
        authors,
        year,
        venue,
        url,
        doi,
        abstract_text,
        citations,
        notes: note_parts.join(" | "),
        tags: vec![String::from("db:openalex")],
        providers: vec![String::from("openalex")],
        arxiv_id,
        openalex_id: oa_id,
        referenced_works,
        seed_links: Vec::new(),
        provider_rank: rank,
        ..CandidateWork::default()
    })
}

const OPENALEX_SELECT: &str = "id,doi,ids,display_name,title,publication_year,cited_by_count,authorships,primary_location,open_access,abstract_inverted_index,referenced_works";

async fn search_openalex(
    client: &Client,
    query: &str,
    limit: usize,
    year_from: Option<i64>,
    year_to: Option<i64>,
    sort: &str,
    warnings: &mut Vec<String>,
    cancel: &CancelToken,
) -> Result<Vec<CandidateWork>, String> {
    let clamped = limit.clamp(1, 200);
    let key = openalex_api_key();
    let max_pages = if key.is_some() && clamped > 100 { 3 } else { 1 };
    if key.is_none() && clamped > 100 {
        warnings.push(String::from(
            "OpenAlex keyless mode caps results at 100/query (set OPENALEX_API_KEY for cursor paging).",
        ));
    }

    let mut filter_parts = Vec::new();
    if let Some(yf) = year_from {
        filter_parts.push(format!("from_publication_date:{yf}-01-01"));
    }
    if let Some(yt) = year_to {
        filter_parts.push(format!("to_publication_date:{yt}-12-31"));
    }

    let mut out = Vec::new();
    let mut cursor = String::from("*");
    for page in 0..max_pages {
        if out.len() >= clamped {
            break;
        }
        let per_page = (clamped - out.len()).min(100);
        let mut u = Url::parse(&format!("{OPENALEX_BASE}/works"))
            .map_err(|e| format!("build openalex url: {e}"))?;
        {
            let mut qp = u.query_pairs_mut();
            qp.append_pair("search", query);
            qp.append_pair("per-page", &per_page.to_string());
            qp.append_pair("select", OPENALEX_SELECT);
            if !filter_parts.is_empty() {
                qp.append_pair("filter", &filter_parts.join(","));
            }
            match sort {
                "date" => {
                    qp.append_pair("sort", "publication_date:desc");
                }
                "citations" => {
                    qp.append_pair("sort", "cited_by_count:desc");
                }
                _ => {}
            }
            if max_pages > 1 {
                qp.append_pair("cursor", &cursor);
            }
        }
        let body = get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await?;
        let Some(results) = body.get("results").and_then(Value::as_array) else {
            break;
        };
        if results.is_empty() {
            break;
        }
        for item in results {
            let rank = out.len() + 1;
            if let Some(cand) = parse_openalex_work(item, Some(rank)) {
                out.push(cand);
                if out.len() >= clamped {
                    break;
                }
            }
        }
        if page + 1 < max_pages {
            if let Some(next_c) = body
                .get("meta")
                .and_then(|m| m.get("next_cursor"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                cursor = next_c.to_string();
            } else {
                break;
            }
        }
    }
    Ok(out)
}

fn percent_encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char);
            }
            _ => {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "%{b:02X}");
            }
        }
    }
    out
}

async fn resolve_openalex_seed(
    client: &Client,
    seed: &SourceRecord,
    cancel: &CancelToken,
) -> Result<Option<Value>, String> {
    if cancel.is_cancelled() {
        return Err(String::from("cancelled"));
    }
    let key = openalex_api_key();
    if let Some(wid) = extract_openalex_id(&seed.notes) {
        let url = format!("{OPENALEX_BASE}/works/{wid}?select={OPENALEX_SELECT}");
        match get_json_cancellable(client, &url, key.as_deref(), cancel).await {
            Ok(v) => return Ok(Some(v)),
            Err(e) if e == "cancelled" => return Err(e),
            Err(_) => {}
        }
    }
    let doi_norm = normalize_doi(&seed.doi);
    if !doi_norm.is_empty() {
        let doi_enc = percent_encode_path_segment(&format!("https://doi.org/{doi_norm}"));
        if let Ok(mut u) = Url::parse(&format!("{OPENALEX_BASE}/works/{doi_enc}")) {
            u.query_pairs_mut().append_pair("select", OPENALEX_SELECT);
            match get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await {
                Ok(v) => {
                    let got_title = v
                        .get("display_name")
                        .or_else(|| v.get("title"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if seed.title.trim().is_empty()
                        || got_title.trim().is_empty()
                        || titles_match_conservatively(&seed.title, got_title)
                    {
                        return Ok(Some(v));
                    }
                }
                Err(e) if e == "cancelled" => return Err(e),
                Err(_) => {}
            }
        }
    }
    if !seed.title.trim().is_empty()
        && let Ok(mut u) = Url::parse(&format!("{OPENALEX_BASE}/works"))
    {
        u.query_pairs_mut()
            .append_pair("search", seed.title.trim())
            .append_pair("per-page", "5")
            .append_pair("select", OPENALEX_SELECT);
        match get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await {
            Ok(body) => {
                if let Some(arr) = body.get("results").and_then(Value::as_array) {
                    for item in arr {
                        let got_title = item
                            .get("display_name")
                            .or_else(|| item.get("title"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if titles_match_conservatively(&seed.title, got_title) {
                            return Ok(Some(item.clone()));
                        }
                    }
                }
            }
            Err(e) if e == "cancelled" => return Err(e),
            Err(_) => {}
        }
    }
    Ok(None)
}

async fn snowball_openalex(
    client: &Client,
    seeds: &[SourceRecord],
    direction: &str,
    max_per_seed: usize,
    year_from: Option<i64>,
    year_to: Option<i64>,
    warnings: &mut Vec<String>,
    cancel: &CancelToken,
) -> Result<Vec<CandidateWork>, String> {
    let per_seed = max_per_seed.clamp(1, 100);
    let key = openalex_api_key();
    let mut date_filters = Vec::new();
    if let Some(yf) = year_from {
        date_filters.push(format!("from_publication_date:{yf}-01-01"));
    }
    if let Some(yt) = year_to {
        date_filters.push(format!("to_publication_date:{yt}-12-31"));
    }

    if seeds.len() > MAX_SNOWBALL_SEEDS {
        warnings.push(format!(
            "Snowballing capped to first {MAX_SNOWBALL_SEEDS} of {} seeds to respect OpenAlex API limits.",
            seeds.len()
        ));
    }
    let mut out = Vec::new();
    for seed in seeds.iter().take(MAX_SNOWBALL_SEEDS) {
        if cancel.is_cancelled() {
            return Err(String::from("cancelled"));
        }
        let Some(work) = resolve_openalex_seed(client, seed, cancel).await? else {
            warnings.push(format!("Could not resolve snowball seed '{}' in OpenAlex.", seed.id));
            continue;
        };
        let wid = work
            .get("id")
            .and_then(Value::as_str)
            .and_then(|s| s.rsplit('/').next())
            .unwrap_or("")
            .to_ascii_uppercase();
        if wid.is_empty() {
            continue;
        }
        let seed_label = seed.id.clone();

        // Forward citations (`cites:W...`)
        if direction == "both" || direction == "forward" {
            let mut filter = vec![format!("cites:{wid}")];
            filter.extend(date_filters.iter().cloned());
            let mut u = Url::parse(&format!("{OPENALEX_BASE}/works"))
                .map_err(|e| format!("build forward snowball url: {e}"))?;
            u.query_pairs_mut()
                .append_pair("filter", &filter.join(","))
                .append_pair("per-page", &per_seed.to_string())
                .append_pair("sort", "cited_by_count:desc")
                .append_pair("select", OPENALEX_SELECT);
            match get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await {
                Ok(body) => {
                    if let Some(arr) = body.get("results").and_then(Value::as_array) {
                        for item in arr {
                            if let Some(mut cand) = parse_openalex_work(item, None) {
                                cand.tags.push(String::from("snowball:forward"));
                                cand.tags.push(format!("cites:{seed_label}"));
                                cand.seed_links.push(seed_label.clone());
                                out.push(cand);
                            }
                        }
                    }
                }
                Err(e) if e == "cancelled" => return Err(e),
                Err(e) => warnings.push(format!("Forward snowball failed for {seed_label}: {e}")),
            }
        }

        // Backward references (`referenced_works`)
        if direction == "both" || direction == "backward" {
            let refs: Vec<String> = work
                .get("referenced_works")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .filter_map(|s| s.rsplit('/').next())
                        .map(|s| s.to_ascii_uppercase())
                        .collect()
                })
                .unwrap_or_default();
            let mut got_for_seed = 0usize;
            for chunk in refs.chunks(50).take(MAX_BACKWARD_SNOWBALL_BATCHES) {
                if got_for_seed >= per_seed || chunk.is_empty() {
                    break;
                }
                let mut filter = vec![format!("openalex:{}", chunk.join("|"))];
                filter.extend(date_filters.iter().cloned());
                let mut u = Url::parse(&format!("{OPENALEX_BASE}/works"))
                    .map_err(|e| format!("build backward snowball url: {e}"))?;
                u.query_pairs_mut()
                    .append_pair("filter", &filter.join(","))
                    .append_pair("per-page", &chunk.len().to_string())
                    .append_pair("select", OPENALEX_SELECT);
                match get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await {
                    Ok(body) => {
                        if let Some(arr) = body.get("results").and_then(Value::as_array) {
                            for item in arr {
                                if got_for_seed >= per_seed {
                                    break;
                                }
                                if let Some(mut cand) = parse_openalex_work(item, None) {
                                    cand.tags.push(String::from("snowball:backward"));
                                    cand.tags.push(format!("cited_by:{seed_label}"));
                                    cand.seed_links.push(seed_label.clone());
                                    out.push(cand);
                                    got_for_seed += 1;
                                }
                            }
                        }
                    }
                    Err(e) if e == "cancelled" => return Err(e),
                    Err(e) => {
                        warnings.push(format!("Backward snowball failed for {seed_label}: {e}"));
                        break;
                    }
                }
            }
        }
    }
    Ok(out)
}

fn build_arxiv_search_query(raw: &str) -> (String, usize) {
    let trimmed = raw.trim();
    for prefix in [
        "ti:", "au:", "abs:", "co:", "jr:", "cat:", "rn:", "id:", "all:",
    ] {
        if trimmed.contains(prefix) {
            return (trimmed.to_string(), 0);
        }
    }
    // Tokenize quoted phrases and words, map NOT -> ANDNOT, join clauses with implicit AND
    let mut clauses = Vec::new();
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == '"' {
            i += 1;
            let start = i;
            while i < chars.len() && chars[i] != '"' {
                i += 1;
            }
            let phrase: String = chars[start..i].iter().collect();
            if i < chars.len() {
                i += 1;
            }
            if !phrase.trim().is_empty() {
                clauses.push(format!("all:\"{}\"", phrase.trim()));
            }
        } else {
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let tok: String = chars[start..i]
                .iter()
                .filter(|c| !matches!(c, '(' | ')'))
                .collect();
            if tok.is_empty() {
                continue;
            }
            match tok.as_str() {
                "AND" | "OR" | "ANDNOT" => clauses.push(tok),
                "NOT" => clauses.push(String::from("ANDNOT")),
                _ => clauses.push(format!("all:{tok}")),
            }
        }
    }
    let mut out: Vec<String> = Vec::new();
    let mut implicit_ands = 0usize;
    let is_op = |s: &str| matches!(s, "AND" | "OR" | "ANDNOT");
    for c in clauses {
        if let Some(prev) = out.last()
            && !is_op(prev.as_str())
            && !is_op(c.as_str())
        {
            out.push(String::from("AND"));
            implicit_ands += 1;
        }
        out.push(c);
    }
    (out.join(" "), implicit_ands)
}

async fn search_arxiv(
    client: &Client,
    query: &str,
    limit: usize,
    year_from: Option<i64>,
    year_to: Option<i64>,
    sort: &str,
    warnings: &mut Vec<String>,
    cancel: &CancelToken,
) -> Result<Vec<CandidateWork>, String> {
    let clamped = limit.clamp(1, 100);
    let fetch_limit = if year_from.is_some() || year_to.is_some() {
        (clamped * 2).min(150)
    } else {
        clamped
    };
    let (search_q, implicit_ands) = build_arxiv_search_query(query);
    if sort == "citations" {
        warnings.push(String::from(
            "arXiv API does not support citation sorting; falling back to relevance.",
        ));
    }
    let sort_by = if sort == "date" {
        "submittedDate"
    } else {
        "relevance"
    };
    let mut u = Url::parse(ARXIV_API_URL).map_err(|e| format!("build arxiv url: {e}"))?;
    u.query_pairs_mut()
        .append_pair("search_query", &search_q)
        .append_pair("start", "0")
        .append_pair("max_results", &fetch_limit.to_string())
        .append_pair("sortBy", sort_by)
        .append_pair("sortOrder", "descending");

    let xml_text = get_text_cancellable(client, u.as_str(), cancel).await?;
    let head: String = xml_text.chars().take(4096).collect();
    if head.contains("<!DOCTYPE") || head.contains("<!ENTITY") {
        return Err(String::from("rejected unsafe XML containing DOCTYPE/ENTITY from arXiv"));
    }

    let mut reader = Reader::from_str(&xml_text);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut in_entry = false;
    let mut in_author = false;
    let mut cur_tag = String::new();

    let mut title = String::new();
    let mut summary = String::new();
    let mut entry_id = String::new();
    let mut published = String::new();
    let mut journal_ref = String::new();
    let mut doi_raw = String::new();
    let mut primary_cat = String::new();
    let mut authors: Vec<String> = Vec::new();
    let mut out = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).to_string();
                if name == "entry" {
                    in_entry = true;
                    title.clear();
                    summary.clear();
                    entry_id.clear();
                    published.clear();
                    journal_ref.clear();
                    doi_raw.clear();
                    primary_cat.clear();
                    authors.clear();
                } else if in_entry && name == "author" {
                    in_author = true;
                } else if in_entry && name == "primary_category" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == b"term" {
                            primary_cat = String::from_utf8_lossy(&attr.value).to_string();
                        }
                    }
                }
                cur_tag = name;
            }
            Ok(Event::Empty(e)) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).to_string();
                if in_entry && name == "primary_category" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == b"term" {
                            primary_cat = String::from_utf8_lossy(&attr.value).to_string();
                        }
                    }
                }
            }
            Ok(Event::Text(t)) => {
                if in_entry {
                    let s = t
                        .unescape()
                        .map(|c| c.into_owned())
                        .unwrap_or_else(|_| String::from_utf8_lossy(t.as_ref()).into_owned());
                    match cur_tag.as_str() {
                        "title" => title.push_str(&s),
                        "summary" => summary.push_str(&s),
                        "id" => entry_id.push_str(&s),
                        "published" => published.push_str(&s),
                        "journal_ref" => journal_ref.push_str(&s),
                        "doi" => doi_raw.push_str(&s),
                        "name" if in_author => authors.push(s),
                        _ => {}
                    }
                }
            }
            Ok(Event::CData(c)) => {
                if in_entry {
                    let s = String::from_utf8_lossy(c.as_ref()).into_owned();
                    match cur_tag.as_str() {
                        "title" => title.push_str(&s),
                        "summary" => summary.push_str(&s),
                        "id" => entry_id.push_str(&s),
                        "published" => published.push_str(&s),
                        "journal_ref" => journal_ref.push_str(&s),
                        "doi" => doi_raw.push_str(&s),
                        "name" if in_author => authors.push(s),
                        _ => {}
                    }
                }
            }
            Ok(Event::End(e)) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).to_string();
                if name == "author" {
                    in_author = false;
                } else if name == "entry" && in_entry {
                    in_entry = false;
                    let clean_title = title.split_whitespace().collect::<Vec<_>>().join(" ");
                    let clean_abs = summary.split_whitespace().collect::<Vec<_>>().join(" ");
                    let year = published
                        .get(..4)
                        .and_then(|y| y.parse::<i64>().ok());
                    if let Some(yf) = year_from
                        && year.is_some_and(|y| y < yf)
                    {
                        continue;
                    }
                    if let Some(yt) = year_to
                        && year.is_some_and(|y| y > yt)
                    {
                        continue;
                    }
                    if !clean_title.is_empty() {
                        let arxiv_id = extract_arxiv_id(&entry_id).unwrap_or_default();
                        let doi = if !doi_raw.trim().is_empty() {
                            normalize_doi(&doi_raw)
                        } else if !arxiv_id.is_empty() {
                            format!("10.48550/arxiv.{arxiv_id}")
                        } else {
                            String::new()
                        };
                        let venue = if !journal_ref.trim().is_empty() {
                            journal_ref.trim().to_string()
                        } else if !arxiv_id.is_empty() && !primary_cat.is_empty() {
                            format!("arXiv:{arxiv_id} [{primary_cat}]")
                        } else if !arxiv_id.is_empty() {
                            format!("arXiv:{arxiv_id}")
                        } else {
                            String::from("arXiv")
                        };
                        let notes = if !arxiv_id.is_empty() {
                            format!("arXiv: {arxiv_id}")
                        } else {
                            String::new()
                        };
                        let rank = out.len() + 1;
                        out.push(CandidateWork {
                            title: clean_title,
                            authors: authors.join(", "),
                            year,
                            venue,
                            url: entry_id.trim().to_string(),
                            doi,
                            abstract_text: clean_abs,
                            citations: None,
                            notes,
                            tags: vec![String::from("db:arxiv")],
                            providers: vec![String::from("arxiv")],
                            arxiv_id,
                            provider_rank: Some(rank),
                            ..CandidateWork::default()
                        });
                        if out.len() >= clamped {
                            break;
                        }
                    }
                }
                cur_tag.clear();
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("parse arXiv XML: {e}")),
            _ => {}
        }
        buf.clear();
    }

    if out.is_empty() && implicit_ands >= 4 {
        warnings.push(format!(
            "arXiv returned 0 hits for '{query}' (had {} implicit AND terms — try fewer keywords or OR).",
            implicit_ands + 1
        ));
    }
    Ok(out)
}

fn strip_jats_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        if ch == '<' {
            in_tag = true;
            out.push(' ');
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'");
    let collapsed = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    for prefix in ["Abstract: ", "Abstract. ", "Abstract - ", "Abstract "] {
        if let Some(rest) = collapsed.strip_prefix(prefix) {
            return rest.trim().to_string();
        }
    }
    collapsed
}

fn parse_crossref_item(item: &Value, rank: Option<usize>) -> Option<CandidateWork> {
    let title = item
        .get("title")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let doi = item
        .get("DOI")
        .and_then(Value::as_str)
        .map(normalize_doi)
        .unwrap_or_default();
    let authors = item
        .get("author")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    let g = a.get("given").and_then(Value::as_str).unwrap_or("").trim();
                    let f = a.get("family").and_then(Value::as_str).unwrap_or("").trim();
                    let full = format!("{g} {f}").trim().to_string();
                    if full.is_empty() {
                        a.get("name").and_then(Value::as_str).map(String::from)
                    } else {
                        Some(full)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let year = ["published-print", "published-online", "issued", "created"]
        .iter()
        .find_map(|k| {
            item.get(*k)?
                .get("date-parts")?
                .as_array()?
                .first()?
                .as_array()?
                .first()?
                .as_i64()
        });
    let venue = item
        .get("container-title")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let url = item
        .get("URL")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            if !doi.is_empty() {
                format!("https://doi.org/{doi}")
            } else {
                String::new()
            }
        });
    let abstract_text = item
        .get("abstract")
        .and_then(Value::as_str)
        .map(strip_jats_xml)
        .unwrap_or_default();
    let citations = item.get("is-referenced-by-count").and_then(Value::as_i64);
    let arxiv_id = extract_arxiv_id(&doi)
        .or_else(|| extract_arxiv_id(&url))
        .unwrap_or_default();

    Some(CandidateWork {
        title,
        authors,
        year,
        venue,
        url,
        doi,
        abstract_text,
        citations,
        notes: String::new(),
        tags: vec![String::from("db:crossref")],
        providers: vec![String::from("crossref")],
        arxiv_id,
        provider_rank: rank,
        ..CandidateWork::default()
    })
}

async fn lookup_doi(
    client: &Client,
    raw_doi: &str,
    cancel: &CancelToken,
) -> Result<Option<CandidateWork>, String> {
    let doi = normalize_doi(raw_doi);
    if doi.is_empty() {
        return Ok(None);
    }
    let encoded = percent_encode_path_segment(&doi);
    let cr_url = format!("{CROSSREF_BASE}/works/{encoded}");
    match get_json_cancellable(client, &cr_url, None, cancel).await {
        Ok(body) => {
            if let Some(msg) = body.get("message")
                && let Some(cand) = parse_crossref_item(msg, Some(1))
            {
                return Ok(Some(cand));
            }
        }
        Err(e) if e == "cancelled" => return Err(e),
        Err(_) => {}
    }
    // Fallback to DataCite (arXiv, Zenodo, OSF, datasets)
    let dc_url = format!("{DATACITE_BASE}/dois/{encoded}");
    let body = get_json_cancellable(client, &dc_url, None, cancel).await?;
    let Some(attrs) = body.get("data").and_then(|d| d.get("attributes")) else {
        return Ok(None);
    };
    let title = attrs
        .get("titles")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|t| t.get("title"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if title.is_empty() {
        return Ok(None);
    }
    let authors = attrs
        .get("creators")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|c| c.get("name").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let year = attrs.get("publicationYear").and_then(Value::as_i64);
    let venue = attrs
        .get("publisher")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let url = attrs
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("https://doi.org/{doi}"));
    let abstract_text = attrs
        .get("descriptions")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find_map(|d| d.get("description").and_then(Value::as_str))
        })
        .map(strip_jats_xml)
        .unwrap_or_default();
    let citations = attrs.get("citationCount").and_then(Value::as_i64);
    let arxiv_id = extract_arxiv_id(&doi)
        .or_else(|| extract_arxiv_id(&url))
        .unwrap_or_default();
    Ok(Some(CandidateWork {
        title,
        authors,
        year,
        venue,
        url,
        doi,
        abstract_text,
        citations,
        notes: String::new(),
        tags: vec![String::from("db:datacite")],
        providers: vec![String::from("datacite")],
        arxiv_id,
        provider_rank: Some(1),
        ..CandidateWork::default()
    }))
}

async fn search_crossref(
    client: &Client,
    query: &str,
    limit: usize,
    year_from: Option<i64>,
    year_to: Option<i64>,
    cancel: &CancelToken,
) -> Result<Vec<CandidateWork>, String> {
    let rows = limit.clamp(1, 100);
    let mut u =
        Url::parse(&format!("{CROSSREF_BASE}/works")).map_err(|e| format!("crossref url: {e}"))?;
    {
        let mut qp = u.query_pairs_mut();
        qp.append_pair("query", query);
        qp.append_pair("rows", &rows.to_string());
        let mut filters = Vec::new();
        if let Some(yf) = year_from {
            filters.push(format!("from-pub-date:{yf}-01-01"));
        }
        if let Some(yt) = year_to {
            filters.push(format!("until-pub-date:{yt}-12-31"));
        }
        if !filters.is_empty() {
            qp.append_pair("filter", &filters.join(","));
        }
    }
    let body = get_json_cancellable(client, u.as_str(), None, cancel).await?;
    let mut out = Vec::new();
    if let Some(items) = body
        .get("message")
        .and_then(|m| m.get("items"))
        .and_then(Value::as_array)
    {
        for (idx, item) in items.iter().enumerate() {
            if let Some(c) = parse_crossref_item(item, Some(idx + 1)) {
                out.push(c);
            }
        }
    }
    Ok(out)
}

fn merge_candidate(dst: &mut CandidateWork, src: CandidateWork) {
    if src.abstract_text.len() > dst.abstract_text.len() {
        dst.abstract_text = src.abstract_text;
    }
    if dst.authors.is_empty() {
        dst.authors = src.authors;
    }
    if dst.year.is_none() {
        dst.year = src.year;
    }
    if dst.url.is_empty() {
        dst.url = src.url;
    }
    if dst.arxiv_id.is_empty() {
        dst.arxiv_id = src.arxiv_id;
    }
    if dst.openalex_id.is_empty() {
        dst.openalex_id = src.openalex_id;
    }
    // Prefer published non-arXiv DOI over 10.48550/arxiv.*
    if !src.doi.is_empty()
        && (dst.doi.is_empty()
            || (dst.doi.starts_with("10.48550/arxiv.") && !src.doi.starts_with("10.48550/arxiv.")))
    {
        dst.doi = src.doi;
    }
    // Prefer non-arXiv venue over arXiv venue
    if !src.venue.is_empty()
        && (dst.venue.is_empty()
            || (dst.venue.to_ascii_lowercase().starts_with("arxiv")
                && !src.venue.to_ascii_lowercase().starts_with("arxiv")))
    {
        dst.venue = src.venue;
    }
    dst.citations = match (dst.citations, src.citations) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    for p in src.providers {
        if !dst.providers.contains(&p) {
            dst.providers.push(p);
        }
    }
    dst.tags.extend(src.tags);
    dst.tags = normalize_tags(&dst.tags);
    for sl in src.seed_links {
        if !dst.seed_links.contains(&sl) {
            dst.seed_links.push(sl);
        }
    }
    for rw in src.referenced_works {
        if !dst.referenced_works.contains(&rw) {
            dst.referenced_works.push(rw);
        }
    }
    if !src.notes.is_empty() {
        let mut parts: Vec<String> = dst
            .notes
            .split('|')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        for p in src.notes.split('|').map(str::trim).filter(|s| !s.is_empty()) {
            if !parts.iter().any(|x| x == p) {
                parts.push(p.to_string());
            }
        }
        dst.notes = parts.join(" | ");
    }
    dst.provider_rank = match (dst.provider_rank, src.provider_rank) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
}

pub fn dedupe_and_merge_candidates(raw: Vec<CandidateWork>) -> Vec<CandidateWork> {
    let mut out: Vec<CandidateWork> = Vec::new();
    let mut doi_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut arxiv_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut title_idx: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for cand in raw {
        let doi = normalize_doi(&cand.doi);
        let arxiv = if !cand.arxiv_id.is_empty() {
            cand.arxiv_id.clone()
        } else {
            extract_arxiv_id(&cand.doi)
                .or_else(|| extract_arxiv_id(&cand.url))
                .unwrap_or_default()
        };
        let tkey = normalize_title_key(&cand.title);

        let existing = (!doi.is_empty())
            .then(|| doi_idx.get(&doi).copied())
            .flatten()
            .or_else(|| (!arxiv.is_empty()).then(|| arxiv_idx.get(&arxiv).copied()).flatten())
            .or_else(|| {
                title_idx.get(&tkey).and_then(|indices| {
                    indices
                        .iter()
                        .copied()
                        .find(|&idx| titles_match_conservatively(&out[idx].title, &cand.title))
                })
            });

        if let Some(idx) = existing {
            merge_candidate(&mut out[idx], cand);
            let merged_doi = normalize_doi(&out[idx].doi);
            if !merged_doi.is_empty() {
                doi_idx.entry(merged_doi).or_insert(idx);
            }
            if !out[idx].arxiv_id.is_empty() {
                arxiv_idx.entry(out[idx].arxiv_id.clone()).or_insert(idx);
            }
        } else {
            let idx = out.len();
            if !doi.is_empty() {
                doi_idx.insert(doi, idx);
            }
            if !arxiv.is_empty() {
                arxiv_idx.insert(arxiv, idx);
            }
            if !tkey.is_empty() {
                title_idx.entry(tkey).or_default().push(idx);
            }
            out.push(cand);
        }
    }
    out
}

const LEXICAL_STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "can", "all", "our", "their", "they", "which", "using", "used", "use",
    "based", "paper", "work", "study", "method", "methods", "approach", "model", "models",
    "results", "result", "show", "shows", "propose", "proposed", "present", "presented",
    "introduce", "introduced", "demonstrate", "performance", "data", "task", "tasks", "problem",
    "system", "systems", "analysis", "evaluation", "experiments", "experimental", "new", "novel",
    "also", "into", "more", "than", "such", "when", "where", "while", "between", "over", "under",
    "through", "across", "both", "each", "other", "these", "those", "only", "first", "two",
    "three", "well", "many", "most", "some", "high", "large", "small", "different", "existing",
    "various", "however", "therefore", "thus", "furthermore", "moreover", "finally", "we", "in",
    "of", "to", "on", "at", "by", "as", "an", "be", "is", "it", "or", "if",
];

fn tokenize_lexical(text: &str) -> Vec<String> {
    let stop: BTreeSet<&str> = LEXICAL_STOPWORDS.iter().copied().collect();
    let mut out = Vec::new();
    for raw in text
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
    {
        let tok = raw.trim_matches(|c| c == '_' || c == '-');
        if tok.len() < 3 || tok.bytes().all(|b| b.is_ascii_digit()) || stop.contains(tok) {
            continue;
        }
        // Light suffix stemmer matching databases.py
        let stemmed = if tok.len() > 5 && tok.ends_with("ies") {
            format!("{}y", &tok[..tok.len() - 3])
        } else if tok.len() > 6 && tok.ends_with("ing") {
            tok[..tok.len() - 3].to_string()
        } else if tok.len() > 5 && tok.ends_with("ed") {
            tok[..tok.len() - 2].to_string()
        } else if tok.len() > 4
            && tok.ends_with('s')
            && !tok.ends_with("ss")
            && !tok.ends_with("us")
            && !tok.ends_with("is")
        {
            tok[..tok.len() - 1].to_string()
        } else {
            tok.to_string()
        };
        if stemmed.len() >= 3 && !stop.contains(stemmed.as_str()) {
            out.push(stemmed);
        }
    }
    out
}

fn extract_weighted_features(
    title: &str,
    abstract_text: &str,
    findings: &str,
) -> (BTreeMap<String, f64>, BTreeMap<String, f64>) {
    let mut uni: BTreeMap<String, f64> = BTreeMap::new();
    let mut bi: BTreeMap<String, f64> = BTreeMap::new();
    for (text, weight) in [(title, 1.2f64), (abstract_text, 1.0f64), (findings, 1.0f64)] {
        if text.trim().is_empty() {
            continue;
        }
        let toks = tokenize_lexical(text);
        for t in &toks {
            *uni.entry(t.clone()).or_insert(0.0) += weight;
        }
        for pair in toks.windows(2) {
            if pair[0] != pair[1] {
                let key = format!("{}__{}", pair[0], pair[1]);
                *bi.entry(key).or_insert(0.0) += weight;
            }
        }
    }
    (uni, bi)
}

fn l2_normalize(vec: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let norm: f64 = vec.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return BTreeMap::new();
    }
    vec.iter().map(|(k, v)| (k.clone(), v / norm)).collect()
}

fn dot_maps(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
    let (small, big) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small
        .iter()
        .filter_map(|(k, v)| big.get(k).map(|bv| v * bv))
        .sum()
}

fn identity_keys_for_source(s: &SourceRecord) -> Vec<String> {
    let mut keys = Vec::new();
    let d = normalize_doi(&s.doi);
    if !d.is_empty() {
        keys.push(format!("doi:{d}"));
    }
    if let Some(ax) = extract_source_arxiv_id(s) {
        keys.push(format!("arxiv:{ax}"));
    }
    if let Some(oa) = extract_openalex_id(&s.notes) {
        keys.push(format!("oa:{oa}"));
    }
    let tk = normalize_title_key(&s.title);
    if tk.len() >= 12 {
        keys.push(format!("title:{tk}"));
    }
    keys
}

fn identity_keys_for_cand(c: &CandidateWork) -> Vec<String> {
    let mut keys = Vec::new();
    let d = normalize_doi(&c.doi);
    if !d.is_empty() {
        keys.push(format!("doi:{d}"));
    }
    if !c.arxiv_id.is_empty() {
        keys.push(format!("arxiv:{}", c.arxiv_id));
    }
    if !c.openalex_id.is_empty() {
        keys.push(format!("oa:{}", c.openalex_id));
    }
    let tk = normalize_title_key(&c.title);
    if tk.len() >= 12 {
        keys.push(format!("title:{tk}"));
    }
    keys
}

async fn fetch_corpus_citation_graph(
    client: &Client,
    positives: &[SourceRecord],
    cancel: &CancelToken,
) -> Result<(BTreeSet<String>, BTreeMap<String, BTreeSet<String>>), String> {
    if cancel.is_cancelled() {
        return Err(String::from("cancelled"));
    }
    let key = openalex_api_key();
    let mut wids: Vec<String> = Vec::new();
    let mut dois: Vec<String> = Vec::new();
    for s in positives.iter().take(50) {
        if let Some(w) = extract_openalex_id(&s.notes) {
            wids.push(w);
        } else {
            let d = normalize_doi(&s.doi);
            if !d.is_empty() {
                dois.push(format!("https://doi.org/{d}"));
            }
        }
    }
    let mut pos_wids: BTreeSet<String> = BTreeSet::new();
    let mut pos_refs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for (prefix, items) in [("openalex", wids), ("doi", dois)] {
        if items.is_empty() {
            continue;
        }
        if cancel.is_cancelled() {
            return Err(String::from("cancelled"));
        }
        let Ok(mut u) = Url::parse(&format!("{OPENALEX_BASE}/works")) else {
            continue;
        };
        u.query_pairs_mut()
            .append_pair("filter", &format!("{prefix}:{}", items.join("|")))
            .append_pair("per-page", &items.len().min(50).to_string())
            .append_pair("select", "id,doi,referenced_works");
        match get_json_cancellable(client, u.as_str(), key.as_deref(), cancel).await {
            Ok(body) => {
                if let Some(arr) = body.get("results").and_then(Value::as_array) {
                    for item in arr {
                        let wid = item
                            .get("id")
                            .and_then(Value::as_str)
                            .and_then(|s| s.rsplit('/').next())
                            .unwrap_or("")
                            .to_ascii_uppercase();
                        if wid.is_empty() {
                            continue;
                        }
                        pos_wids.insert(wid.clone());
                        let refs: BTreeSet<String> = item
                            .get("referenced_works")
                            .and_then(Value::as_array)
                            .map(|ra| {
                                ra.iter()
                                    .filter_map(Value::as_str)
                                    .filter_map(|s| s.rsplit('/').next())
                                    .map(|s| s.to_ascii_uppercase())
                                    .collect()
                            })
                            .unwrap_or_default();
                        pos_refs.insert(wid, refs);
                    }
                }
            }
            Err(e) if e == "cancelled" => return Err(e),
            Err(_) => {}
        }
    }
    Ok((pos_wids, pos_refs))
}

#[allow(clippy::too_many_arguments)]
pub fn score_and_rerank_candidates(
    candidates: &mut Vec<CandidateWork>,
    positives: &[SourceRecord],
    negatives: &[SourceRecord],
    excluded_keys: &BTreeSet<String>,
    pos_wids: &BTreeSet<String>,
    pos_refs: &BTreeMap<String, BTreeSet<String>>,
    sort: &str,
    has_queries: bool,
    has_snowball: bool,
    weights: &RerankWeights,
) {
    if candidates.is_empty() {
        return;
    }

    // 1. Mark excluded & compute citation signals
    let mut any_citation_signal = false;
    for c in candidates.iter_mut() {
        c.excluded_in_corpus = identity_keys_for_cand(c)
            .iter()
            .any(|k| excluded_keys.contains(k));
        c.seed_overlap = c.seed_links.len() as i64;
        if c.seed_overlap > 0 {
            any_citation_signal = true;
        }
        if !pos_wids.is_empty() {
            let mut direct = 0i64;
            let mut shared_set = BTreeSet::new();
            for r in &c.referenced_works {
                if pos_wids.contains(r) && *r != c.openalex_id {
                    direct += 1;
                }
            }
            for (pw, prefs) in pos_refs {
                if *pw == c.openalex_id {
                    continue;
                }
                if !c.openalex_id.is_empty() && prefs.contains(&c.openalex_id) {
                    direct += 1;
                }
                for r in &c.referenced_works {
                    if prefs.contains(r) {
                        shared_set.insert(r.clone());
                    }
                }
            }
            c.corpus_links = direct;
            c.shared_refs = shared_set.len() as i64;
            if direct > 0 || c.shared_refs >= 2 {
                any_citation_signal = true;
            }
        }
    }

    // 2. Rocchio Leave-One-Out TF-IDF lexical affinity
    let has_lexical_model = !positives.is_empty();
    if has_lexical_model {
        let mut pos_id_map: BTreeMap<String, usize> = BTreeMap::new();
        let mut pos_feats = Vec::with_capacity(positives.len());
        for (idx, p) in positives.iter().enumerate() {
            for k in identity_keys_for_source(p) {
                pos_id_map.entry(k).or_insert(idx);
            }
            pos_feats.push(extract_weighted_features(&p.title, &p.abstract_text, &p.findings));
        }
        let neg_feats: Vec<_> = negatives
            .iter()
            .map(|n| extract_weighted_features(&n.title, &n.abstract_text, ""))
            .collect();
        let cand_feats: Vec<_> = candidates
            .iter()
            .map(|c| extract_weighted_features(&c.title, &c.abstract_text, ""))
            .collect();

        let total_docs = (pos_feats.len() + neg_feats.len() + cand_feats.len()) as f64;
        let mut df_u: BTreeMap<String, usize> = BTreeMap::new();
        let mut df_b: BTreeMap<String, usize> = BTreeMap::new();
        for (u, b) in pos_feats.iter().chain(neg_feats.iter()).chain(cand_feats.iter()) {
            for k in u.keys() {
                *df_u.entry(k.clone()).or_insert(0) += 1;
            }
            for k in b.keys() {
                *df_b.entry(k.clone()).or_insert(0) += 1;
            }
        }
        let tfidf = |tf: &BTreeMap<String, f64>, df: &BTreeMap<String, usize>| {
            let mut v = BTreeMap::new();
            for (k, &raw_tf) in tf {
                let d = *df.get(k).unwrap_or(&0) as f64;
                let idf = (1.0 + (total_docs + 1.0) / (d + 1.0)).ln();
                let w = (1.0 + raw_tf.max(1.0).ln()) * idf;
                v.insert(k.clone(), w);
            }
            l2_normalize(&v)
        };

        let pos_u: Vec<_> = pos_feats.iter().map(|(u, _)| tfidf(u, &df_u)).collect();
        let pos_b: Vec<_> = pos_feats.iter().map(|(_, b)| tfidf(b, &df_b)).collect();
        let neg_u: Vec<_> = neg_feats.iter().map(|(u, _)| tfidf(u, &df_u)).collect();
        let neg_b: Vec<_> = neg_feats.iter().map(|(_, b)| tfidf(b, &df_b)).collect();

        let sum_vecs = |vecs: &[BTreeMap<String, f64>]| {
            let mut s = BTreeMap::new();
            for v in vecs {
                for (k, &val) in v {
                    *s.entry(k.clone()).or_insert(0.0) += val;
                }
            }
            s
        };
        let pos_u_sum = sum_vecs(&pos_u);
        let pos_b_sum = sum_vecs(&pos_b);
        let neg_u_unit = l2_normalize(&sum_vecs(&neg_u));
        let neg_b_unit = l2_normalize(&sum_vecs(&neg_b));

        let build_centroid = |psum: &BTreeMap<String, f64>,
                              own: Option<&BTreeMap<String, f64>>,
                              nunit: &BTreeMap<String, f64>| {
            let mut adj = psum.clone();
            if let Some(o) = own {
                for (k, &val) in o {
                    if let Some(e) = adj.get_mut(k) {
                        *e -= val;
                        if *e <= 1e-12 {
                            adj.remove(k);
                        }
                    }
                }
            }
            let punit = l2_normalize(&adj);
            if punit.is_empty() {
                return BTreeMap::new();
            }
            let mut c = BTreeMap::new();
            for (k, &pv) in &punit {
                let nv = nunit.get(k).copied().unwrap_or(0.0);
                let val = (pv - weights.neg_beta * nv).max(0.0);
                if val > 1e-12 {
                    c.insert(k.clone(), val);
                }
            }
            l2_normalize(&c)
        };

        let full_u_cent = build_centroid(&pos_u_sum, None, &neg_u_unit);
        let full_b_cent = build_centroid(&pos_b_sum, None, &neg_b_unit);

        for (i, c) in candidates.iter_mut().enumerate() {
            let cu = tfidf(&cand_feats[i].0, &df_u);
            let cb = tfidf(&cand_feats[i].1, &df_b);
            let own_idx = identity_keys_for_cand(c)
                .iter()
                .find_map(|k| pos_id_map.get(k).copied());
            let (uc, bc) = if let Some(pi) = own_idx {
                (
                    build_centroid(&pos_u_sum, Some(&pos_u[pi]), &neg_u_unit),
                    build_centroid(&pos_b_sum, Some(&pos_b[pi]), &neg_b_unit),
                )
            } else {
                (full_u_cent.clone(), full_b_cent.clone())
            };
            let mut score = match (!uc.is_empty(), !bc.is_empty()) {
                (true, true) => 0.70 * dot_maps(&cu, &uc) + 0.30 * dot_maps(&cb, &bc),
                (true, false) => dot_maps(&cu, &uc),
                (false, true) => dot_maps(&cb, &bc),
                (false, false) => 0.0,
            };
            if c.abstract_text.trim().is_empty() {
                score *= 0.75;
            }
            let clamped = (score.clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
            c.corpus_affinity = Some(clamped);
        }
    }

    // 3. RRF / score fusion reranking
    let use_rrf = (sort == "corpus" && (has_lexical_model || any_citation_signal))
        || (has_snowball
            && has_queries
            && sort == "relevance"
            && (has_lexical_model || any_citation_signal));

    if use_rrf {
        let non_excl: Vec<&CandidateWork> = candidates
            .iter()
            .filter(|c| !c.excluded_in_corpus)
            .collect();
        let pool: &[&CandidateWork] = if non_excl.is_empty() {
            &candidates.iter().collect::<Vec<_>>()
        } else {
            &non_excl
        };
        let max_direct = pool
            .iter()
            .map(|c| (2 * c.seed_overlap + c.corpus_links).max(0) as f64)
            .fold(0.0f64, f64::max);
        let max_coup = pool
            .iter()
            .map(|c| {
                if c.shared_refs < 2 {
                    0.0
                } else {
                    c.shared_refs as f64 / (c.referenced_works.len().max(1) as f64).sqrt()
                }
            })
            .fold(0.0f64, f64::max);
        let max_aff = pool
            .iter()
            .filter_map(|c| c.corpus_affinity)
            .fold(0.0f64, f64::max)
            .max(0.08);

        for (i, c) in candidates.iter_mut().enumerate() {
            let pr_rank = c.provider_rank.or_else(|| has_queries.then_some(i + 1));
            let prov = pr_rank
                .map(|r| weights.provider * (weights.rrf_k / (weights.rrf_k + r.saturating_sub(1) as f64)))
                .unwrap_or(0.0);
            let raw_direct = (2 * c.seed_overlap + c.corpus_links).max(0) as f64;
            let cit = if raw_direct > 0.0 && max_direct > 0.0 {
                weights.citation * ((raw_direct.ln_1p() / max_direct.ln_1p()).min(1.0))
            } else {
                0.0
            };
            let raw_coup = if c.shared_refs < 2 {
                0.0
            } else {
                c.shared_refs as f64 / (c.referenced_works.len().max(1) as f64).sqrt()
            };
            let coup = if raw_coup > 0.0 && max_coup > 0.0 {
                weights.coupling * (raw_coup / max_coup).min(1.0)
            } else {
                0.0
            };
            let lex = c
                .corpus_affinity
                .map(|a| weights.lexical * (a / max_aff).min(1.0))
                .unwrap_or(0.0);

            let total = ((cit + coup + lex + prov) * 100.0).round() / 100.0;
            c.rrf_score = Some(total);
            c.rrf_parts.clear();
            for (k, v) in [("cit", cit), ("coup", coup), ("lex", lex), ("prov", prov)] {
                if v >= 0.005 {
                    c.rrf_parts.insert(k.to_string(), (v * 100.0).round() / 100.0);
                }
            }
        }
        let mut indexed: Vec<(usize, CandidateWork)> = candidates.drain(..).enumerate().collect();
        indexed.sort_by(|(ia, a), (ib, b)| {
            a.excluded_in_corpus
                .cmp(&b.excluded_in_corpus)
                .then_with(|| {
                    b.rrf_score
                        .unwrap_or(0.0)
                        .partial_cmp(&a.rrf_score.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.seed_overlap.cmp(&a.seed_overlap))
                .then_with(|| b.corpus_links.cmp(&a.corpus_links))
                .then_with(|| {
                    b.corpus_affinity
                        .unwrap_or(0.0)
                        .partial_cmp(&a.corpus_affinity.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| ia.cmp(ib))
        });
        *candidates = indexed.into_iter().map(|(_, c)| c).collect();
    } else if has_snowball && !has_queries && sort == "relevance" {
        candidates.sort_by(|a, b| {
            a.excluded_in_corpus
                .cmp(&b.excluded_in_corpus)
                .then_with(|| b.seed_overlap.cmp(&a.seed_overlap))
                .then_with(|| b.corpus_links.cmp(&a.corpus_links))
                .then_with(|| b.shared_refs.cmp(&a.shared_refs))
                .then_with(|| {
                    b.corpus_affinity
                        .unwrap_or(0.0)
                        .partial_cmp(&a.corpus_affinity.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.citations.unwrap_or(-1).cmp(&a.citations.unwrap_or(-1)))
        });
    } else if sort == "date" {
        candidates.sort_by(|a, b| {
            b.year
                .unwrap_or(i64::MIN)
                .cmp(&a.year.unwrap_or(i64::MIN))
                .then_with(|| b.citations.unwrap_or(-1).cmp(&a.citations.unwrap_or(-1)))
        });
    } else if sort == "citations" {
        candidates.sort_by(|a, b| {
            b.citations
                .unwrap_or(-1)
                .cmp(&a.citations.unwrap_or(-1))
                .then_with(|| b.year.unwrap_or(i64::MIN).cmp(&a.year.unwrap_or(i64::MIN)))
        });
    }
}

pub struct DbSearchRequest {
    pub queries: Vec<String>,
    pub providers: Vec<String>,
    pub max_results_per_source: usize,
    pub year_from: Option<i64>,
    pub year_to: Option<i64>,
    pub sort: String,
    pub rerank_weights: RerankWeights,
    pub snowball_seeds: Vec<SourceRecord>,
    pub snowball_direction: String,
    pub snowball_max_per_seed: usize,
    pub contact_email: String,
    pub corpus_sources: Vec<SourceRecord>,
}

pub struct DbSearchOutput {
    pub candidates: Vec<CandidateWork>,
    pub warnings: Vec<String>,
}

pub async fn run_database_search(
    req: &DbSearchRequest,
    cancel: &CancelToken,
) -> Result<DbSearchOutput, String> {
    let email = resolve_contact_email(&req.contact_email);
    let client = build_http_client(&email)?;
    let mut warnings = Vec::new();
    let mut raw_candidates = Vec::new();

    let providers: Vec<String> = if req.providers.is_empty() {
        vec![String::from("openalex"), String::from("arxiv")]
    } else {
        req.providers
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect()
    };

    let delay_s = arxiv_delay_secs();
    let mut arxiv_calls = 0usize;

    for query in req.queries.iter().take(MAX_QUERIES_PER_SEARCH) {
        let q = query.trim();
        if q.is_empty() {
            continue;
        }
        for prov in &providers {
            if cancel.is_cancelled() {
                return Err(String::from("cancelled"));
            }
            match prov.as_str() {
                "openalex" => {
                    match search_openalex(
                        &client,
                        q,
                        req.max_results_per_source,
                        req.year_from,
                        req.year_to,
                        &req.sort,
                        &mut warnings,
                        cancel,
                    )
                    .await
                    {
                        Ok(res) => raw_candidates.extend(res),
                        Err(e) if e == "cancelled" => return Err(e),
                        Err(e) => warnings.push(format!("OpenAlex query '{q}' failed: {e}")),
                    }
                }
                "arxiv" => {
                    if arxiv_calls > 0 && delay_s > 0.0 {
                        tokio::select! {
                            _ = cancel.cancelled() => return Err(String::from("cancelled")),
                            _ = tokio::time::sleep(Duration::from_secs_f64(delay_s)) => {}
                        }
                    }
                    arxiv_calls += 1;
                    match search_arxiv(
                        &client,
                        q,
                        req.max_results_per_source,
                        req.year_from,
                        req.year_to,
                        &req.sort,
                        &mut warnings,
                        cancel,
                    )
                    .await
                    {
                        Ok(res) => raw_candidates.extend(res),
                        Err(e) if e == "cancelled" => return Err(e),
                        Err(e) => warnings.push(format!("arXiv query '{q}' failed: {e}")),
                    }
                }
                "crossref" => {
                    match search_crossref(
                        &client,
                        q,
                        req.max_results_per_source,
                        req.year_from,
                        req.year_to,
                        cancel,
                    )
                    .await
                    {
                        Ok(res) => raw_candidates.extend(res),
                        Err(e) if e == "cancelled" => return Err(e),
                        Err(e) => warnings.push(format!("Crossref query '{q}' failed: {e}")),
                    }
                }
                other => warnings.push(format!("Unknown database provider '{other}' ignored.")),
            }
        }
    }

    if !req.snowball_seeds.is_empty() {
        match snowball_openalex(
            &client,
            &req.snowball_seeds,
            &req.snowball_direction,
            req.snowball_max_per_seed,
            req.year_from,
            req.year_to,
            &mut warnings,
            cancel,
        )
        .await
        {
            Ok(res) => raw_candidates.extend(res),
            Err(e) if e == "cancelled" => return Err(e),
            Err(e) => warnings.push(format!("Snowballing failed: {e}")),
        }
    }

    let mut candidates = dedupe_and_merge_candidates(raw_candidates);

    // Corpus polarity + citation graph + Rocchio/RRF reranking
    let mut positives = Vec::new();
    let mut negatives = Vec::new();
    let mut excluded_keys = BTreeSet::new();
    for s in &req.corpus_sources {
        match classify_corpus_polarity(s) {
            CorpusPolarity::Positive => positives.push(s.clone()),
            CorpusPolarity::Negative => {
                for k in identity_keys_for_source(s) {
                    excluded_keys.insert(k);
                }
                negatives.push(s.clone());
            }
            CorpusPolarity::Neutral => {}
        }
    }
    positives.sort_by(|a, b| {
        (!a.pinned)
            .cmp(&(!b.pinned))
            .then_with(|| (!a.has_abstract()).cmp(&(!b.has_abstract())))
            .then_with(|| source_id_sort_key(&a.id).cmp(&source_id_sort_key(&b.id)))
    });
    negatives.sort_by(|a, b| {
        (!a.has_abstract())
            .cmp(&(!b.has_abstract()))
            .then_with(|| source_id_sort_key(&a.id).cmp(&source_id_sort_key(&b.id)))
    });

    let has_oa = candidates
        .iter()
        .any(|c| !c.openalex_id.is_empty() || !c.referenced_works.is_empty());
    let (pos_wids, pos_refs) = if !positives.is_empty() && has_oa {
        fetch_corpus_citation_graph(&client, &positives, cancel).await?
    } else {
        (BTreeSet::new(), BTreeMap::new())
    };

    score_and_rerank_candidates(
        &mut candidates,
        &positives,
        &negatives,
        &excluded_keys,
        &pos_wids,
        &pos_refs,
        &req.sort,
        !req.queries.is_empty(),
        !req.snowball_seeds.is_empty(),
        &req.rerank_weights,
    );

    Ok(DbSearchOutput {
        candidates,
        warnings,
    })
}

pub async fn run_doi_search(
    doi: &str,
    query: &str,
    max_results: usize,
    year_from: Option<i64>,
    year_to: Option<i64>,
    contact_email: &str,
    cancel: &CancelToken,
) -> Result<DbSearchOutput, String> {
    let email = resolve_contact_email(contact_email);
    let client = build_http_client(&email)?;
    let mut warnings = Vec::new();
    let mut cands = Vec::new();

    if !doi.trim().is_empty() {
        match lookup_doi(&client, doi, cancel).await {
            Ok(Some(c)) => cands.push(c),
            Ok(None) => warnings.push(format!("No record found for DOI '{doi}'.")),
            Err(e) if e == "cancelled" => return Err(e),
            Err(e) => warnings.push(format!("DOI lookup failed for '{doi}': {e}")),
        }
    } else if !query.trim().is_empty() {
        cands = search_crossref(&client, query, max_results, year_from, year_to, cancel).await?;
    } else {
        return Err(String::from("provide either 'doi' or 'query' for search_doi"));
    }

    Ok(DbSearchOutput {
        candidates: dedupe_and_merge_candidates(cands),
        warnings,
    })
}

pub fn format_db_search_markdown(
    heading: &str,
    candidates: &[CandidateWork],
    ingested_ids: &BTreeMap<usize, (String, bool)>,
    warnings: &[String],
) -> String {
    let mut md = format!("# {heading}\n\n- **Candidates:** {}\n", candidates.len());
    if !warnings.is_empty() {
        md.push_str("- **Warnings:**\n");
        for w in warnings {
            md.push_str(&format!("  - {w}\n"));
        }
    }
    md.push('\n');
    for (idx, c) in candidates.iter().enumerate() {
        let mut header = format!("## {}. {}", idx + 1, sanitize_md_inline(&c.title, 200));
        if let Some((sid, is_new)) = ingested_ids.get(&idx) {
            header.push_str(&format!(
                " (`{sid}`{})",
                if *is_new { " — new" } else { " — existing" }
            ));
        }
        md.push_str(&header);
        md.push('\n');
        let mut meta = Vec::new();
        if let Some(y) = c.year {
            meta.push(format!("Year: {y}"));
        }
        if !c.authors.is_empty() {
            meta.push(format!("Authors: {}", sanitize_md_inline(&c.authors, 120)));
        }
        if !c.venue.is_empty() {
            meta.push(format!("Venue: {}", sanitize_md_inline(&c.venue, 80)));
        }
        if let Some(cites) = c.citations {
            meta.push(format!("Citations: {cites}"));
        }
        if !c.doi.is_empty() {
            meta.push(format!("DOI: {}", c.doi));
        }
        if let Some(score) = c.rrf_score {
            meta.push(format!("RRF: {score:.2}"));
        }
        if let Some(aff) = c.corpus_affinity {
            meta.push(format!("Affinity: {aff:.3}"));
        }
        if !meta.is_empty() {
            md.push_str(&format!("- {}\n", meta.join(" · ")));
        }
        if !c.url.is_empty() {
            md.push_str(&format!("- URL: {}\n", c.url));
        }
        if !c.abstract_text.is_empty() {
            md.push_str(&format!("\n{}\n", c.abstract_text.trim()));
        }
        md.push('\n');
    }
    md
}

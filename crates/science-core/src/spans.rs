use regex::RegexBuilder;
use serde_json::json;

use crate::model::SpanRecord;
use crate::normalize::sha256_hex;

pub const MAX_REGEX_PATTERN_LEN: usize = 2000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanMatch {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub line_start: i64,
    pub line_end: i64,
    pub buffer_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanMatchError {
    pub code: &'static str,
    pub message: String,
}

impl SpanMatchError {
    pub fn new(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }
}

impl std::fmt::Display for SpanMatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

fn byte_to_char_offset(text: &str, byte_idx: usize) -> usize {
    text[..byte_idx].chars().count()
}

fn line_number_at_byte(text: &str, byte_idx: usize) -> i64 {
    text[..byte_idx].bytes().filter(|&b| b == b'\n').count() as i64 + 1
}

fn compile_multiline_regex(pat: &str, label: &str) -> Result<regex::Regex, SpanMatchError> {
    if pat.trim().is_empty() {
        return Err(SpanMatchError::new(
            "invalid_regex",
            format!("{label} must not be empty"),
        ));
    }
    if pat.chars().count() > MAX_REGEX_PATTERN_LEN {
        return Err(SpanMatchError::new(
            "regex_too_long",
            format!("{label} exceeds {MAX_REGEX_PATTERN_LEN} characters"),
        ));
    }
    RegexBuilder::new(pat)
        .multi_line(true)
        .build()
        .map_err(|e| SpanMatchError::new("invalid_regex", format!("invalid {label}: {e}")))
}

/// Linear-time Thompson NFA (`regex`) span matcher (immune to ReDoS).
pub fn match_regex_span(
    text: &str,
    start_regex: &str,
    end_regex: &str,
    occurrence: Option<i64>,
    max_span_chars: usize,
) -> Result<SpanMatch, SpanMatchError> {
    if text.is_empty() {
        return Err(SpanMatchError::new(
            "empty_buffer",
            "tracked buffer is empty",
        ));
    }
    if let Some(occ) = occurrence
        && occ < 1
    {
        return Err(SpanMatchError::new(
            "invalid_occurrence",
            "occurrence must be a positive integer (>= 1)",
        ));
    }

    let start_pat = compile_multiline_regex(start_regex, "start_regex")?;
    let end_pat = compile_multiline_regex(end_regex, "end_regex")?;

    let start_matches: Vec<(usize, usize)> = start_pat
        .find_iter(text)
        .map(|m| (m.start(), m.end()))
        .collect();
    if start_matches.is_empty() {
        return Err(SpanMatchError::new(
            "start_no_match",
            "start_regex did not match anywhere in the tracked buffer",
        ));
    }

    let pair_for_start = |sm_start: usize, sm_end: usize| -> Option<(usize, usize)> {
        let mut search_pos = sm_start;
        while search_pos <= text.len() {
            let em = end_pat.find_at(text, search_pos)?;
            if em.end() >= sm_end {
                return Some((sm_start, em.end()));
            }
            if em.end() > search_pos {
                search_pos = em.end();
            } else if let Some(ch) = text[search_pos..].chars().next() {
                search_pos += ch.len_utf8();
            } else {
                break;
            }
        }
        None
    };

    let (byte_start, byte_end) = if let Some(occ) = occurrence {
        let idx = (occ - 1) as usize;
        if idx >= start_matches.len() {
            return Err(SpanMatchError::new(
                "occurrence_out_of_range",
                format!(
                    "occurrence={occ} out of range (start_regex matched {} time(s))",
                    start_matches.len()
                ),
            ));
        }
        let (sm_s, sm_e) = start_matches[idx];
        pair_for_start(sm_s, sm_e).ok_or_else(|| {
            SpanMatchError::new(
                "end_no_match",
                format!("end_regex did not match at or after start occurrence {occ}"),
            )
        })?
    } else {
        let mut pairs = Vec::new();
        for &(sm_s, sm_e) in &start_matches {
            if let Some(p) = pair_for_start(sm_s, sm_e) {
                pairs.push(p);
            }
        }
        if pairs.is_empty() {
            return Err(SpanMatchError::new(
                "end_no_match",
                "end_regex did not match at or after any start_regex match",
            ));
        }
        if pairs.len() > 1 {
            let cues: Vec<String> = pairs
                .iter()
                .take(6)
                .map(|(bs, _)| format!("L{}", line_number_at_byte(text, *bs)))
                .collect();
            return Err(SpanMatchError::new(
                "ambiguous",
                format!(
                    "anchors matched {} spans (lines: {}); tighten anchors or set occurrence",
                    pairs.len(),
                    cues.join(", ")
                ),
            ));
        }
        pairs[0]
    };

    let quote = &text[byte_start..byte_end];
    if quote.trim().is_empty() {
        return Err(SpanMatchError::new(
            "empty_match",
            "matched span contains only whitespace",
        ));
    }
    let quote_chars = quote.chars().count();
    if quote_chars > max_span_chars {
        return Err(SpanMatchError::new(
            "span_too_large",
            format!("matched span is {quote_chars} chars, exceeding max_span_chars={max_span_chars}"),
        ));
    }

    let char_start = byte_to_char_offset(text, byte_start);
    let char_end = char_start + quote_chars;
    let line_start = line_number_at_byte(text, byte_start);
    let trimmed_for_lines = quote.strip_suffix('\n').unwrap_or(quote);
    let line_end = line_start + trimmed_for_lines.bytes().filter(|&b| b == b'\n').count() as i64;
    let buffer_sha256 = sha256_hex(text.as_bytes());

    Ok(SpanMatch {
        quote: quote.to_string(),
        char_start,
        char_end,
        byte_start,
        byte_end,
        line_start,
        line_end,
        buffer_sha256,
    })
}

pub fn compile_literal_anchor_regex(literal: &str, typographic_flex: bool) -> String {
    let tokens: Vec<&str> = literal.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }
    let mut parts = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if !typographic_flex {
            parts.push(regex::escape(tok));
        } else {
            let mut out = String::new();
            for ch in tok.chars() {
                match ch {
                    '\'' | '\u{2018}' | '\u{2019}' => out.push_str("['\u{2018}\u{2019}]"),
                    '"' | '\u{201C}' | '\u{201D}' => out.push_str("[\"\u{201C}\u{201D}]"),
                    '-' | '\u{2013}' | '\u{2014}' => out.push_str("[\\-\u{2013}\u{2014}]"),
                    '%' => out.push_str("\\\\?%"),
                    other => {
                        let mut buf = [0u8; 4];
                        out.push_str(&regex::escape(other.encode_utf8(&mut buf)));
                    }
                }
            }
            parts.push(out);
        }
    }
    parts.join(r"\s+")
}

/// Expands `[byte_start, byte_end)` to enclosing blank-line-delimited paragraph boundaries
/// if the result stays within `max_span_chars`.
pub fn expand_to_paragraph_boundaries(
    text: &str,
    byte_start: usize,
    byte_end: usize,
    max_span_chars: usize,
) -> (usize, usize, bool) {
    let sep = regex::Regex::new(r"\r?\n[ \t\x0c]*\r?\n").expect("valid static regex");

    // Trim leading/trailing whitespace inside [byte_start..byte_end] before scanning outward
    // so a regex matching a leading/trailing newline never crosses a blank-line paragraph break.
    let mut inner_start = byte_start;
    while inner_start < byte_end {
        let ch = text[inner_start..byte_end].chars().next().unwrap();
        if ch.is_whitespace() {
            inner_start += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut inner_end = byte_end;
    while inner_end > inner_start {
        let ch = text[inner_start..inner_end].chars().next_back().unwrap();
        if ch.is_whitespace() {
            inner_end -= ch.len_utf8();
        } else {
            break;
        }
    }

    let mut para_start = sep
        .find_iter(&text[..inner_start])
        .last()
        .map(|m| m.end())
        .unwrap_or(0)
        .min(byte_start);
    while para_start < byte_start {
        let ch = text[para_start..].chars().next().unwrap();
        if ch.is_whitespace() {
            para_start += ch.len_utf8();
        } else {
            break;
        }
    }

    let mut para_end = sep
        .find(&text[inner_end..])
        .map(|m| inner_end + m.start())
        .unwrap_or(text.len())
        .max(byte_end);
    while para_end > byte_end {
        let ch = text[..para_end].chars().next_back().unwrap();
        if ch.is_whitespace() {
            para_end -= ch.len_utf8();
        } else {
            break;
        }
    }

    if para_start == byte_start && para_end == byte_end {
        return (byte_start, byte_end, false);
    }
    if text[para_start..para_end].chars().count() > max_span_chars {
        return (byte_start, byte_end, false);
    }
    (para_start, para_end, true)
}

fn escape_slice_within_limit(slice: &str, max_escaped_len: usize) -> String {
    let mut out = String::new();
    for ch in slice.chars() {
        let mut buf = [0u8; 4];
        let esc = regex::escape(ch.encode_utf8(&mut buf));
        if out.len() + esc.len() > max_escaped_len {
            break;
        }
        out.push_str(&esc);
    }
    out
}

fn find_occurrence_index(text: &str, start_re: &str, target_byte_start: usize) -> Option<i64> {
    let pat = RegexBuilder::new(start_re).multi_line(true).build().ok()?;
    for (idx, m) in pat.find_iter(text).enumerate() {
        if m.start() == target_byte_start {
            return Some((idx + 1) as i64);
        }
    }
    None
}

pub fn compile_self_healing_pair(
    text: &str,
    byte_start: usize,
    byte_end: usize,
    max_span_chars: usize,
) -> Result<(String, String, Option<i64>), SpanMatchError> {
    let slice = &text[byte_start..byte_end];
    let tokens: Vec<&str> = slice.split_whitespace().collect();
    let mut fallback: Option<(String, String, Option<i64>)> = None;

    if !tokens.is_empty() {
        let mut windows = vec![6usize, 10, 16, 24, 36, tokens.len()];
        windows.sort_unstable();
        windows.dedup();
        for w in windows {
            let take = w.min(tokens.len());
            let s_re = compile_literal_anchor_regex(&tokens[..take].join(" "), false);
            let e_re =
                compile_literal_anchor_regex(&tokens[tokens.len() - take..].join(" "), false);
            if s_re.chars().count() > MAX_REGEX_PATTERN_LEN
                || e_re.chars().count() > MAX_REGEX_PATTERN_LEN
            {
                continue;
            }
            if let Ok(m) = match_regex_span(text, &s_re, &e_re, None, max_span_chars)
                && m.byte_start == byte_start
                && m.byte_end == byte_end
            {
                return Ok((s_re, e_re, None));
            }
            if fallback.is_none()
                && let Some(occ) = find_occurrence_index(text, &s_re, byte_start)
                && let Ok(m) = match_regex_span(text, &s_re, &e_re, Some(occ), max_span_chars)
                && m.byte_start == byte_start
                && m.byte_end == byte_end
            {
                fallback = Some((s_re, e_re, Some(occ)));
            }
        }
    }

    if let Some(fb) = fallback {
        return Ok(fb);
    }

    // Raw prefix/suffix escape fallback
    let prefix_chars: String = slice.chars().take(180).collect();
    let suffix_chars: String = slice
        .chars()
        .rev()
        .take(180)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let s_re = escape_slice_within_limit(&prefix_chars, MAX_REGEX_PATTERN_LEN);
    let e_re = escape_slice_within_limit(&suffix_chars, MAX_REGEX_PATTERN_LEN);
    if !s_re.is_empty() && !e_re.is_empty() {
        if let Ok(m) = match_regex_span(text, &s_re, &e_re, None, max_span_chars)
            && m.byte_start == byte_start
            && m.byte_end == byte_end
        {
            return Ok((s_re, e_re, None));
        }
        if let Some(occ) = find_occurrence_index(text, &s_re, byte_start)
            && let Ok(m) = match_regex_span(text, &s_re, &e_re, Some(occ), max_span_chars)
            && m.byte_start == byte_start
            && m.byte_end == byte_end
        {
            return Ok((s_re, e_re, Some(occ)));
        }
    }

    Err(SpanMatchError::new(
        "compile_failed",
        "could not compile self-healing regex anchors for matched span",
    ))
}

#[derive(Clone, Debug)]
pub struct ResolvedAnchors {
    pub start_regex: String,
    pub end_regex: String,
    pub occurrence: Option<i64>,
    pub matched: SpanMatch,
    pub expanded: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_attribute_span_anchors(
    text: &str,
    quote: Option<&str>,
    start_text: Option<&str>,
    end_text: Option<&str>,
    start_regex: Option<&str>,
    end_regex: Option<&str>,
    occurrence: Option<i64>,
    expand_paragraphs: bool,
    max_span_chars: usize,
) -> Result<ResolvedAnchors, SpanMatchError> {
    let has_quote = quote.is_some_and(|s| !s.trim().is_empty());
    let has_lit = start_text.is_some_and(|s| !s.trim().is_empty())
        || end_text.is_some_and(|s| !s.trim().is_empty());
    let has_re = start_regex.is_some_and(|s| !s.trim().is_empty())
        || end_regex.is_some_and(|s| !s.trim().is_empty());

    let mode_count = usize::from(has_quote) + usize::from(has_lit) + usize::from(has_re);
    if mode_count == 0 {
        return Err(SpanMatchError::new(
            "missing_anchor",
            "provide quote, start_text+end_text, or start_regex+end_regex",
        ));
    }
    if mode_count > 1 {
        return Err(SpanMatchError::new(
            "conflicting_anchors",
            "provide only one anchor mode (quote, start_text+end_text, or start_regex+end_regex)",
        ));
    }

    if has_quote {
        let q = quote.unwrap().trim();
        let strict = compile_literal_anchor_regex(q, false);
        let m = if strict.len() <= MAX_REGEX_PATTERN_LEN {
            match match_regex_span(text, &strict, &strict, occurrence, max_span_chars) {
                Ok(m) => m,
                Err(e)
                    if matches!(
                        e.code,
                        "start_no_match" | "end_no_match" | "occurrence_out_of_range"
                    ) =>
                {
                    let flex = compile_literal_anchor_regex(q, true);
                    if flex.len() <= MAX_REGEX_PATTERN_LEN {
                        match_regex_span(text, &flex, &flex, occurrence, max_span_chars)?
                    } else {
                        let head: String = q.chars().take(160).collect();
                        let tail: String = q
                            .chars()
                            .rev()
                            .take(160)
                            .collect::<String>()
                            .chars()
                            .rev()
                            .collect();
                        let hs = compile_literal_anchor_regex(head.trim(), true);
                        let ts = compile_literal_anchor_regex(tail.trim(), true);
                        match_regex_span(text, &hs, &ts, occurrence, max_span_chars)?
                    }
                }
                Err(e) => return Err(e),
            }
        } else {
            // Long verbatim quote (>2000 escaped regex chars): anchor via head + tail slices
            let head: String = q.chars().take(180).collect();
            let tail: String = q
                .chars()
                .rev()
                .take(180)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let hs_strict = compile_literal_anchor_regex(head.trim(), false);
            let ts_strict = compile_literal_anchor_regex(tail.trim(), false);
            match match_regex_span(text, &hs_strict, &ts_strict, occurrence, max_span_chars) {
                Ok(m) => m,
                Err(e)
                    if matches!(
                        e.code,
                        "start_no_match" | "end_no_match" | "occurrence_out_of_range"
                    ) =>
                {
                    let hs_flex = compile_literal_anchor_regex(head.trim(), true);
                    let ts_flex = compile_literal_anchor_regex(tail.trim(), true);
                    match_regex_span(text, &hs_flex, &ts_flex, occurrence, max_span_chars)?
                }
                Err(e) => return Err(e),
            }
        };
        let (bs, be, expanded) = if expand_paragraphs {
            expand_to_paragraph_boundaries(text, m.byte_start, m.byte_end, max_span_chars)
        } else {
            (m.byte_start, m.byte_end, false)
        };
        let (s_re, e_re, final_occ) = compile_self_healing_pair(text, bs, be, max_span_chars)?;
        let final_match = match_regex_span(text, &s_re, &e_re, final_occ, max_span_chars)?;
        return Ok(ResolvedAnchors {
            start_regex: s_re,
            end_regex: e_re,
            occurrence: final_occ,
            matched: final_match,
            expanded,
        });
    }

    if has_lit {
        let st = start_text.unwrap_or("").trim();
        let et = end_text.unwrap_or("").trim();
        if st.is_empty() || et.is_empty() {
            return Err(SpanMatchError::new(
                "missing_anchor",
                "both start_text and end_text are required",
            ));
        }
        let s_strict = compile_literal_anchor_regex(st, false);
        let e_strict = compile_literal_anchor_regex(et, false);
        let (mut s_re, mut e_re, m) =
            match match_regex_span(text, &s_strict, &e_strict, occurrence, max_span_chars) {
                Ok(m) => (s_strict, e_strict, m),
                Err(e)
                    if matches!(
                        e.code,
                        "start_no_match" | "end_no_match" | "occurrence_out_of_range"
                    ) =>
                {
                    let s_flex = compile_literal_anchor_regex(st, true);
                    let e_flex = compile_literal_anchor_regex(et, true);
                    let m = match_regex_span(text, &s_flex, &e_flex, occurrence, max_span_chars)?;
                    (s_flex, e_flex, m)
                }
                Err(e) => return Err(e),
            };
        let mut final_occ = occurrence;
        let mut expanded = false;
        let mut final_match = m;
        if expand_paragraphs {
            let (bs, be, did_expand) = expand_to_paragraph_boundaries(
                text,
                final_match.byte_start,
                final_match.byte_end,
                max_span_chars,
            );
            if did_expand {
                let (cs, ce, cocc) = compile_self_healing_pair(text, bs, be, max_span_chars)?;
                final_match = match_regex_span(text, &cs, &ce, cocc, max_span_chars)?;
                s_re = cs;
                e_re = ce;
                final_occ = cocc;
                expanded = true;
            }
        }
        return Ok(ResolvedAnchors {
            start_regex: s_re,
            end_regex: e_re,
            occurrence: final_occ,
            matched: final_match,
            expanded,
        });
    }

    let sr = start_regex.unwrap_or("").trim();
    let er = end_regex.unwrap_or("").trim();
    if sr.is_empty() || er.is_empty() {
        return Err(SpanMatchError::new(
            "missing_anchor",
            "both start_regex and end_regex are required",
        ));
    }
    let m = match_regex_span(text, sr, er, occurrence, max_span_chars)?;
    if expand_paragraphs {
        let (bs, be, did_expand) =
            expand_to_paragraph_boundaries(text, m.byte_start, m.byte_end, max_span_chars);
        if did_expand {
            let (cs, ce, cocc) = compile_self_healing_pair(text, bs, be, max_span_chars)?;
            let final_match = match_regex_span(text, &cs, &ce, cocc, max_span_chars)?;
            return Ok(ResolvedAnchors {
                start_regex: cs,
                end_regex: ce,
                occurrence: cocc,
                matched: final_match,
                expanded: true,
            });
        }
    }
    Ok(ResolvedAnchors {
        start_regex: sr.to_string(),
        end_regex: er.to_string(),
        occurrence,
        matched: m,
        expanded: false,
    })
}

/// Synthesizes `scispan_<id>` JSON on the fly (zero duplicate storage in SQLite!).
pub fn build_span_buffer_json(span: &SpanRecord) -> String {
    if let Some(ref raw) = span.raw_buffer_json
        && !raw.trim().is_empty()
    {
        return raw.clone();
    }
    if span.mode == "exact_file" {
        let obj = json!({
            "schema": "azo.science-span",
            "version": 1,
            "span_id": span.id,
            "source_id": span.source_id,
            "file": {
                "path": span.file_path.clone().unwrap_or_default(),
                "encoding": "utf-8",
                "hash": {
                    "algorithm": "sha256",
                    "hex": span.file_sha256.clone().unwrap_or_default(),
                }
            },
            "span": {
                "text": span.quote,
                "byte_start": span.byte_start,
                "byte_end": span.byte_end,
                "char_start": span.char_start,
                "char_end": span.char_end,
                "line_start": span.line_start,
                "line_end": span.line_end,
            }
        });
        return serde_json::to_string_pretty(&obj).unwrap_or_default();
    }
    let obj = json!({
        "schema": "azo.science-span",
        "version": 2,
        "span_id": span.id,
        "source_id": span.source_id,
        "target_buffer": span.target_buffer,
        "buffer_sha256": span.buffer_sha256,
        "match_status": span.match_status,
        "claim": span.claim,
        "match": {
            "mode": "regex_buffer",
            "start_regex": span.start_regex,
            "end_regex": span.end_regex,
            "occurrence": span.occurrence,
        },
        "span": {
            "text": span.quote,
            "char_start": span.char_start,
            "char_end": span.char_end,
            "line_start": span.line_start,
            "line_end": span.line_end,
        }
    });
    serde_json::to_string_pretty(&obj).unwrap_or_default()
}

/// Revalidates a single `regex_buffer` span against new tracked buffer text.
/// Returns `true` if the span became stale, `false` if matched (or non-regex_buffer).
pub fn revalidate_span_inplace(
    span: &mut SpanRecord,
    new_text: Option<&str>,
    max_span_chars: usize,
) -> bool {
    if span.mode != "regex_buffer" {
        return false;
    }
    let Some(text) = new_text.filter(|t| !t.is_empty()) else {
        mark_span_stale(span, "tracked buffer is empty or removed");
        return true;
    };
    match match_regex_span(
        text,
        &span.start_regex,
        &span.end_regex,
        span.occurrence,
        max_span_chars,
    ) {
        Ok(m) => {
            let old_auto_loc = match (span.line_start, span.line_end) {
                (Some(ls), Some(le)) => format!("{}:L{ls}-L{le}", span.target_buffer),
                _ => String::new(),
            };
            span.quote = m.quote;
            span.char_start = Some(m.char_start as i64);
            span.char_end = Some(m.char_end as i64);
            span.byte_start = Some(m.byte_start as i64);
            span.byte_end = Some(m.byte_end as i64);
            span.line_start = Some(m.line_start);
            span.line_end = Some(m.line_end);
            span.buffer_sha256 = m.buffer_sha256;
            span.match_status = String::from("matched");
            span.stale_reason.clear();
            if span.verification_status == "stale" {
                span.verification_status = String::from("unverified");
            }
            if span.location.trim().is_empty() || span.location == old_auto_loc {
                span.location = format!("{}:L{}-L{}", span.target_buffer, m.line_start, m.line_end);
            }
            false
        }
        Err(e) => {
            mark_span_stale(span, &e.message);
            true
        }
    }
}

pub fn mark_span_stale(span: &mut SpanRecord, reason: &str) {
    span.quote.clear();
    span.char_start = None;
    span.char_end = None;
    span.line_start = None;
    span.line_end = None;
    span.match_status = String::from("stale");
    span.verification_status = String::from("stale");
    span.stale_reason = reason.to_string();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_typographic_flex_and_paragraph_expansion() {
        let doc = "Intro paragraph.\n\nWe show that \u{201C}scaling laws\u{201D} improve accuracy by 12\\% on benchmarks.\nMore details here.\n\nConclusion.";
        let res = resolve_attribute_span_anchors(
            doc,
            Some("\"scaling laws\" improve accuracy by 12%"),
            None,
            None,
            None,
            None,
            None,
            true,
            16000,
        )
        .unwrap();
        assert!(res.expanded);
        assert!(res.matched.quote.starts_with("We show that"));
        assert!(res.matched.quote.ends_with("More details here."));
        assert_eq!(res.matched.line_start, 3);
        assert_eq!(res.matched.line_end, 4);
    }
}

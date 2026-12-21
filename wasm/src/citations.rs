#![forbid(unsafe_code)]

//! Pure-Rust automatic citation hyperlink renderer (`l3.frontend.transform_projected_item`).
//!
//! 100% parity with `src/science_workbench_lib/citation_renderer.py`:
//! - Rewrites registered `[src_XX]`, `[src_01, span_02]`, `@src_XX`, bare prose `src_XX`,
//!   and standalone backticked `` `src_01` `` / `` `[src_01]` `` into clickable
//!   `azo://panel/science.sources/...` links on display ONLY.
//! - Preserves fenced code blocks, multi-token inline code, Markdown link/ref definitions,
//!   existing Markdown links, raw URLs (`http://`, `https://`, `azo://`), buffer names
//!   (`ref_src_01_fulltext`, `scispan_span_01`), paths (`/src_01`, `src_01.json`), and
//!   unregistered IDs.

use std::collections::BTreeSet;

use azo_plugin_sdk::{JsonValue, emit_json, json_str};

use crate::state::WorkbenchState;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CitationTarget {
    Docked,
    Catalog,
}

/// Range-fallback citation membership for corpora > 2,000 sources where `WorkbenchState`
/// stores `max_*_num` instead of enumerating every ID string.
#[derive(Copy, Clone, Debug, Default)]
pub struct CitationBounds {
    pub id_lists_complete: bool,
    pub max_source_num: u64,
    pub max_span_num: u64,
    pub max_note_num: u64,
}

impl CitationBounds {
    pub fn from_state(st: &WorkbenchState) -> Self {
        Self {
            id_lists_complete: st.id_lists_complete,
            max_source_num: st.max_source_num,
            max_span_num: st.max_span_num,
            max_note_num: st.max_note_num,
        }
    }

    pub fn exact() -> Self {
        Self {
            id_lists_complete: true,
            max_source_num: 0,
            max_span_num: 0,
            max_note_num: 0,
        }
    }

    fn has_any(&self, source_ids: &BTreeSet<String>, span_ids: &BTreeSet<String>, note_ids: &BTreeSet<String>) -> bool {
        !source_ids.is_empty()
            || !span_ids.is_empty()
            || !note_ids.is_empty()
            || (!self.id_lists_complete
                && (self.max_source_num > 0 || self.max_span_num > 0 || self.max_note_num > 0))
    }

    fn contains_source(&self, token_id: &str, source_ids: &BTreeSet<String>) -> bool {
        if source_ids.contains(token_id) {
            return true;
        }
        if !self.id_lists_complete
            && let Some(rest) = token_id.strip_prefix("src_")
            && let Ok(n) = rest.parse::<u64>()
        {
            return n >= 1 && n <= self.max_source_num;
        }
        false
    }

    fn contains_span(&self, token_id: &str, span_ids: &BTreeSet<String>) -> bool {
        if span_ids.contains(token_id) {
            return true;
        }
        if !self.id_lists_complete
            && let Some(rest) = token_id.strip_prefix("span_")
            && let Ok(n) = rest.parse::<u64>()
        {
            return n >= 1 && n <= self.max_span_num;
        }
        false
    }

    fn contains_note(&self, token_id: &str, note_ids: &BTreeSet<String>) -> bool {
        if note_ids.contains(token_id) {
            return true;
        }
        if !self.id_lists_complete
            && let Some(rest) = token_id.strip_prefix("note_")
            && let Ok(n) = rest.parse::<u64>()
        {
            return n >= 1 && n <= self.max_note_num;
        }
        false
    }
}

pub fn uri_for_id(
    token_id: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
) -> Option<String> {
    uri_for_id_target_bounded(
        token_id,
        source_ids,
        span_ids,
        note_ids,
        CitationBounds::exact(),
        CitationTarget::Docked,
    )
}

pub fn uri_for_id_target(
    token_id: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    target: CitationTarget,
) -> Option<String> {
    uri_for_id_target_bounded(
        token_id,
        source_ids,
        span_ids,
        note_ids,
        CitationBounds::exact(),
        target,
    )
}

fn uri_for_id_target_bounded(
    token_id: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    bounds: CitationBounds,
    target: CitationTarget,
) -> Option<String> {
    if token_id.starts_with("src_") && bounds.contains_source(token_id, source_ids) {
        return Some(match target {
            CitationTarget::Docked => {
                format!("azo://panel/science.sources/tab/sources/item/{token_id}")
            }
            CitationTarget::Catalog => {
                format!("azo://panel/science.catalog/tab/all/item/{token_id}")
            }
        });
    }
    if token_id.starts_with("span_") && bounds.contains_span(token_id, span_ids) {
        return Some(match target {
            CitationTarget::Docked => {
                format!("azo://panel/science.sources/tab/claims/item/{token_id}")
            }
            CitationTarget::Catalog => {
                format!("azo://panel/science.catalog/tab/claims/item/{token_id}")
            }
        });
    }
    if token_id.starts_with("note_") && bounds.contains_note(token_id, note_ids) {
        return Some(match target {
            CitationTarget::Docked => {
                format!("azo://panel/science.sources/tab/notes/item/{token_id}")
            }
            CitationTarget::Catalog => {
                format!("azo://action/science.catalog/open_note?item={token_id}")
            }
        });
    }
    None
}

fn is_single_citation_id(s: &str) -> bool {
    let rest = if let Some(r) = s.strip_prefix("src_") {
        r
    } else if let Some(r) = s.strip_prefix("span_") {
        r
    } else if let Some(r) = s.strip_prefix("note_") {
        r
    } else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn match_citation_id_at(bytes: &[u8], pos: usize) -> Option<usize> {
    let rem = &bytes[pos..];
    let prefix_len = if rem.starts_with(b"src_") {
        4
    } else if rem.starts_with(b"span_") || rem.starts_with(b"note_") {
        5
    } else {
        return None;
    };
    let mut i = pos + prefix_len;
    let start_digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > start_digits { Some(i) } else { None }
}

/// Match a comma/semicolon-separated citation ID list starting at `pos`.
/// Returns `Some(end)` if at least one ID matched and `end` is right after the last ID.
fn match_id_list_at(bytes: &[u8], pos: usize) -> Option<usize> {
    let mut cur = match_citation_id_at(bytes, pos)?;
    loop {
        let mut sep = cur;
        while sep < bytes.len() && matches!(bytes[sep], b' ' | b'\t') {
            sep += 1;
        }
        if sep >= bytes.len() || !matches!(bytes[sep], b',' | b';') {
            break;
        }
        sep += 1;
        while sep < bytes.len() && matches!(bytes[sep], b' ' | b'\t') {
            sep += 1;
        }
        if let Some(next_end) = match_citation_id_at(bytes, sep) {
            cur = next_end;
        } else {
            break;
        }
    }
    Some(cur)
}

fn expand_id_list(
    inner: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    target: CitationTarget,
) -> (String, bool) {
    let bytes = inner.as_bytes();
    let mut out = String::with_capacity(inner.len() * 2);
    let mut i = 0usize;
    let mut any_expanded = false;
    while i < bytes.len() {
        if let Some(end) = match_citation_id_at(bytes, i) {
            let tok = &inner[i..end];
            if let Some(uri) = uri_for_id_target(tok, source_ids, span_ids, note_ids, target) {
                out.push('[');
                out.push_str(tok);
                out.push_str("](");
                out.push_str(&uri);
                out.push(')');
                any_expanded = true;
            } else {
                out.push('[');
                out.push_str(tok);
                out.push(']');
            }
            i = end;
        } else {
            let ch = inner[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    (out, any_expanded)
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn rewrite_prose_segment(
    segment: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    target: CitationTarget,
) -> String {
    if segment.is_empty()
        || (!segment.contains("src_") && !segment.contains("span_") && !segment.contains("note_"))
    {
        return segment.to_string();
    }
    let bytes = segment.as_bytes();
    let mut out = String::with_capacity(segment.len() + 64);
    let mut i = 0usize;

    while i < bytes.len() {
        // 1. Bracketed list: `[src_01]` or `[src_01, span_02]` NOT followed by `(` or `[`.
        if bytes[i] == b'['
            && let Some(list_end) = match_id_list_at(bytes, i + 1)
            && list_end < bytes.len()
            && bytes[list_end] == b']'
        {
            let after = bytes.get(list_end + 1).copied();
            if !matches!(after, Some(b'(') | Some(b'[')) {
                let inner = &segment[i + 1..list_end];
                let (expanded, any) = expand_id_list(inner, source_ids, span_ids, note_ids, target);
                if any {
                    out.push_str(&expanded);
                } else {
                    out.push_str(&segment[i..=list_end]);
                }
                i = list_end + 1;
                continue;
            }
        }

        // 2. `@src_01` handle: not preceded by `[A-Za-z0-9_@]`, word boundary after digits.
        if bytes[i] == b'@' {
            let prev_ok = i == 0 || (!is_word_byte(bytes[i - 1]) && bytes[i - 1] != b'@');
            if prev_ok
                && let Some(id_end) = match_citation_id_at(bytes, i + 1)
                && (id_end == bytes.len() || !is_word_byte(bytes[id_end]))
            {
                let tok = &segment[i + 1..id_end];
                if let Some(uri) = uri_for_id_target(tok, source_ids, span_ids, note_ids, target) {
                    out.push_str("[@");
                    out.push_str(tok);
                    out.push_str("](");
                    out.push_str(&uri);
                    out.push(')');
                } else {
                    out.push_str(&segment[i..id_end]);
                }
                i = id_end;
                continue;
            }
        }

        // 3. Bare prose ID: `(?<![A-Za-z0-9_@/\[.-])(src|span|note)_\d+(?![A-Za-z0-9_\]\(/-]|\.[A-Za-z0-9_])`
        if matches!(bytes[i], b's' | b'n')
            && let Some(id_end) = match_citation_id_at(bytes, i)
        {
            let prev_ok = i == 0
                || !matches!(
                    bytes[i - 1],
                    b'A'..=b'Z'
                        | b'a'..=b'z'
                        | b'0'..=b'9'
                        | b'_'
                        | b'@'
                        | b'/'
                        | b'['
                        | b'.'
                        | b'-'
                );
            let next_ok = if id_end >= bytes.len() {
                true
            } else {
                let nb = bytes[id_end];
                let bad_direct = matches!(
                    nb,
                    b'A'..=b'Z'
                        | b'a'..=b'z'
                        | b'0'..=b'9'
                        | b'_'
                        | b']'
                        | b'('
                        | b'/'
                        | b'-'
                );
                let bad_dot = nb == b'.'
                    && bytes
                        .get(id_end + 1)
                        .is_some_and(|&b2| is_word_byte(b2));
                !bad_direct && !bad_dot
            };
            if prev_ok && next_ok {
                let tok = &segment[i..id_end];
                if let Some(uri) = uri_for_id_target(tok, source_ids, span_ids, note_ids, target) {
                    out.push('[');
                    out.push_str(tok);
                    out.push_str("](");
                    out.push_str(&uri);
                    out.push(')');
                } else {
                    out.push_str(tok);
                }
                i = id_end;
                continue;
            }
        }

        let ch = segment[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn rewrite_inline_code(
    raw: &str,
    tick_len: usize,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    target: CitationTarget,
) -> String {
    let inner = raw[tick_len..raw.len() - tick_len].trim();
    if inner.is_empty()
        || (!inner.contains("src_") && !inner.contains("span_") && !inner.contains("note_"))
    {
        return raw.to_string();
    }
    let bytes = inner.as_bytes();
    // Case A: `[src_01]` or `[src_01, span_02]`
    if bytes.first() == Some(&b'[')
        && bytes.last() == Some(&b']')
        && let Some(end) = match_id_list_at(bytes, 1)
        && end == bytes.len() - 1
    {
        let (expanded, any) = expand_id_list(
            &inner[1..bytes.len() - 1],
            source_ids,
            span_ids,
            note_ids,
            target,
        );
        return if any { expanded } else { raw.to_string() };
    }
    // Case B: `@src_01`
    if let Some(rest) = inner.strip_prefix('@')
        && is_single_citation_id(rest)
    {
        if let Some(uri) = uri_for_id_target(rest, source_ids, span_ids, note_ids, target) {
            return format!("[@{rest}]({uri})");
        }
        return raw.to_string();
    }
    // Case C: `src_01` or `src_01, src_04`
    if let Some(end) = match_id_list_at(bytes, 0)
        && end == bytes.len()
    {
        let (expanded, any) = expand_id_list(inner, source_ids, span_ids, note_ids, target);
        return if any { expanded } else { raw.to_string() };
    }
    raw.to_string()
}

fn at_line_start(bytes: &[u8], pos: usize) -> bool {
    pos == 0 || bytes[pos - 1] == b'\n'
}

fn try_match_fenced_block(bytes: &[u8], pos: usize) -> Option<usize> {
    if !at_line_start(bytes, pos) {
        return None;
    }
    let mut i = pos;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i >= bytes.len() || !matches!(bytes[i], b'`' | b'~') {
        return None;
    }
    let fch = bytes[i];
    let fstart = i;
    while i < bytes.len() && bytes[i] == fch {
        i += 1;
    }
    let flen = i - fstart;
    if flen < 3 {
        return None;
    }
    // Skip info string to end of opening line
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    i += 1; // past '\n'

    // Find closing fence line
    while i < bytes.len() {
        let line_start = i;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let mut run = 0usize;
        while i + run < bytes.len() && bytes[i + run] == fch {
            run += 1;
        }
        if run >= flen {
            let mut after = i + run;
            while after < bytes.len() && matches!(bytes[after], b' ' | b'\t' | b'\r') {
                after += 1;
            }
            if after >= bytes.len() || bytes[after] == b'\n' {
                return Some(after);
            }
        }
        i = line_start;
        while i < bytes.len() && bytes[i] != b'\n' {
            i += 1;
        }
        if i < bytes.len() {
            i += 1;
        }
    }
    // Unclosed fence extends to EOF (protect it)
    Some(bytes.len())
}

fn try_match_inline_code(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    if bytes[pos] != b'`' {
        return None;
    }
    let mut ticks = 0usize;
    while pos + ticks < bytes.len() && bytes[pos + ticks] == b'`' {
        ticks += 1;
    }
    let mut i = pos + ticks;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return None;
        }
        if bytes[i] == b'`' {
            let mut close = 0usize;
            while i + close < bytes.len() && bytes[i + close] == b'`' {
                close += 1;
            }
            if close == ticks && i > pos + ticks {
                return Some((i + close, ticks));
            }
            i += close;
        } else {
            i += 1;
        }
    }
    None
}

fn try_match_md_ref_def(bytes: &[u8], pos: usize) -> Option<usize> {
    if !at_line_start(bytes, pos) {
        return None;
    }
    let mut i = pos;
    let mut spaces = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') && spaces < 3 {
        i += 1;
        spaces += 1;
    }
    if i >= bytes.len() || bytes[i] != b'[' {
        return None;
    }
    i += 1;
    let label_start = i;
    while i < bytes.len() && bytes[i] != b']' && bytes[i] != b'\n' {
        i += 1;
    }
    if i == label_start || i + 1 >= bytes.len() || bytes[i] != b']' || bytes[i + 1] != b':' {
        return None;
    }
    i += 2;
    let ws_start = i;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i == ws_start || i >= bytes.len() || bytes[i] == b'\n' {
        return None;
    }
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    Some(i)
}

fn try_match_md_link_or_ref(bytes: &[u8], pos: usize) -> Option<usize> {
    if bytes[pos] != b'[' {
        return None;
    }
    let mut i = pos + 1;
    while i < bytes.len() && bytes[i] != b']' && bytes[i] != b'\n' {
        i += 1;
    }
    if i == pos + 1 || i + 1 >= bytes.len() || bytes[i] != b']' {
        return None;
    }
    if bytes[i + 1] == b'(' {
        let mut j = i + 2;
        while j < bytes.len() && bytes[j] != b')' && bytes[j] != b'\n' {
            j += 1;
        }
        if j > i + 2 && j < bytes.len() && bytes[j] == b')' {
            return Some(j + 1);
        }
    } else if bytes[i + 1] == b'[' {
        let mut j = i + 2;
        while j < bytes.len() && bytes[j] != b']' && bytes[j] != b'\n' {
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b']' {
            return Some(j + 1);
        }
    }
    None
}

fn try_match_raw_url(bytes: &[u8], pos: usize) -> Option<usize> {
    let rem = &bytes[pos..];
    let prefix = if rem.starts_with(b"https://") {
        8
    } else if rem.starts_with(b"http://") {
        7
    } else if rem.starts_with(b"azo://") {
        6
    } else {
        return None;
    };
    let mut i = pos + prefix;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i > pos + prefix { Some(i) } else { None }
}

/// Expand registered science citation tokens in `text` into clickable `azo://panel/science.sources/...` links.
pub fn expand_science_citations(
    text: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
) -> String {
    expand_science_citations_for_target(
        text,
        source_ids,
        span_ids,
        note_ids,
        CitationTarget::Docked,
    )
}

/// Expand registered science citation tokens for either the docked `science.sources` panel
/// or the fullscreen `science.catalog` overlay (keeping `src_*`/`span_*` navigation in-place).
pub fn expand_science_citations_for_target(
    text: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    target: CitationTarget,
) -> String {
    expand_science_citations_bounded(
        text,
        source_ids,
        span_ids,
        note_ids,
        CitationBounds::exact(),
        target,
    )
}

pub fn expand_science_citations_bounded(
    text: &str,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    bounds: CitationBounds,
    target: CitationTarget,
) -> String {
    if text.is_empty()
        || (!text.contains("src_") && !text.contains("span_") && !text.contains("note_"))
        || !bounds.has_any(source_ids, span_ids, note_ids)
    {
        return text.to_string();
    }

    // When `!bounds.id_lists_complete`, synthesize a minimal per-text ID set of only the
    // valid in-range tokens that actually appear in `text` (O(|text|), zero O(50k) allocations).
    let mut synth_src = BTreeSet::new();
    let mut synth_span = BTreeSet::new();
    let mut synth_note = BTreeSet::new();
    let (eff_src, eff_span, eff_note) = if !bounds.id_lists_complete {
        let (rs, rp, rn) = science_core::normalize::extract_referenced_ids(text);
        for id in rs {
            if bounds.contains_source(&id, source_ids) {
                synth_src.insert(id);
            }
        }
        for id in rp {
            if bounds.contains_span(&id, span_ids) {
                synth_span.insert(id);
            }
        }
        for id in rn {
            if bounds.contains_note(&id, note_ids) {
                synth_note.insert(id);
            }
        }
        if synth_src.is_empty() && synth_span.is_empty() && synth_note.is_empty() {
            return text.to_string();
        }
        (&synth_src, &synth_span, &synth_note)
    } else {
        (source_ids, span_ids, note_ids)
    };
    let source_ids = eff_src;
    let span_ids = eff_span;
    let note_ids = eff_note;

    if !text.contains('`')
        && !text.contains('~')
        && !text.contains("](")
        && !text.contains("][")
        && !text.contains("]:")
        && !text.contains("://")
    {
        return rewrite_prose_segment(text, source_ids, span_ids, note_ids, target);
    }

    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 64);
    let mut prose_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if let Some(end) = try_match_fenced_block(bytes, i) {
            if i > prose_start {
                out.push_str(&rewrite_prose_segment(
                    &text[prose_start..i],
                    source_ids,
                    span_ids,
                    note_ids,
                    target,
                ));
            }
            out.push_str(&text[i..end]);
            i = end;
            prose_start = i;
            continue;
        }
        if let Some(end) = try_match_md_ref_def(bytes, i) {
            if i > prose_start {
                out.push_str(&rewrite_prose_segment(
                    &text[prose_start..i],
                    source_ids,
                    span_ids,
                    note_ids,
                    target,
                ));
            }
            out.push_str(&text[i..end]);
            i = end;
            prose_start = i;
            continue;
        }
        if let Some((end, tick_len)) = try_match_inline_code(bytes, i) {
            if i > prose_start {
                out.push_str(&rewrite_prose_segment(
                    &text[prose_start..i],
                    source_ids,
                    span_ids,
                    note_ids,
                    target,
                ));
            }
            out.push_str(&rewrite_inline_code(
                &text[i..end],
                tick_len,
                source_ids,
                span_ids,
                note_ids,
                target,
            ));
            i = end;
            prose_start = i;
            continue;
        }
        if let Some(end) = try_match_md_link_or_ref(bytes, i) {
            if i > prose_start {
                out.push_str(&rewrite_prose_segment(
                    &text[prose_start..i],
                    source_ids,
                    span_ids,
                    note_ids,
                    target,
                ));
            }
            out.push_str(&text[i..end]);
            i = end;
            prose_start = i;
            continue;
        }
        if let Some(end) = try_match_raw_url(bytes, i) {
            if i > prose_start {
                out.push_str(&rewrite_prose_segment(
                    &text[prose_start..i],
                    source_ids,
                    span_ids,
                    note_ids,
                    target,
                ));
            }
            out.push_str(&text[i..end]);
            i = end;
            prose_start = i;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }

    if prose_start < bytes.len() {
        out.push_str(&rewrite_prose_segment(
            &text[prose_start..],
            source_ids,
            span_ids,
            note_ids,
            target,
        ));
    }

    out
}

/// Fold handler for `l3.frontend.transform_projected_item`.
pub fn transform_projected_item(
    fold_env: &JsonValue,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
) -> JsonValue {
    transform_projected_item_bounded(
        fold_env,
        source_ids,
        span_ids,
        note_ids,
        CitationBounds::exact(),
    )
}

pub fn transform_projected_item_bounded(
    fold_env: &JsonValue,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    bounds: CitationBounds,
) -> JsonValue {
    let acc = fold_env
        .get("acc")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let role = fold_env
        .get("input")
        .and_then(|i| i.get("role"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !matches!(role, "assistant" | "user") {
        return json_str(acc);
    }
    let expanded = expand_science_citations_bounded(
        acc,
        source_ids,
        span_ids,
        note_ids,
        bounds,
        CitationTarget::Docked,
    );
    json_str(expanded)
}

/// Batched fold handler for `l3.frontend.transform_projected_items` (Track A optimization:
/// expands citations across the entire transcript in a single WASM FFI crossing).
pub fn transform_projected_items_batch(
    fold_env: &JsonValue,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
) -> JsonValue {
    transform_projected_items_batch_bounded(
        fold_env,
        source_ids,
        span_ids,
        note_ids,
        CitationBounds::exact(),
    )
}

pub fn transform_projected_items_batch_bounded(
    fold_env: &JsonValue,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    bounds: CitationBounds,
) -> JsonValue {
    let inputs = fold_env
        .get("input")
        .and_then(|i| {
            i.get("items")
                .and_then(JsonValue::as_array)
                .or_else(|| i.as_array())
        })
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let acc_items = fold_env
        .get("acc")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if !bounds.has_any(source_ids, span_ids, note_ids) {
        return JsonValue::Array(acc_items.to_vec());
    }

    let mut out = Vec::with_capacity(acc_items.len());
    for (idx, item) in acc_items.iter().enumerate() {
        let text = item.as_str().unwrap_or("");
        let role = inputs
            .get(idx)
            .and_then(|i| i.get("role"))
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if matches!(role, "assistant" | "user") {
            out.push(json_str(expand_science_citations_bounded(
                text,
                source_ids,
                span_ids,
                note_ids,
                bounds,
                CitationTarget::Docked,
            )));
        } else {
            out.push(json_str(text));
        }
    }
    JsonValue::Array(out)
}

/// Apply a CAS `summary` to durable state and emit `l3.frontend.reproject_transcript`
/// whenever the registered citation ID set changed.
pub fn sync_summary_and_reproject(st: &mut WorkbenchState, summary: &JsonValue) -> bool {
    let changed = st.apply_summary(summary);
    st.save();
    if changed {
        let _ = emit_json("l3.frontend.reproject_transcript", &JsonValue::Null);
    }
    changed
}

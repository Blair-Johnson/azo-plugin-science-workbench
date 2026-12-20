"""Automatic ``USER_RENDER_CHANNEL`` citation hyperlink rendering & dynamic prompt context.

- ``ScienceCitationRenderer`` expands registered ``[src_XX]``, ``[span_XX]``, ``[note_XX]``
  (including comma-separated lists like ``[src_01, src_04]``, ``@src_XX`` handles, bare prose IDs,
  and standalone backticked citation tokens like `` `[src_01]` `` or `` `src_01` ``) into
  clickable ``azo://panel/science.sources/...`` Markdown links on ``USER_RENDER_CHANNEL`` only,
  without ever mutating ``MODEL_RENDER_CHANNEL`` or stored ``state.entries``.
- Fenced code blocks, multi-token inline code expressions, buffer names, raw URLs, and existing
  Markdown links are strictly preserved.
- Unregistered IDs are left untouched as plain text so fabricated IDs never become fake links.
- ``SciencePromptAddendum`` injects static user-configured ``local_tools`` extraction guidance
  and corpus/buffer usage pointers into ``MODEL_RENDER_CHANNEL`` system prompt rendering,
  never mutable per-turn corpus state (which would invalidate LLM prompt caching).
"""

from __future__ import annotations

from collections.abc import Iterable, Set
import re
from typing import Any

try:
    from agent_utils.core.events import Event, RenderRequested
    from agent_utils.core.pipeline import EmitFn
    from agent_utils.core.state import MODEL_RENDER_CHANNEL, State
    from agent_utils.features.core import RenderTransformRegistrar
    from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
except ImportError:  # Standalone IPC driver environment
    Event = Any  # type: ignore[misc,assignment]
    RenderRequested = Any  # type: ignore[misc,assignment]
    EmitFn = Any  # type: ignore[misc,assignment]
    MODEL_RENDER_CHANNEL = "model"
    USER_RENDER_CHANNEL = "user"
    State = Any  # type: ignore[misc,assignment]

    class RenderTransformRegistrar:  # type: ignore[no-redef]
        pass

from science_workbench_lib.config import format_local_tools_guidance
from science_workbench_lib.state import (
    note_uri,
    source_uri,
    span_uri,
    workbench_config,
    workbench_runtime,
    workbench_state,
)

# Match protected regions that must NEVER be rewritten:
# 1. Fenced code blocks (``` or ~~~)
# 2. Inline code spans (matching runs of backticks)
# 3. Existing Markdown links [text](url) or reference links [text][ref]
# 4. Raw URLs (http://, https://, azo://) so @src_01 inside a URL is never touched
_PROTECTED_RE = re.compile(
    r"(?P<fenced>^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]*(?P=fence)[ \t]*$)"
    r"|(?P<inline>(?P<ticks>`+)(?!`)(?:(?!(?P=ticks)).)+?(?P=ticks))"
    r"|(?P<mdrefdef>^[ \t]{0,3}\[[^\]\n]+\]:[ \t]+\S+[^\n]*)"
    r"|(?P<mdlink>\[[^\]\n]+\]\([^\)\n]+\))"
    r"|(?P<mdref>\[[^\]\n]+\]\[[^\]\n]*\])"
    r"|(?P<url>(?:https?|azo)://\S+)",
    re.MULTILINE,
)

# Match bracketed lists ([src_01], [src_01, span_02]), @-handles (@src_01), or standalone bare
# prose IDs (src_01, span_02, note_03) in a single pass so emitted links are never re-matched.
# Avoid matching Markdown links `[src_01](...)`/`[src_01][...]`, buffer names like
# `ref_src_01_fulltext` / `scispan_span_01`, or path segments like `/src_01`.
_PROSE_CITATION_RE = re.compile(
    r"\[(?P<blist>(?:src|span|note)_\d+(?:\s*[,;]\s*(?:src|span|note)_\d+)*)\](?!\(|\[)"
    r"|(?<![A-Za-z0-9_@])@(?P<at>(?:src|span|note)_\d+)\b"
    r"|(?<![A-Za-z0-9_@/\[.-])(?P<bare>(?:src|span|note)_\d+)(?![A-Za-z0-9_\]\(/-]|\.[A-Za-z0-9_])"
)

# Match an inline-code span whose ENTIRE body is purely a citation token or citation list:
# e.g. `[src_01]`, `[src_01, span_02]`, `src_01`, `src_01, src_04`, `@note_01`.
_INLINE_CITE_ONLY_RE = re.compile(
    r"^(?:\[(?P<blist>(?:src|span|note)_\d+(?:\s*[,;]\s*(?:src|span|note)_\d+)*)\]"
    r"|@(?P<at>(?:src|span|note)_\d+)"
    r"|(?P<list>(?:src|span|note)_\d+(?:\s*[,;]\s*(?:src|span|note)_\d+)*))$"
)

_SINGLE_ID_RE = re.compile(r"^(src|span|note)_\d+$")
_ANY_ID_RE = re.compile(r"\b(?:src|span|note)_\d+\b")


def _uri_for_id(
    token_id: str,
    *,
    source_ids: Set[str],
    span_ids: Set[str],
    note_ids: Set[str],
) -> str | None:
    if token_id.startswith("src_") and token_id in source_ids:
        return source_uri(token_id)
    if token_id.startswith("span_") and token_id in span_ids:
        return span_uri(token_id)
    if token_id.startswith("note_") and token_id in note_ids:
        return note_uri(token_id)
    return None


def _expand_id_list(
    inner: str,
    *,
    source_ids: Set[str],
    span_ids: Set[str],
    note_ids: Set[str],
) -> tuple[str, bool]:
    parts = re.split(r"(\s*[,;]\s*)", inner)
    any_expanded = False
    rebuilt: list[str] = []
    for part in parts:
        stripped = part.strip()
        if _SINGLE_ID_RE.match(stripped):
            uri = _uri_for_id(
                stripped,
                source_ids=source_ids,
                span_ids=span_ids,
                note_ids=note_ids,
            )
            if uri is not None:
                rebuilt.append(f"[{stripped}]({uri})")
                any_expanded = True
            else:
                rebuilt.append(f"[{stripped}]")
        else:
            rebuilt.append(part)
    return "".join(rebuilt), any_expanded


def _rewrite_prose_segment(
    segment: str,
    *,
    source_ids: Set[str],
    span_ids: Set[str],
    note_ids: Set[str],
) -> str:
    if not segment or ("src_" not in segment and "span_" not in segment and "note_" not in segment):
        return segment

    def _replace_any(match: re.Match[str]) -> str:
        blist = match.group("blist")
        if blist is not None:
            expanded, any_expanded = _expand_id_list(
                blist,
                source_ids=source_ids,
                span_ids=span_ids,
                note_ids=note_ids,
            )
            return expanded if any_expanded else match.group(0)
        at_id = match.group("at")
        if at_id is not None:
            uri = _uri_for_id(
                at_id,
                source_ids=source_ids,
                span_ids=span_ids,
                note_ids=note_ids,
            )
            return f"[@{at_id}]({uri})" if uri is not None else match.group(0)
        bare_id = match.group("bare")
        if bare_id is not None:
            uri = _uri_for_id(
                bare_id,
                source_ids=source_ids,
                span_ids=span_ids,
                note_ids=note_ids,
            )
            return f"[{bare_id}]({uri})" if uri is not None else match.group(0)
        return match.group(0)

    return _PROSE_CITATION_RE.sub(_replace_any, segment)


def _rewrite_inline_code_citation(
    match: re.Match[str],
    *,
    source_ids: Set[str],
    span_ids: Set[str],
    note_ids: Set[str],
) -> str:
    """Expand standalone backticked citation tokens (e.g. `` `[src_01]` `` or `` `src_01` ``).

    Multi-token code expressions (e.g. `` `get_source("src_01")` ``, `` `ref_src_01_fulltext` ``)
    and unregistered IDs are preserved verbatim as inline code.
    """
    raw = match.group(0)
    ticks = match.group("ticks") or "`"
    inner = raw[len(ticks) : -len(ticks)].strip()
    if not inner or ("src_" not in inner and "span_" not in inner and "note_" not in inner):
        return raw
    m = _INLINE_CITE_ONLY_RE.match(inner)
    if m is None:
        return raw
    blist = m.group("blist") or m.group("list")
    if blist is not None:
        expanded, any_expanded = _expand_id_list(
            blist,
            source_ids=source_ids,
            span_ids=span_ids,
            note_ids=note_ids,
        )
        return expanded if any_expanded else raw
    at_id = m.group("at")
    if at_id is not None:
        uri = _uri_for_id(
            at_id,
            source_ids=source_ids,
            span_ids=span_ids,
            note_ids=note_ids,
        )
        return f"[@{at_id}]({uri})" if uri is not None else raw
    return raw


def expand_science_citations(
    text: str,
    *,
    source_ids: Iterable[str],
    span_ids: Iterable[str],
    note_ids: Iterable[str],
) -> str:
    """Expand registered ``[src_XX]``, ``[span_XX]``, ``[note_XX]``, ``@id``, bare prose IDs, and
    standalone backticked citation tokens into clickable links.

    Preserves fenced code blocks, multi-token inline code, buffer names, existing Markdown links, and raw URLs.
    """
    if not text or not isinstance(text, str):
        return text
    if "src_" not in text and "span_" not in text and "note_" not in text:
        return text
    src_set = source_ids if isinstance(source_ids, Set) else set(source_ids)
    span_set = span_ids if isinstance(span_ids, Set) else set(span_ids)
    note_set = note_ids if isinstance(note_ids, Set) else set(note_ids)
    if not (src_set or span_set or note_set):
        return text

    # Fast path: skip backreference/lookahead _PROTECTED_RE when no protected delimiter exists.
    if (
        "`" not in text
        and "~" not in text
        and "](" not in text
        and "][" not in text
        and "]:" not in text
        and "://" not in text
    ):
        return _rewrite_prose_segment(
            text,
            source_ids=src_set,
            span_ids=span_set,
            note_ids=note_set,
        )

    out: list[str] = []
    cursor = 0
    for match in _PROTECTED_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            out.append(
                _rewrite_prose_segment(
                    text[cursor:start],
                    source_ids=src_set,
                    span_ids=span_set,
                    note_ids=note_set,
                )
            )
        if match.group("inline") is not None:
            out.append(
                _rewrite_inline_code_citation(
                    match,
                    source_ids=src_set,
                    span_ids=span_set,
                    note_ids=note_set,
                )
            )
        else:
            out.append(match.group(0))
        cursor = end
    if cursor < len(text):
        out.append(
            _rewrite_prose_segment(
                text[cursor:],
                source_ids=src_set,
                span_ids=span_set,
                note_ids=note_set,
            )
        )
    return "".join(out)


class ScienceCitationRenderer(RenderTransformRegistrar):
    """Automatically link registered science citations on ``USER_RENDER_CHANNEL``."""

    handles = (RenderRequested,)
    reads = {"entries"}
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        assert isinstance(event, RenderRequested)
        if event.channels is not None and USER_RENDER_CHANNEL not in event.channels:
            return
        if not state.entries:
            return
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        if not (durable.sources or durable.spans or durable.notes):
            rt.citation_cache.clear()
            rt.citation_cache_chars = 0
            rt.citation_cache_sets = None
            return
        id_sets = (
            frozenset(durable.sources.keys()),
            frozenset(durable.spans.keys()),
            frozenset(durable.notes.keys()),
        )
        prev_sets = rt.citation_cache_sets
        if prev_sets != id_sets:
            if prev_sets is None:
                rt.citation_cache.clear()
                rt.citation_cache_chars = 0
            else:
                changed_ids = (
                    (prev_sets[0] ^ id_sets[0])
                    | (prev_sets[1] ^ id_sets[1])
                    | (prev_sets[2] ^ id_sets[2])
                )
                if changed_ids and rt.citation_cache:
                    for key in [
                        k for k, entry in rt.citation_cache.items()
                        if not changed_ids.isdisjoint(entry[1])
                    ]:
                        evicted = rt.citation_cache.pop(key)
                        rt.citation_cache_chars = max(0, rt.citation_cache_chars - len(key) - len(evicted[0]))
            rt.citation_cache_sets = id_sets
        for entry in state.entries:
            if getattr(entry, "forgotten", False):
                continue
            role = str(getattr(entry, "role", "") or "")
            if role not in {"assistant", "user"}:
                continue
            entry.append_render_transform(
                USER_RENDER_CHANNEL,
                self._transform,
                name="science citation links",
            )

    @staticmethod
    def _transform(messages: list[dict[str, Any]], state: State) -> list[dict[str, Any]]:
        if not messages:
            return messages
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        id_sets = rt.citation_cache_sets
        if id_sets is None:
            src_ids: Set[str] = durable.sources.keys()
            span_ids: Set[str] = durable.spans.keys()
            note_ids: Set[str] = durable.notes.keys()
            cache: dict[str, Any] | None = None
        else:
            src_ids, span_ids, note_ids = id_sets
            cache = rt.citation_cache
        if not (src_ids or span_ids or note_ids):
            return messages

        updated: list[dict[str, Any]] = []
        changed = False
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str) and content:
                if "src_" not in content and "span_" not in content and "note_" not in content:
                    updated.append(msg)
                    continue
                if cache is not None and content in cache:
                    expanded = cache[content][0]
                else:
                    expanded = expand_science_citations(
                        content,
                        source_ids=src_ids,
                        span_ids=span_ids,
                        note_ids=note_ids,
                    )
                    if cache is not None:
                        entry_chars = len(content) + len(expanded)
                        if len(cache) >= 512 or rt.citation_cache_chars + entry_chars > 4_000_000:
                            cache.clear()
                            rt.citation_cache_chars = 0
                        if entry_chars <= 4_000_000:
                            cache[content] = (expanded, frozenset(_ANY_ID_RE.findall(content)))
                            rt.citation_cache_chars += entry_chars
                if expanded != content:
                    new_msg = dict(msg)
                    new_msg["content"] = expanded
                    updated.append(new_msg)
                    changed = True
                    continue
            updated.append(msg)
        return updated if changed else messages


class SciencePromptAddendum(RenderTransformRegistrar):
    """Inject static local PDF/OCR tool config and corpus pointers into ``MODEL_RENDER_CHANNEL``.

    Cache-stability invariant: ``state.entries[0]`` is the system prompt prefix for LLM
    prompt caching. Never interpolate mutable session/corpus state (source/span/note counts,
    mutable ``corpus_key``, timestamps, etc.) here — any change invalidates the entire
    downstream conversation cache.
    """

    handles = (RenderRequested,)
    reads = {"entries"}
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        assert isinstance(event, RenderRequested)
        if event.channels is not None and MODEL_RENDER_CHANNEL not in event.channels:
            return
        if not state.entries:
            return
        state.entries[0].append_render_transform(
            MODEL_RENDER_CHANNEL,
            self._transform,
            name="science workbench runtime config",
        )

    @staticmethod
    def _transform(messages: list[dict[str, Any]], state: State) -> list[dict[str, Any]]:
        if not messages:
            return messages
        cfg = workbench_config(state)
        rt = workbench_runtime(state)

        sections: list[str] = [
            "## Science Workbench Environment",
            format_local_tools_guidance(cfg, config_path=rt.config_path),
            (
                "### Corpus Search & Readonly Buffers\n"
                "- **Corpus-wide search:** use `search_corpus(pattern=..., scope='all'|'fulltext'|'abstract'|'metadata'|'spans'|'notes')` "
                "to search across all tracked full texts, abstracts, spans, and notes in-harness — never grep `/tmp` or scratch OCR directories.\n"
                "- **Live readonly index buffers (`view` / `grep`):** "
                "`science_sources` (active corpus key, counts, all sources + buffer IDs), `science_spans` (all claims & verbatim quotes), "
                "`science_notes` (all research notes); per-item buffers: `ref_<src_id>_fulltext`, `ref_<src_id>_abstract`, "
                "`scispan_<span_id>`, `scinote_<note_id>`."
            ),
        ]
        addendum = "\n\n".join(sections)
        first = dict(messages[0])
        first["content"] = f"{first.get('content', '')}\n\n{addendum}"
        return [first, *messages[1:]]

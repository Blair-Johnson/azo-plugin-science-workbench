"""Keyless deterministic scholarly database clients for Science Workbench.

Supports:
- OpenAlex (works search + backward/forward citation snowballing; works keyless for
  casual single-page queries and automatically uses ``OPENALEX_API_KEY`` from the
  process environment if set — keys are never persisted in plugin config).
- arXiv Atom API (completely keyless; full abstracts and direct PDF/HTML URLs).
- Crossref REST API with automatic DataCite fallback for arXiv/Zenodo DOIs
  (completely keyless; optional ``contact_email`` sent in ``User-Agent`` for polite pools).

All HTTP calls accept an injectable ``http_get`` callable so unit tests run 100% offline.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import html
import http.client
import json
import math
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

HttpGetFn = Callable[[str, dict[str, str], float], tuple[int, bytes, dict[str, str]]]

DEFAULT_HTTP_TIMEOUT_S = 20.0
MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap for scholarly API payloads
MAX_QUERIES_PER_SEARCH = 10
MAX_SNOWBALL_SEEDS = 10
MAX_BACKWARD_SNOWBALL_BATCHES = 4
OPENALEX_BASE = "https://api.openalex.org"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
CROSSREF_BASE = "https://api.crossref.org"
DATACITE_BASE = "https://api.datacite.org"

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.|arxiv:)"
    r"([a-z\-]+(?:\.[a-z\-]+)?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_BARE_ARXIV_RE = re.compile(r"^([a-z\-]+(?:\.[a-z\-]+)?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_OPENALEX_WORK_ID_RE = re.compile(r"^W\d+$")
_ROMAN_TOKEN_RE = re.compile(r"^(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv)$")
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_JATS_TAG_RE = re.compile(r"<[^>]+>")
_ARXIV_OPERATOR_RE = re.compile(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all):\S", re.IGNORECASE)
_XML_DANGEROUS_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _origin_key(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, host, port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing http(s) schemes and stripping Authorization cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target_scheme = (urllib.parse.urlsplit(newurl).scheme or "").lower()
        if target_scheme not in {"http", "https"}:
            raise urllib.error.URLError(f"Blocked redirect to unsupported scheme: {target_scheme!r}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if _origin_key(req.full_url) != _origin_key(newurl):
            # Strip Authorization headers across origin/scheme/port changes.
            for key in list(new_req.headers.keys()):
                if key.lower() == "authorization":
                    new_req.headers.pop(key, None)
            for key in list(new_req.unredirected_hdrs.keys()):
                if key.lower() == "authorization":
                    new_req.unredirected_hdrs.pop(key, None)
        return new_req


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _read_bounded(stream: Any, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> bytes:
    data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"HTTP response exceeded {max_bytes:,}-byte safety limit.")
    return data


def default_http_get(
    url: str, headers: dict[str, str], timeout: float = DEFAULT_HTTP_TIMEOUT_S
) -> tuple[int, bytes, dict[str, str]]:
    """Perform a bounded stdlib HTTP GET stripping Authorization on cross-origin redirects."""
    scheme = (urllib.parse.urlsplit(url).scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")
    req = urllib.request.Request(url, headers=headers)
    try:
        with _SAFE_OPENER.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), _read_bounded(resp), hdrs
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        try:
            body = _read_bounded(exc, max_bytes=256 * 1024)
        except Exception:
            body = b""
        return int(exc.code), body, hdrs


def _safe_http_get(
    http_get: HttpGetFn,
    url: str,
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, bytes, dict[str, str], str]:
    """Invoke ``http_get`` catching network/transport exceptions cleanly."""
    try:
        status, body, hdrs = http_get(url, headers, timeout)
        return int(status), body, hdrs, ""
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
        return 0, b"", {}, str(exc)


def _coerce_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        val = raw.strip()
        return [val] if val else []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        return [str(x).strip() for x in raw if str(x or "").strip()]
    return []


def _is_non_str_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _polite_email(contact_email: str = "", *, env_var: str = "") -> str:
    candidates: list[str] = [str(contact_email or "")]
    if env_var:
        candidates.append(str(os.environ.get(env_var) or ""))
    candidates.extend([str(os.environ.get("OPENALEX_EMAIL") or ""), str(os.environ.get("CROSSREF_MAILTO") or "")])
    for raw in candidates:
        clean = raw.replace("\r", "").replace("\n", "").strip()
        if clean:
            return clean
    return ""


def _user_agent(contact_email: str = "", *, env_var: str = "") -> str:
    email = _polite_email(contact_email, env_var=env_var)
    if email:
        return f"azo-science-workbench/0.2 (mailto:{email})"
    return "azo-science-workbench/0.2"


def normalize_doi(raw: str) -> str:
    clean = str(raw or "").strip()
    prefixes = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
    changed = True
    while changed:
        changed = False
        lower = clean.lower()
        for prefix in prefixes:
            if lower.startswith(prefix):
                clean = clean[len(prefix) :].strip()
                changed = True
                break
    return clean.lower()


def extract_arxiv_id(raw: str) -> str:
    """Return canonical version-stripped arXiv ID (lowercase) or ``""``."""
    text = str(raw or "").strip()
    if not text:
        return ""
    m = _ARXIV_ID_RE.search(text)
    if m:
        return m.group(1).lower()
    m2 = _BARE_ARXIV_RE.match(text)
    if m2:
        return m2.group(1).lower()
    return ""


def normalize_title_key(title: str) -> str:
    """Unicode-aware, diacritic-folded, punctuation-stripped lowercase title key."""
    raw = unicodedata.normalize("NFKD", str(title or ""))
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = _DASH_RE.sub(" ", raw)
    # Preserve non-ASCII letters (e.g. Greek α/β/λ/π, CJK, Cyrillic) while stripping punctuation.
    raw = re.sub(r"[^\w\s]", " ", raw.lower()).replace("_", " ")
    return re.sub(r"\s+", " ", raw).strip()


def extract_numeral_signature(title: str) -> tuple[str, ...]:
    """Return sorted Arabic and standalone Roman numeral tokens for conservative dedup veto.

    Prevents false merges across numbered series such as ``Llama 2`` vs. ``Llama 3``
    or ``Part II`` vs. ``Part III``.
    """
    norm = normalize_title_key(title)
    if not norm:
        return ()
    tokens = norm.split()
    nums: list[str] = []
    for tok in tokens:
        if tok.isdigit() or _ROMAN_TOKEN_RE.match(tok):
            nums.append(tok)
    nums.sort()
    return tuple(nums)


def titles_match_conservatively(title_a: str, title_b: str) -> bool:
    """Return True iff normalized titles match and share identical numeral signatures."""
    na = normalize_title_key(title_a)
    nb = normalize_title_key(title_b)
    if not na or not nb or na != nb:
        return False
    return extract_numeral_signature(title_a) == extract_numeral_signature(title_b)


def reconstruct_openalex_abstract(inverted_index: Any) -> str:
    """Reconstruct plain abstract text from OpenAlex's ``abstract_inverted_index``."""
    if not isinstance(inverted_index, Mapping) or not inverted_index:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)):
            continue
        w = str(word)
        for pos in positions:
            try:
                pairs.append((int(pos), w))
            except (TypeError, ValueError):
                continue
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    return re.sub(r"\s+", " ", " ".join(w for _, w in pairs)).strip()


def strip_jats_xml(raw: str) -> str:
    """Strip JATS/HTML markup from Crossref abstracts into clean UTF-8 text."""
    text = str(raw or "").strip()
    if not text:
        return ""
    text = _JATS_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    # Strip common leading "Abstract" heading injected by JATS <jats:title>Abstract</jats:title>
    text = re.sub(r"^Abstract\s*[:.\-]?\s+", "", text, flags=re.IGNORECASE)
    return text.strip()


def _format_authors(names: Sequence[str], *, max_names: int = 25) -> str:
    cleaned = [re.sub(r"\s+", " ", str(n or "")).strip() for n in names if str(n or "").strip()]
    if not cleaned:
        return ""
    if len(cleaned) <= max_names:
        return ", ".join(cleaned)
    return ", ".join(cleaned[:max_names]) + f", et al. ({len(cleaned)} authors)"


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_PROCEEDINGS_STUB_RE = re.compile(
    r"\b(?:proceedings\s+of|annual\s+meeting\s+of|findings\s+of\s+the\s+association|"
    r"transactions\s+of\s+the\s+association|conference\s+on\s+empirical\s+methods|"
    r"volume\s+\d+\s*:|long\s+papers|short\s+papers|pages\s+\d+\s*[-–]\s*\d+)\b",
    re.IGNORECASE,
)
_ABSTRACT_PROSE_CUE_RE = re.compile(
    r"\b(?:we\s+(?:propose|present|introduce|evaluate|show|investigate|demonstrate|study|develop|analyze|design|explore|find|report|examine)|"
    r"this\s+(?:paper|work|study|article|survey)|in\s+this\s+(?:paper|work|study)|our\s+(?:results|experiments|method|approach|framework|benchmark)|"
    r"experiments\s+(?:show|demonstrate|reveal)|results\s+(?:show|demonstrate|indicate))\b",
    re.IGNORECASE,
)


def _is_citation_header_abstract(text: str, *, authors: Sequence[str] = ()) -> bool:
    """Detect bogus bibliographic citation headers returned as OpenAlex abstracts (e.g., ACL Anthology)."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean or len(clean) > 650:
        return False
    if _ABSTRACT_PROSE_CUE_RE.search(clean):
        return False
    if not _PROCEEDINGS_STUB_RE.search(clean):
        return False
    if not re.search(r"\b(?:19|20)\d{2}\b", clean):
        return False
    surnames = [
        tok.lower()
        for a in authors[:10]
        if (tok := re.sub(r"[^A-Za-z]", "", str(a or "").strip().split()[-1] if str(a or "").strip() else ""))
        and len(tok) >= 3
    ]
    if len(surnames) >= 2:
        low = clean.lower()
        matched = sum(1 for sn in surnames if sn in low)
        return matched >= min(2, len(surnames))
    return len(clean) <= 260


def _parse_openalex_work(work: Mapping[str, Any]) -> dict[str, Any] | None:
    title = re.sub(r"\s+", " ", str(work.get("display_name") or work.get("title") or "")).strip()
    if not title:
        return None
    oa_id_raw = str(work.get("id") or "").strip()
    oa_id = oa_id_raw.rsplit("/", 1)[-1] if oa_id_raw else ""
    doi = normalize_doi(str(work.get("doi") or ""))
    ids_map = work.get("ids") if isinstance(work.get("ids"), Mapping) else {}
    if not doi and ids_map.get("doi"):
        doi = normalize_doi(str(ids_map.get("doi") or ""))

    authorships = work.get("authorships") if _is_non_str_sequence(work.get("authorships")) else ()
    author_names: list[str] = []
    for entry in authorships:
        if not isinstance(entry, Mapping):
            continue
        author = entry.get("author") if isinstance(entry.get("author"), Mapping) else {}
        name = str(author.get("display_name") or entry.get("raw_author_name") or "").strip()
        if name:
            author_names.append(name)

    year = _safe_int(work.get("publication_year"))
    citations = _safe_int(work.get("cited_by_count"))
    abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
    stub_stripped = False
    if abstract and _is_citation_header_abstract(abstract, authors=author_names):
        abstract = ""
        stub_stripped = True

    primary_loc = work.get("primary_location") if isinstance(work.get("primary_location"), Mapping) else {}
    primary_source = primary_loc.get("source") if isinstance(primary_loc.get("source"), Mapping) else {}
    venue = str(primary_source.get("display_name") or "").strip()

    oa_info = work.get("open_access") if isinstance(work.get("open_access"), Mapping) else {}
    oa_url = str(oa_info.get("oa_url") or "").strip()
    landing_url = str(primary_loc.get("landing_page_url") or "").strip()
    pdf_url = str(primary_loc.get("pdf_url") or "").strip()

    arxiv_id = extract_arxiv_id(doi) or extract_arxiv_id(landing_url) or extract_arxiv_id(oa_url) or extract_arxiv_id(pdf_url)
    url = landing_url or oa_url or pdf_url or (f"https://doi.org/{doi}" if doi else oa_id_raw)

    refs = work.get("referenced_works") if _is_non_str_sequence(work.get("referenced_works")) else ()
    ref_ids = [
        wid
        for r in refs
        if (wid := str(r or "").rsplit("/", 1)[-1].strip()) and _OPENALEX_WORK_ID_RE.match(wid)
    ]

    note_bits: list[str] = []
    if oa_id:
        note_bits.append(f"OpenAlex: {oa_id}")
    if arxiv_id:
        note_bits.append(f"arXiv: {arxiv_id}")
    if oa_url and oa_url != url:
        note_bits.append(f"OA URL: {oa_url}")
    if pdf_url and pdf_url not in {url, oa_url}:
        note_bits.append(f"PDF URL: {pdf_url}")
    if stub_stripped:
        note_bits.append("OpenAlex abstract omitted (bibliographic citation header only)")

    return {
        "title": title,
        "authors": _format_authors(author_names),
        "year": year,
        "venue": venue,
        "doi": doi,
        "url": url,
        "citations": citations,
        "abstract": abstract,
        "arxiv_id": arxiv_id,
        "openalex_id": oa_id,
        "referenced_works": ref_ids,
        "provider": "openalex",
        "providers": ["openalex"],
        "tags": ["db:openalex"],
        "notes": " | ".join(note_bits),
    }


def search_openalex(
    query: str,
    *,
    max_results: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
    sort: str = "relevance",
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search OpenAlex works. Reads ``OPENALEX_API_KEY`` strictly from environment if set."""
    q = str(query or "").strip()
    if not q:
        return [], {"provider": "openalex", "total_hits": 0, "warnings": ["Empty OpenAlex query."]}

    limit_parsed = _safe_int(max_results)
    limit = max(1, min(200, limit_parsed if limit_parsed is not None else 50))
    yf = _safe_int(year_from)
    yt = _safe_int(year_to)
    api_key = str(os.environ.get("OPENALEX_API_KEY") or "").strip()
    headers = {"User-Agent": _user_agent(contact_email, env_var="OPENALEX_EMAIL")}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    filters: list[str] = []
    if yf is not None:
        filters.append(f"from_publication_date:{yf}-01-01")
    if yt is not None:
        filters.append(f"to_publication_date:{yt}-12-31")

    sort_key = str(sort or "relevance").strip().lower()
    sort_param = ""
    if sort_key == "date":
        sort_param = "publication_date:desc"
    elif sort_key == "citations":
        sort_param = "cited_by_count:desc"

    select_fields = (
        "id,doi,ids,display_name,title,publication_year,cited_by_count,"
        "authorships,primary_location,open_access,abstract_inverted_index,referenced_works"
    )
    warnings: list[str] = []
    records: list[dict[str, Any]] = []
    total_hits = 0

    # OpenAlex official per_page maximum is 100; cursor paging past page 1 requires a free key.
    per_page = min(100, limit)
    cursor: str | None = "*" if (api_key and limit > 100) else None

    pages_fetched = 0
    while len(records) < limit and pages_fetched < 3:
        params: dict[str, str] = {
            "search": q,
            "per-page": str(per_page),
            "select": select_fields,
        }
        if filters:
            params["filter"] = ",".join(filters)
        if sort_param:
            params["sort"] = sort_param
        if cursor is not None:
            params["cursor"] = cursor

        url = f"{OPENALEX_BASE}/works?{urllib.parse.urlencode(params)}"
        status, body, _hdrs, err_msg = _safe_http_get(http_get, url, headers, timeout)
        pages_fetched += 1

        if err_msg:
            warnings.append(f"OpenAlex request error: {err_msg}")
            break
        if status == 429:
            msg = "OpenAlex returned HTTP 429 (rate limit or daily budget exhausted)."
            if not api_key:
                msg += " Set OPENALEX_API_KEY in your environment for a free $1/day personal budget (10x keyless limit)."
            warnings.append(msg)
            break
        if status != 200:
            snippet = body.decode("utf-8", errors="replace")[:200]
            warnings.append(f"OpenAlex returned HTTP {status}: {snippet}")
            break

        try:
            data = json.loads(body.decode("utf-8"))
        except Exception as exc:
            warnings.append(f"OpenAlex JSON parse error: {exc}")
            break
        if not isinstance(data, Mapping):
            warnings.append("OpenAlex returned non-object JSON payload.")
            break

        meta = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
        if pages_fetched == 1:
            total_hits = _safe_int(meta.get("count")) or 0
        results = data.get("results") if _is_non_str_sequence(data.get("results")) else ()
        if not results:
            break
        for raw_work in results:
            if isinstance(raw_work, Mapping):
                parsed = _parse_openalex_work(raw_work)
                if parsed is not None:
                    records.append(parsed)
                    if len(records) >= limit:
                        break
        next_cursor = meta.get("next_cursor")
        if cursor is None or not next_cursor:
            break
        cursor = str(next_cursor)

    if not api_key and limit > 100:
        warnings.append(
            "OpenAlex keyless search is capped at 100 results (page 1); "
            "set OPENALEX_API_KEY in your environment for cursor paging past page 1."
        )

    return records, {
        "provider": "openalex",
        "total_hits": total_hits,
        "returned": len(records),
        "api_key_used": bool(api_key),
        "warnings": warnings,
    }


def _extract_valid_oa_refs(raw_refs: Any) -> list[str]:
    if not _is_non_str_sequence(raw_refs):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for r in raw_refs:
        wid = str(r or "").rsplit("/", 1)[-1].strip()
        if wid and _OPENALEX_WORK_ID_RE.match(wid) and wid not in seen:
            seen.add(wid)
            out.append(wid)
    return out


def _resolve_openalex_seed(
    seed: Mapping[str, Any],
    *,
    headers: dict[str, str],
    http_get: HttpGetFn,
    timeout: float,
    api_key_used: bool = False,
) -> tuple[str, list[str], str | None]:
    """Resolve a corpus source dict into ``(openalex_id, referenced_works, warning)``."""
    select_fields = "id,doi,display_name,title,publication_year,referenced_works"
    seed_label = str(seed.get("id") or seed.get("title") or "")

    def _rate_limit_msg() -> str:
        msg = f"OpenAlex returned HTTP 429 while resolving seed {seed_label!r}."
        if not api_key_used:
            msg += " Set OPENALEX_API_KEY in your environment for a free $1/day personal budget."
        return msg

    # 1. Explicit OpenAlex ID in structured notes metadata (e.g. "OpenAlex: W123456")
    notes = str(seed.get("notes") or "")
    m = re.search(r"(?:^|\|\s*)OpenAlex:\s*(W\d+)\b", notes)
    if m:
        wid = m.group(1)
        url = f"{OPENALEX_BASE}/works/{wid}?select={select_fields}"
        st, body, _, err = _safe_http_get(http_get, url, headers, timeout)
        if st == 429:
            return "", [], _rate_limit_msg()
        if st == 200 and not err:
            try:
                data = json.loads(body.decode("utf-8"))
                if isinstance(data, Mapping):
                    return wid, _extract_valid_oa_refs(data.get("referenced_works")), None
            except Exception as exc:
                return "", [], f"OpenAlex JSON parse error for seed {seed_label!r}: {exc}"

    # 2. DOI lookup
    doi = normalize_doi(str(seed.get("doi") or ""))
    if doi:
        doi_url = urllib.parse.quote(f"https://doi.org/{doi}", safe="")
        url = f"{OPENALEX_BASE}/works/{doi_url}?select={select_fields}"
        st, body, _, err = _safe_http_get(http_get, url, headers, timeout)
        if st == 429:
            return "", [], _rate_limit_msg()
        if st == 200 and not err:
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception as exc:
                return "", [], f"OpenAlex JSON parse error for DOI {doi!r}: {exc}"
            if isinstance(data, Mapping):
                found_title = str(data.get("display_name") or data.get("title") or "")
                seed_title = str(seed.get("title") or "")
                # Guard against OpenAlex mis-mapped arXiv DOIs by checking title consistency when both exist.
                if not seed_title or not found_title or titles_match_conservatively(seed_title, found_title):
                    wid = str(data.get("id") or "").rsplit("/", 1)[-1].strip()
                    if _OPENALEX_WORK_ID_RE.match(wid):
                        return wid, _extract_valid_oa_refs(data.get("referenced_works")), None

    # 3. Title search fallback (verified against title)
    seed_title = str(seed.get("title") or "").strip()
    if seed_title:
        params = urllib.parse.urlencode({"search": seed_title, "per-page": "5", "select": select_fields})
        url = f"{OPENALEX_BASE}/works?{params}"
        st, body, _, err = _safe_http_get(http_get, url, headers, timeout)
        if st == 429:
            return "", [], _rate_limit_msg()
        if err:
            return "", [], f"OpenAlex transport error resolving {seed_label!r}: {err}"
        if st == 200:
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception as exc:
                return "", [], f"OpenAlex JSON parse error searching {seed_label!r}: {exc}"
            results = data.get("results") if isinstance(data, Mapping) and _is_non_str_sequence(data.get("results")) else ()
            for item in results:
                if not isinstance(item, Mapping):
                    continue
                cand_title = str(item.get("display_name") or item.get("title") or "")
                if titles_match_conservatively(seed_title, cand_title):
                    wid = str(item.get("id") or "").rsplit("/", 1)[-1].strip()
                    if _OPENALEX_WORK_ID_RE.match(wid):
                        return wid, _extract_valid_oa_refs(item.get("referenced_works")), None

    return "", [], f"Could not resolve OpenAlex record for {seed_label!r}."


def snowball_openalex(
    seeds: Sequence[Mapping[str, Any]],
    *,
    direction: str = "both",
    max_per_seed: int = 25,
    year_from: int | None = None,
    year_to: int | None = None,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 1-hop backward (references) and/or forward (citing works) snowballing via OpenAlex."""
    clean_dir = str(direction or "both").strip().lower()
    if clean_dir not in {"both", "backward", "forward"}:
        raise ValueError("snowball_direction must be one of 'both', 'backward', or 'forward'.")

    per_seed_parsed = _safe_int(max_per_seed)
    per_seed = max(1, min(100, per_seed_parsed if per_seed_parsed is not None else 25))
    yf = _safe_int(year_from)
    yt = _safe_int(year_to)
    api_key = str(os.environ.get("OPENALEX_API_KEY") or "").strip()
    headers = {"User-Agent": _user_agent(contact_email, env_var="OPENALEX_EMAIL")}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    select_fields = (
        "id,doi,ids,display_name,title,publication_year,cited_by_count,"
        "authorships,primary_location,open_access,abstract_inverted_index,referenced_works"
    )
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    resolved_seeds = 0

    for seed in seeds:
        wid, ref_ids, warn = _resolve_openalex_seed(
            seed,
            headers=headers,
            http_get=http_get,
            timeout=timeout,
            api_key_used=bool(api_key),
        )
        if warn or not wid:
            if warn:
                warnings.append(warn)
            continue
        resolved_seeds += 1
        seed_label = str(seed.get("id") or wid)

        if clean_dir in {"forward", "both"}:
            filters = [f"cites:{wid}"]
            if yf is not None:
                filters.append(f"from_publication_date:{yf}-01-01")
            if yt is not None:
                filters.append(f"to_publication_date:{yt}-12-31")
            params = urllib.parse.urlencode(
                {
                    "filter": ",".join(filters),
                    "per-page": str(per_seed),
                    "sort": "cited_by_count:desc",
                    "select": select_fields,
                }
            )
            st, body, _, err = _safe_http_get(http_get, f"{OPENALEX_BASE}/works?{params}", headers, timeout)
            if err:
                warnings.append(f"OpenAlex forward snowball error for {seed_label}: {err}")
            elif st == 200:
                try:
                    data = json.loads(body.decode("utf-8"))
                except Exception as exc:
                    warnings.append(f"OpenAlex forward snowball JSON error for {seed_label}: {exc}")
                    data = {}
                results = data.get("results") if isinstance(data, Mapping) and _is_non_str_sequence(data.get("results")) else ()
                for raw_work in results:
                    if isinstance(raw_work, Mapping):
                        parsed = _parse_openalex_work(raw_work)
                        if parsed is not None:
                            parsed["tags"] = list(parsed.get("tags") or []) + ["snowball:forward", f"cites:{seed_label}"]
                            parsed["_seed_links"] = [seed_label]
                            records.append(parsed)
            elif st == 429:
                warnings.append(
                    f"OpenAlex forward snowball hit HTTP 429 for {seed_label}. "
                    + ("" if api_key else "Set OPENALEX_API_KEY for a free $1/day personal budget.")
                )
            else:
                warnings.append(f"OpenAlex forward snowball failed for {seed_label} (HTTP {st}).")

        if clean_dir in {"backward", "both"} and ref_ids:
            collected_back = 0
            batches_run = 0
            for offset in range(0, len(ref_ids), 50):
                if collected_back >= per_seed or batches_run >= MAX_BACKWARD_SNOWBALL_BATCHES:
                    break
                batch_ids = [rid for rid in ref_ids[offset : offset + 50] if _OPENALEX_WORK_ID_RE.match(rid)]
                if not batch_ids:
                    continue
                batches_run += 1
                filters = [f"openalex:{'|'.join(batch_ids)}"]
                if yf is not None:
                    filters.append(f"from_publication_date:{yf}-01-01")
                if yt is not None:
                    filters.append(f"to_publication_date:{yt}-12-31")
                params = urllib.parse.urlencode(
                    {
                        "filter": ",".join(filters),
                        "per-page": str(len(batch_ids)),
                        "select": select_fields,
                    }
                )
                st, body, _, err = _safe_http_get(http_get, f"{OPENALEX_BASE}/works?{params}", headers, timeout)
                if err:
                    warnings.append(f"OpenAlex backward snowball error for {seed_label}: {err}")
                    break
                if st == 200:
                    try:
                        data = json.loads(body.decode("utf-8"))
                    except Exception as exc:
                        warnings.append(f"OpenAlex backward snowball JSON error for {seed_label}: {exc}")
                        break
                    results = data.get("results") if isinstance(data, Mapping) and _is_non_str_sequence(data.get("results")) else ()
                    for raw_work in results:
                        if isinstance(raw_work, Mapping):
                            parsed = _parse_openalex_work(raw_work)
                            if parsed is not None:
                                parsed["tags"] = list(parsed.get("tags") or []) + ["snowball:backward", f"cited_by:{seed_label}"]
                                parsed["_seed_links"] = [seed_label]
                                records.append(parsed)
                                collected_back += 1
                                if collected_back >= per_seed:
                                    break
                elif st == 429:
                    warnings.append(
                        f"OpenAlex backward snowball hit HTTP 429 for {seed_label}. "
                        + ("" if api_key else "Set OPENALEX_API_KEY for a free $1/day personal budget.")
                    )
                    break
                else:
                    warnings.append(f"OpenAlex backward snowball failed for {seed_label} (HTTP {st}).")
                    break

    return records, {
        "provider": "openalex_snowball",
        "seeds_requested": len(seeds),
        "seeds_resolved": resolved_seeds,
        "returned": len(records),
        "api_key_used": bool(api_key),
        "warnings": warnings,
    }
def _build_arxiv_search_query(query: str) -> str:
    raw = str(query or "").strip()
    if not raw:
        return ""
    if _ARXIV_OPERATOR_RE.search(raw):
        return raw
    # Tokenize quoted phrases, balanced parentheses, and words while mapping NOT -> ANDNOT.
    parts: list[str] = []
    for m in re.finditer(r'"([^"]+)"|([()])|([^\s()]+)', raw):
        phrase, paren, word = m.group(1), m.group(2), m.group(3)
        if phrase:
            clean = re.sub(r"\s+", " ", phrase).strip()
            if clean:
                parts.append(f'all:"{clean}"')
        elif paren:
            parts.append(paren)
        elif word:
            upper = word.upper()
            if upper in {"AND", "OR", "ANDNOT"}:
                parts.append(upper)
            elif upper == "NOT":
                parts.append("ANDNOT")
            else:
                clean = word.strip(",;:")
                if clean:
                    parts.append(f"all:{clean}")
    if not parts:
        return f"all:{raw}"
    # Drop unmatched parentheses if unbalanced.
    depth = 0
    balanced = True
    for p in parts:
        if p == "(":
            depth += 1
        elif p == ")":
            depth -= 1
            if depth < 0:
                balanced = False
                break
    if not balanced or depth != 0:
        parts = [p for p in parts if p not in {"(", ")"}]
    if not parts:
        return f"all:{raw}"
    # Insert implicit AND between adjacent term/group clauses.
    ops = {"AND", "OR", "ANDNOT"}
    out: list[str] = []
    for part in parts:
        if (
            out
            and part not in ops
            and part != ")"
            and out[-1] not in ops
            and out[-1] != "("
        ):
            out.append("AND")
        out.append(part)
    return " ".join(out)


def search_arxiv(
    query: str,
    *,
    max_results: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
    sort: str = "relevance",
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search arXiv via its keyless Atom API."""
    q = _build_arxiv_search_query(query)
    if not q:
        return [], {"provider": "arxiv", "total_hits": 0, "warnings": ["Empty arXiv query."]}

    limit_parsed = _safe_int(max_results)
    limit = max(1, min(100, limit_parsed if limit_parsed is not None else 50))
    yf = _safe_int(year_from)
    yt = _safe_int(year_to)
    fetch_limit = min(150, limit * 2) if (yf is not None or yt is not None) else limit
    sort_key = str(sort or "relevance").strip().lower()
    warnings: list[str] = []
    if sort_key == "citations":
        warnings.append("arXiv does not support sorting by citations; falling back to relevance order.")
    sort_by = "submittedDate" if sort_key == "date" else "relevance"

    params = urllib.parse.urlencode(
        {
            "search_query": q,
            "start": "0",
            "max_results": str(fetch_limit),
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
    )
    headers = {"User-Agent": _user_agent(contact_email)}
    status, body, _hdrs, err_msg = _safe_http_get(http_get, f"{ARXIV_API_URL}?{params}", headers, timeout)
    if err_msg:
        warnings.append(f"arXiv request error: {err_msg}")
        return [], {"provider": "arxiv", "total_hits": 0, "returned": 0, "warnings": warnings}
    if status != 200:
        snippet = body.decode("utf-8", errors="replace")[:200]
        warnings.append(f"arXiv returned HTTP {status}: {snippet}")
        return [], {"provider": "arxiv", "total_hits": 0, "returned": 0, "warnings": warnings}
    if _XML_DANGEROUS_DECL_RE.search(body[:4096]):
        warnings.append("arXiv returned XML containing disallowed DOCTYPE/ENTITY declaration; ignored.")
        return [], {"provider": "arxiv", "total_hits": 0, "returned": 0, "warnings": warnings}

    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        warnings.append(f"arXiv Atom XML parse error: {exc}")
        return [], {"provider": "arxiv", "total_hits": 0, "returned": 0, "warnings": warnings}

    ns = {
        "a": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
        "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
    }
    total_hits = _safe_int(root.findtext("opensearch:totalResults", "", ns)) or 0
    records: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ns):
        raw_title = re.sub(r"\s+", " ", entry.findtext("a:title", "", ns) or "").strip()
        if not raw_title:
            continue
        if raw_title.lower() == "error":
            err_detail = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns) or "").strip()
            warnings.append(f"arXiv API error entry: {err_detail or 'unspecified query error'}")
            continue
        raw_id = (entry.findtext("a:id", "", ns) or "").strip()
        arxiv_id = extract_arxiv_id(raw_id)
        published = (entry.findtext("a:published", "", ns) or "").strip()
        year = _safe_int(published[:4]) if len(published) >= 4 else None
        if yf is not None and (year is None or year < yf):
            continue
        if yt is not None and (year is None or year > yt):
            continue

        authors = [
            re.sub(r"\s+", " ", (a.findtext("a:name", "", ns) or "")).strip()
            for a in entry.findall("a:author", ns)
        ]
        abstract = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns) or "").strip()
        explicit_doi = normalize_doi(entry.findtext("arxiv:doi", "", ns) or "")
        doi = explicit_doi or (f"10.48550/arxiv.{arxiv_id}" if arxiv_id else "")

        primary_cat_el = entry.find("arxiv:primary_category", ns)
        primary_cat = primary_cat_el.attrib.get("term", "").strip() if primary_cat_el is not None else ""
        journal_ref = re.sub(r"\s+", " ", entry.findtext("arxiv:journal_ref", "", ns) or "").strip()
        if journal_ref:
            venue = journal_ref
        elif arxiv_id and primary_cat:
            venue = f"arXiv:{arxiv_id} [{primary_cat}]"
        elif arxiv_id:
            venue = f"arXiv:{arxiv_id}"
        else:
            venue = "arXiv"

        abs_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id
        html_url = f"https://arxiv.org/html/{arxiv_id}" if arxiv_id else ""
        note_bits: list[str] = []
        if arxiv_id:
            note_bits.append(f"arXiv: {arxiv_id}")
        if published:
            note_bits.append(f"Published: {published[:10]}")
        if html_url:
            note_bits.append(f"arXiv HTML: {html_url}")

        records.append(
            {
                "title": raw_title,
                "authors": _format_authors(authors),
                "year": year,
                "venue": venue,
                "doi": doi,
                "url": abs_url,
                "citations": None,
                "abstract": abstract,
                "arxiv_id": arxiv_id,
                "openalex_id": "",
                "referenced_works": [],
                "provider": "arxiv",
                "providers": ["arxiv"],
                "tags": ["db:arxiv"],
                "notes": " | ".join(note_bits),
            }
        )
        if len(records) >= limit:
            break

    if total_hits == 0 and not records:
        clean_query = str(query or "").strip()
        q_tokens = clean_query.split()
        if len(q_tokens) >= 4 and ":" not in clean_query and " OR " not in clean_query:
            warnings.append(
                f"arXiv returned 0 hits for {len(q_tokens)}-word query {clean_query!r} "
                "(arXiv joins all words with strict AND — retry arXiv with 2-3 core keywords)."
            )

    return records, {
        "provider": "arxiv",
        "total_hits": total_hits,
        "returned": len(records),
        "warnings": warnings,
    }


def _parse_crossref_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    raw_titles = item.get("title")
    if isinstance(raw_titles, str):
        title = re.sub(r"\s+", " ", raw_titles).strip()
    elif _is_non_str_sequence(raw_titles) and raw_titles:
        title = re.sub(r"\s+", " ", str(raw_titles[0] or "")).strip()
    else:
        title = ""
    if not title:
        return None
    doi = normalize_doi(str(item.get("DOI") or ""))

    raw_authors = item.get("author") if _is_non_str_sequence(item.get("author")) else ()
    author_names: list[str] = []
    for a in raw_authors:
        if not isinstance(a, Mapping):
            continue
        given = str(a.get("given") or "").strip()
        family = str(a.get("family") or "").strip()
        literal = str(a.get("name") or a.get("literal") or "").strip()
        full = f"{given} {family}".strip() if (given or family) else literal
        if full:
            author_names.append(full)

    year: int | None = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        dp = (item.get(date_key) or {}).get("date-parts") if isinstance(item.get(date_key), Mapping) else None
        if _is_non_str_sequence(dp) and dp and _is_non_str_sequence(dp[0]) and dp[0]:
            year = _safe_int(dp[0][0])
            if year is not None:
                break

    raw_containers = item.get("container-title")
    if isinstance(raw_containers, str):
        venue = re.sub(r"\s+", " ", raw_containers).strip()
    elif _is_non_str_sequence(raw_containers) and raw_containers:
        venue = re.sub(r"\s+", " ", str(raw_containers[0] or "")).strip()
    else:
        venue = re.sub(r"\s+", " ", str(item.get("publisher") or "")).strip()
    url = str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
    citations = _safe_int(item.get("is-referenced-by-count"))
    abstract = strip_jats_xml(str(item.get("abstract") or ""))

    refs = item.get("reference") if _is_non_str_sequence(item.get("reference")) else ()
    ref_dois = [
        normalize_doi(str(r.get("DOI") or ""))
        for r in refs
        if isinstance(r, Mapping) and str(r.get("DOI") or "").strip()
    ]
    ref_count = _safe_int(item.get("reference-count")) or len(refs)

    arxiv_id = extract_arxiv_id(doi) or extract_arxiv_id(url)
    note_bits = [f"Crossref DOI: {doi}"] if doi else []
    if ref_count:
        note_bits.append(f"References: {ref_count}")

    return {
        "title": title,
        "authors": _format_authors(author_names),
        "year": year,
        "venue": venue,
        "doi": doi,
        "url": url,
        "citations": citations,
        "abstract": abstract,
        "arxiv_id": arxiv_id,
        "openalex_id": "",
        "reference_count": ref_count,
        "reference_dois": ref_dois[:50],
        "referenced_works": [],
        "provider": "crossref",
        "providers": ["crossref"],
        "tags": ["db:crossref"],
        "notes": " | ".join(note_bits),
    }


def _parse_datacite_payload(data: Mapping[str, Any]) -> dict[str, Any] | None:
    attrs = data.get("attributes") if isinstance(data.get("attributes"), Mapping) else {}
    titles = attrs.get("titles") if _is_non_str_sequence(attrs.get("titles")) else ()
    title = ""
    for t in titles:
        if isinstance(t, Mapping) and str(t.get("title") or "").strip():
            title = re.sub(r"\s+", " ", str(t["title"])).strip()
            break
    if not title:
        return None

    doi = normalize_doi(str(attrs.get("doi") or data.get("id") or ""))
    authors: list[str] = []
    for creator in attrs.get("creators") or ():
        if not isinstance(creator, Mapping):
            continue
        given = str(creator.get("givenName") or "").strip()
        family = str(creator.get("familyName") or "").strip()
        name = f"{given} {family}".strip() if (given or family) else str(creator.get("name") or "").strip()
        if name:
            authors.append(name)

    year = _safe_int(attrs.get("publicationYear"))
    publisher = str(attrs.get("publisher") or "").strip()
    url = str(attrs.get("url") or (f"https://doi.org/{doi}" if doi else "")).strip()
    citations = _safe_int(attrs.get("citationCount"))
    abstract = ""
    for desc in attrs.get("descriptions") or ():
        if isinstance(desc, Mapping) and str(desc.get("description") or "").strip():
            dtype = str(desc.get("descriptionType") or "").lower()
            if dtype == "abstract" or not abstract:
                abstract = strip_jats_xml(str(desc["description"]))
                if dtype == "abstract":
                    break

    arxiv_id = extract_arxiv_id(doi) or extract_arxiv_id(url)
    venue = f"arXiv:{arxiv_id}" if (arxiv_id and publisher.lower() == "arxiv") else publisher
    note_bits = [f"DataCite DOI: {doi}"] if doi else []
    if arxiv_id:
        note_bits.append(f"arXiv: {arxiv_id}")

    return {
        "title": title,
        "authors": _format_authors(authors),
        "year": year,
        "venue": venue,
        "doi": doi,
        "url": url,
        "citations": citations,
        "abstract": abstract,
        "arxiv_id": arxiv_id,
        "openalex_id": "",
        "reference_count": _safe_int(attrs.get("referenceCount")) or 0,
        "reference_dois": [],
        "referenced_works": [],
        "provider": "datacite",
        "providers": ["datacite"],
        "tags": ["db:datacite"],
        "notes": " | ".join(note_bits),
    }


def lookup_doi(
    doi: str,
    *,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Resolve an exact DOI via Crossref (keyless polite pool), falling back to DataCite on 404."""
    clean = normalize_doi(doi)
    if not clean:
        return None, {"provider": "crossref", "warnings": ["Empty DOI."]}

    headers = {"User-Agent": _user_agent(contact_email, env_var="CROSSREF_MAILTO")}
    encoded = urllib.parse.quote(clean, safe="")
    warnings: list[str] = []

    st, body, _, cr_err = _safe_http_get(http_get, f"{CROSSREF_BASE}/works/{encoded}", headers, timeout)
    if cr_err:
        warnings.append(f"Crossref transport error for {clean}: {cr_err}; trying DataCite fallback.")
    elif st == 200:
        try:
            raw_json = json.loads(body.decode("utf-8"))
            msg = raw_json.get("message") if isinstance(raw_json, Mapping) else None
            rec = _parse_crossref_item(msg) if isinstance(msg, Mapping) else None
            if rec is not None:
                return rec, {"provider": "crossref", "resolved": True, "warnings": warnings}
        except Exception as exc:
            warnings.append(f"Crossref JSON parse error: {exc}; trying DataCite fallback.")
    elif st != 404:
        warnings.append(f"Crossref returned HTTP {st} for {clean}; trying DataCite fallback.")

    # Fallback to DataCite (covers arXiv 10.48550/arXiv.*, Zenodo, OSF, datasets, or Crossref outages).
    dc_st, dc_body, _, dc_err = _safe_http_get(http_get, f"{DATACITE_BASE}/dois/{encoded}", headers, timeout)
    if dc_err:
        warnings.append(f"DataCite transport error for {clean}: {dc_err}")
    elif dc_st == 200:
        try:
            raw_dc = json.loads(dc_body.decode("utf-8"))
            payload = raw_dc.get("data") if isinstance(raw_dc, Mapping) else None
            rec = _parse_datacite_payload(payload) if isinstance(payload, Mapping) else None
            if rec is not None:
                return rec, {"provider": "datacite", "resolved": True, "warnings": warnings}
        except Exception as exc:
            warnings.append(f"DataCite JSON parse error: {exc}")
    else:
        warnings.append(f"DOI {clean!r} not found in Crossref (HTTP {st}) or DataCite (HTTP {dc_st}).")

    return None, {"provider": "crossref", "resolved": False, "warnings": warnings}


def search_crossref(
    query: str,
    *,
    max_results: int = 10,
    year_from: int | None = None,
    year_to: int | None = None,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search Crossref works by bibliographic query (keyless polite pool)."""
    q = str(query or "").strip()
    if not q:
        return [], {"provider": "crossref", "total_hits": 0, "warnings": ["Empty Crossref query."]}

    rows_parsed = _safe_int(max_results)
    rows = max(1, min(100, rows_parsed if rows_parsed is not None else 10))
    yf = _safe_int(year_from)
    yt = _safe_int(year_to)
    params: dict[str, str] = {"query": q, "rows": str(rows)}
    filters: list[str] = []
    if yf is not None:
        filters.append(f"from-pub-date:{yf}-01-01")
    if yt is not None:
        filters.append(f"until-pub-date:{yt}-12-31")
    if filters:
        params["filter"] = ",".join(filters)

    headers = {"User-Agent": _user_agent(contact_email, env_var="CROSSREF_MAILTO")}
    st, body, _, err = _safe_http_get(http_get, f"{CROSSREF_BASE}/works?{urllib.parse.urlencode(params)}", headers, timeout)
    warnings: list[str] = []
    if err:
        warnings.append(f"Crossref request error: {err}")
        return [], {"provider": "crossref", "total_hits": 0, "returned": 0, "warnings": warnings}
    if st != 200:
        snippet = body.decode("utf-8", errors="replace")[:200]
        warnings.append(f"Crossref returned HTTP {st}: {snippet}")
        return [], {"provider": "crossref", "total_hits": 0, "returned": 0, "warnings": warnings}

    try:
        raw_json = json.loads(body.decode("utf-8"))
        msg = raw_json.get("message") if isinstance(raw_json, Mapping) and isinstance(raw_json.get("message"), Mapping) else {}
    except Exception as exc:
        warnings.append(f"Crossref JSON parse error: {exc}")
        return [], {"provider": "crossref", "total_hits": 0, "returned": 0, "warnings": warnings}

    total_hits = _safe_int(msg.get("total-results")) or 0
    records: list[dict[str, Any]] = []
    for raw_item in msg.get("items") or ():
        if isinstance(raw_item, Mapping):
            parsed = _parse_crossref_item(raw_item)
            if parsed is not None:
                records.append(parsed)
    return records, {
        "provider": "crossref",
        "total_hits": total_hits,
        "returned": len(records),
        "warnings": warnings,
    }


def _merge_candidate(base: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    """Merge complementary metadata from a duplicate hit into ``base`` in place."""
    if len(str(incoming.get("abstract") or "")) > len(str(base.get("abstract") or "")):
        base["abstract"] = str(incoming["abstract"])
    if not base.get("authors") and incoming.get("authors"):
        base["authors"] = str(incoming["authors"])
    if base.get("year") is None and incoming.get("year") is not None:
        base["year"] = incoming["year"]
    if not base.get("doi") and incoming.get("doi"):
        base["doi"] = str(incoming["doi"])
    elif (
        str(base.get("doi") or "").startswith("10.48550/arxiv.")
        and incoming.get("doi")
        and not str(incoming.get("doi") or "").startswith("10.48550/arxiv.")
    ):
        # Prefer published DOI over arXiv preprint DOI when merging duplicates.
        base["doi"] = str(incoming["doi"])
    if (
        not base.get("venue")
        or str(base.get("venue") or "").lower().startswith("arxiv")
    ) and incoming.get("venue") and not str(incoming.get("venue") or "").lower().startswith("arxiv"):
        base["venue"] = str(incoming["venue"])
    if base.get("citations") is None and incoming.get("citations") is not None:
        base["citations"] = incoming["citations"]
    elif base.get("citations") is not None and incoming.get("citations") is not None:
        base["citations"] = max(int(base["citations"]), int(incoming["citations"]))
    if not base.get("url") and incoming.get("url"):
        base["url"] = str(incoming["url"])
    if not base.get("arxiv_id") and incoming.get("arxiv_id"):
        base["arxiv_id"] = str(incoming["arxiv_id"])
    if not base.get("openalex_id") and incoming.get("openalex_id"):
        base["openalex_id"] = str(incoming["openalex_id"])

    existing_providers = list(base.get("providers") or [])
    for p in incoming.get("providers") or ([incoming.get("provider")] if incoming.get("provider") else []):
        if p and p not in existing_providers:
            existing_providers.append(str(p))
    base["providers"] = existing_providers

    existing_tags = list(base.get("tags") or [])
    for t in incoming.get("tags") or ():
        if t and t not in existing_tags:
            existing_tags.append(str(t))
    base["tags"] = existing_tags

    inc_notes = str(incoming.get("notes") or "").strip()
    base_notes = str(base.get("notes") or "").strip()
    if inc_notes and inc_notes not in base_notes:
        base["notes"] = f"{base_notes} | {inc_notes}" if base_notes else inc_notes

    existing_seeds = list(base.get("_seed_links") or [])
    for sl in incoming.get("_seed_links") or ():
        if sl and sl not in existing_seeds:
            existing_seeds.append(str(sl))
    if existing_seeds:
        base["_seed_links"] = existing_seeds

    existing_refs = list(base.get("referenced_works") or [])
    if incoming.get("referenced_works"):
        seen_refs = set(existing_refs)
        for rw in incoming.get("referenced_works") or ():
            if rw and rw not in seen_refs:
                existing_refs.append(str(rw))
                seen_refs.add(str(rw))
        base["referenced_works"] = existing_refs

    inc_pr = incoming.get("_provider_rank")
    base_pr = base.get("_provider_rank")
    if isinstance(inc_pr, int) and not isinstance(inc_pr, bool) and inc_pr > 0:
        if not isinstance(base_pr, int) or isinstance(base_pr, bool) or base_pr <= 0 or inc_pr < base_pr:
            base["_provider_rank"] = inc_pr


def dedupe_and_merge_candidates(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Conservatively deduplicate candidate records across providers.

    Priority: normalized DOI -> version-stripped arXiv ID -> exact normalized title
    with Arabic/Roman numeral veto.
    """
    merged: list[dict[str, Any]] = []
    by_doi: dict[str, int] = {}
    by_arxiv: dict[str, int] = {}
    by_title_sig: dict[tuple[str, tuple[str, ...]], int] = {}

    for raw in candidates:
        rec = dict(raw)
        doi = normalize_doi(str(rec.get("doi") or ""))
        arxiv_id = extract_arxiv_id(str(rec.get("arxiv_id") or "")) or extract_arxiv_id(doi) or extract_arxiv_id(str(rec.get("url") or ""))
        rec["doi"] = doi
        rec["arxiv_id"] = arxiv_id
        tkey = normalize_title_key(str(rec.get("title") or ""))
        tsig = extract_numeral_signature(str(rec.get("title") or ""))

        match_idx: int | None = None
        if doi and doi in by_doi:
            match_idx = by_doi[doi]
        elif arxiv_id and arxiv_id in by_arxiv:
            match_idx = by_arxiv[arxiv_id]
        elif tkey and (tkey, tsig) in by_title_sig:
            match_idx = by_title_sig[(tkey, tsig)]

        if match_idx is not None:
            _merge_candidate(merged[match_idx], rec)
            target = merged[match_idx]
            if target.get("doi"):
                by_doi[str(target["doi"])] = match_idx
            if target.get("arxiv_id"):
                by_arxiv[str(target["arxiv_id"])] = match_idx
            if tkey:
                by_title_sig[(tkey, tsig)] = match_idx
        else:
            idx = len(merged)
            merged.append(rec)
            if doi:
                by_doi[doi] = idx
            if arxiv_id:
                by_arxiv[arxiv_id] = idx
            if tkey:
                by_title_sig[(tkey, tsig)] = idx

    return merged


# ---------------------------------------------------------------------------
# Automatic Corpus-Guided Scoring & Reranking (Citation Graph + Abstract Lexical)
# ---------------------------------------------------------------------------

_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "across", "after", "against", "all", "also", "although", "among",
        "and", "any", "are", "around", "because", "been", "before", "being", "between", "both",
        "but", "can", "could", "data", "demonstrate", "demonstrates", "different", "does",
        "during", "each", "either", "even", "existing", "experiment", "experiments", "find",
        "findings", "first", "for", "from", "further", "given", "has", "have", "having", "here",
        "high", "however", "how", "improve", "improved", "improves", "including", "into",
        "introduce", "introduced", "introduces", "its", "large", "less", "many", "may", "method",
        "methods", "model", "models", "more", "most", "much", "multiple", "need", "new", "not",
        "novel", "often", "one", "only", "other", "our", "out", "over", "paper", "performance",
        "present", "presents", "prior", "problem", "propose", "proposed", "proposes", "provide",
        "provides", "recent", "related", "remain", "remains", "report", "result", "results",
        "same", "second", "several", "show", "shown", "shows", "significant", "similar", "since",
        "some", "state", "study", "such", "system", "systems", "task", "tasks", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "those", "three",
        "through", "thus", "time", "two", "under", "use", "used", "using", "various", "very",
        "via", "was", "well", "were", "what", "when", "where", "whether", "which", "while",
        "who", "why", "wide", "with", "within", "without", "work", "works", "would", "yet",
    }
)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
_OA_NOTE_ID_RE = re.compile(r"(?:^|\|\s*)OpenAlex:\s*(W\d+)\b", re.IGNORECASE)
_NEGATIVE_CORPUS_TAGS: frozenset[str] = frozenset({"excluded", "screened_out", "irrelevant", "rejected"})
_NEGATIVE_FIELD_KEYS: tuple[str, ...] = ("focus_area", "priority_tier", "idea_category", "category")
_NEGATIVE_FIELD_VALUES: frozenset[str] = frozenset({"exclude", "drop"})


def classify_corpus_polarity(src: Mapping[str, Any]) -> str:
    """Classify a corpus source record as ``'positive'``, ``'negative'``, or ``'neutral'``."""
    vstat = str(src.get("verification_status") or "unverified")
    is_pinned = bool(src.get("pinned"))
    src_tags = {str(t).lower() for t in (src.get("tags") or ())}
    fmap = src.get("fields") if isinstance(src.get("fields"), Mapping) else {}
    is_neg = bool(src_tags & _NEGATIVE_CORPUS_TAGS) or any(
        str(fmap.get(k) or "").lower() in _NEGATIVE_FIELD_VALUES for k in _NEGATIVE_FIELD_KEYS
    )
    if is_neg:
        return "negative"
    if is_pinned or vstat == "verified":
        return "positive"
    return "neutral"


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 6 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 5 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _tokenize_field_text(text: str) -> list[str]:
    out: list[str] = []
    for raw in _WORD_RE.findall(str(text or "").lower()):
        tok = raw.strip("_-")
        if len(tok) < 3 or tok.isdigit():
            continue
        if tok in _LEXICAL_STOPWORDS:
            continue
        stemmed = _stem_token(tok)
        if len(stemmed) < 3 or stemmed in _LEXICAL_STOPWORDS:
            continue
        out.append(stemmed)
    return out


def _extract_weighted_doc_features(
    *,
    title: str = "",
    abstract: str = "",
    findings: str = "",
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Extract separate unigram and bigram term weights emphasizing abstracts (not title-only).

    Separating unigrams and bigrams prevents sparse bigrams from compressing unigram cosine similarity.
    Returns ``(unigram_tf, bigram_tf, has_abstract_text)``.
    """
    title_toks = _tokenize_field_text(title)
    abs_toks = _tokenize_field_text(abstract)
    find_toks = _tokenize_field_text(findings)
    has_abs = bool(abs_toks or find_toks)

    uni: dict[str, float] = {}
    bi: dict[str, float] = {}
    for toks, base_w in ((abs_toks, 1.0), (find_toks, 1.0), (title_toks, 1.2)):
        for t in toks:
            uni[t] = uni.get(t, 0.0) + base_w
        for a, b in zip(toks, toks[1:]):
            if a != b:
                bg = f"{a}__{b}"
                bi[bg] = bi.get(bg, 0.0) + base_w

    return uni, bi, has_abs


def _fetch_corpus_citation_graph(
    corpus_positives: Sequence[Mapping[str, Any]],
    *,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[set[str], Counter[str], dict[str, set[str]], list[str]]:
    """Fetch OpenAlex work IDs and outgoing reference sets for verified/pinned corpus positives in <=2 batched calls."""
    pos_wids: set[str] = set()
    dois_to_lookup: list[str] = []
    wids_to_fetch: list[str] = []
    seen_dois: set[str] = set()
    seen_wids: set[str] = set()
    warnings: list[str] = []

    for src in list(corpus_positives)[:50]:
        if not isinstance(src, Mapping):
            continue
        notes = str(src.get("notes") or "")
        m_oa = _OA_NOTE_ID_RE.search(notes)
        wid = str(src.get("openalex_id") or (m_oa.group(1) if m_oa else "")).strip().upper()
        if wid and _OPENALEX_WORK_ID_RE.match(wid):
            pos_wids.add(wid)
            if wid not in seen_wids:
                seen_wids.add(wid)
                wids_to_fetch.append(wid)
            continue
        doi = normalize_doi(str(src.get("doi") or ""))
        if doi and doi not in seen_dois and not any(ch in doi for ch in (",", "|", " ", "\t", "\n")):
            seen_dois.add(doi)
            dois_to_lookup.append(doi)

    if not wids_to_fetch and not dois_to_lookup:
        return pos_wids, Counter(), {}, warnings

    headers = {"User-Agent": _user_agent(contact_email, env_var="OPENALEX_EMAIL")}
    api_key = str(os.environ.get("OPENALEX_API_KEY") or "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    ref_to_pos_count: Counter[str] = Counter()
    pos_refs_by_wid: dict[str, set[str]] = {}
    consumed_wids: set[str] = set()

    def _consume_results(items: Sequence[Any]) -> None:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            wid_item = str(item.get("id") or "").rsplit("/", 1)[-1].strip().upper()
            if not wid_item or not _OPENALEX_WORK_ID_RE.match(wid_item):
                continue
            pos_wids.add(wid_item)
            if wid_item in consumed_wids:
                continue
            consumed_wids.add(wid_item)
            refs = set(_extract_valid_oa_refs(item.get("referenced_works")))
            pos_refs_by_wid[wid_item] = refs
            for r in refs:
                ref_to_pos_count[r] += 1

    if wids_to_fetch:
        params = urllib.parse.urlencode(
            {
                "filter": f"openalex:{'|'.join(wids_to_fetch[:50])}",
                "per-page": str(min(50, len(wids_to_fetch))),
                "select": "id,doi,referenced_works",
            }
        )
        st, body, _, err = _safe_http_get(http_get, f"{OPENALEX_BASE}/works?{params}", headers, min(timeout, 12.0))
        if err:
            warnings.append(f"OpenAlex corpus citation lookup error: {err}")
        elif st == 200:
            try:
                data = json.loads(body.decode("utf-8"))
                if isinstance(data, Mapping) and _is_non_str_sequence(data.get("results")):
                    _consume_results(data["results"])
            except Exception:
                pass
        elif st == 429:
            warnings.append("OpenAlex corpus citation lookup hit HTTP 429; citation-overlap signals may be partial.")

    if dois_to_lookup:
        doi_filter = "|".join(f"https://doi.org/{d}" for d in dois_to_lookup[:50])
        params = urllib.parse.urlencode(
            {
                "filter": f"doi:{doi_filter}",
                "per-page": str(min(50, len(dois_to_lookup))),
                "select": "id,doi,referenced_works",
            }
        )
        st, body, _, err = _safe_http_get(http_get, f"{OPENALEX_BASE}/works?{params}", headers, min(timeout, 12.0))
        if err:
            warnings.append(f"OpenAlex corpus DOI citation lookup error: {err}")
        elif st == 200:
            try:
                data = json.loads(body.decode("utf-8"))
                if isinstance(data, Mapping) and _is_non_str_sequence(data.get("results")):
                    _consume_results(data["results"])
            except Exception:
                pass
        elif st == 429:
            warnings.append("OpenAlex corpus DOI citation lookup hit HTTP 429; citation-overlap signals may be partial.")

    return pos_wids, ref_to_pos_count, pos_refs_by_wid, warnings


def _build_rocchio_centroid(
    pos_maps: Sequence[Mapping[str, float]],
    neg_maps: Sequence[Mapping[str, float]],
    all_maps: Sequence[Mapping[str, float]],
    *,
    beta: float = 0.35,
) -> tuple[dict[str, float], Callable[[Mapping[str, float]], dict[str, float]]]:
    """Build a unit-L2 Rocchio centroid from unit-normalized positive and negative mean vectors."""
    n_docs = max(1, len(all_maps))
    df: Counter[str] = Counter()
    for wmap in all_maps:
        for term in wmap:
            df[term] += 1

    def _vec(wmap: Mapping[str, float]) -> dict[str, float]:
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, raw_tf in wmap.items():
            idf = math.log(1.0 + (n_docs + 1.0) / (df[term] + 1.0))
            val = (1.0 + math.log(max(1.0, raw_tf))) * idf
            vec[term] = val
            norm_sq += val * val
        if norm_sq <= 0.0:
            return {}
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return {t: v * inv_norm for t, v in vec.items()}

    def _unit_mean(maps: Sequence[Mapping[str, float]]) -> dict[str, float]:
        if not maps:
            return {}
        acc: dict[str, float] = {}
        for m in maps:
            v = _vec(m)
            for t, w in v.items():
                acc[t] = acc.get(t, 0.0) + w
        n_sq = sum(w * w for w in acc.values())
        if n_sq <= 0.0:
            return {}
        inv = 1.0 / math.sqrt(n_sq)
        return {t: w * inv for t, w in acc.items()}

    pos_unit = _unit_mean(pos_maps)
    if not pos_unit:
        return {}, _vec
    neg_unit = _unit_mean(neg_maps)
    centroid: dict[str, float] = {}
    for t, w in pos_unit.items():
        adj = w - beta * neg_unit.get(t, 0.0)
        if adj > 0.0:
            centroid[t] = adj
    c_sq = sum(w * w for w in centroid.values())
    if c_sq <= 0.0:
        return {}, _vec
    inv_c = 1.0 / math.sqrt(c_sq)
    return {t: w * inv_c for t, w in centroid.items()}, _vec


def _competition_ranks(ordered_indices: Sequence[int], key_fn: Callable[[int], Any]) -> dict[int, int]:
    """Assign standard competition ranks (1, 1, 3, ...) so tied scores share the exact same RRF rank."""
    ranks: dict[int, int] = {}
    prev_key: Any = object()
    cur_rank = 1
    for pos, idx in enumerate(ordered_indices, 1):
        k = key_fn(idx)
        if pos == 1 or k != prev_key:
            cur_rank = pos
            prev_key = k
        ranks[idx] = cur_rank
    return ranks


DEFAULT_RERANK_WEIGHTS: dict[str, float] = {
    "citation": 1.35,
    "coupling": 0.45,
    "lexical": 1.0,
    "provider": 0.45,
    "neg_beta": 0.35,
    "rrf_k": 10.0,
}


def parse_rerank_weights(raw: Any) -> dict[str, float]:
    """Validate and merge optional ``rerank_weights`` (dict or JSON object string) with calibrated defaults."""
    weights = dict(DEFAULT_RERANK_WEIGHTS)
    if raw is None or raw == "" or raw == {}:
        return weights
    parsed = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return weights
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in rerank_weights: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("rerank_weights must be a JSON object (e.g. '{\"coupling\": 0, \"lexical\": 2.0}').")
    unknown = [str(k) for k in parsed if str(k) not in DEFAULT_RERANK_WEIGHTS]
    if unknown:
        raise ValueError(
            f"Unknown rerank_weights key(s): {', '.join(sorted(unknown))}. "
            f"Allowed keys: {', '.join(DEFAULT_RERANK_WEIGHTS.keys())}."
        )
    for k, v in parsed.items():
        key = str(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"rerank_weights[{key!r}] must be a finite number (got {v!r}).")
        val = float(v)
        if val < 0.0:
            raise ValueError(f"rerank_weights[{key!r}] must be >= 0 (got {val}).")
        if key == "neg_beta":
            if val > 0.95:
                raise ValueError("rerank_weights['neg_beta'] must be in [0.0, 0.95].")
        elif key == "rrf_k":
            if val < 1.0 or val > 200.0:
                raise ValueError("rerank_weights['rrf_k'] must be in [1.0, 200.0].")
        else:
            if val > 100.0:
                raise ValueError(f"rerank_weights[{key!r}] must be in [0.0, 100.0] (got {val}).")
        weights[key] = val
    if (
        weights["citation"] == 0.0
        and weights["coupling"] == 0.0
        and weights["lexical"] == 0.0
        and weights["provider"] == 0.0
    ):
        raise ValueError("At least one of citation, coupling, lexical, or provider in rerank_weights must be > 0.")
    return weights


def _candidate_identity_keys(rec: Mapping[str, Any]) -> set[str]:
    keys: set[str] = set()
    doi = normalize_doi(str(rec.get("doi") or ""))
    if doi:
        keys.add(f"doi:{doi}")
    arx = extract_arxiv_id(str(rec.get("arxiv_id") or "")) or extract_arxiv_id(str(rec.get("url") or "")) or extract_arxiv_id(str(rec.get("doi") or ""))
    if arx:
        keys.add(f"arxiv:{arx}")
    oa = str(rec.get("openalex_id") or "").strip().upper()
    if oa and _OPENALEX_WORK_ID_RE.match(oa):
        keys.add(f"oa:{oa}")
    tkey = normalize_title_key(str(rec.get("title") or ""))
    if len(tkey) >= 12:
        keys.add(f"title:{tkey}")
    return keys


def _build_rocchio_scorer(
    pos_docs: Sequence[Mapping[str, float]],
    neg_docs: Sequence[Mapping[str, float]],
    all_docs: Sequence[Mapping[str, float]],
    *,
    beta: float = 0.35,
) -> tuple[dict[str, float], list[dict[str, float]], dict[str, float], Callable[[Mapping[str, float]], dict[str, float]]]:
    """Build unit-normalized positive/negative Rocchio vectors plus per-positive vectors for exact leave-one-out."""
    n_docs = max(1, len(all_docs))
    df: Counter[str] = Counter()
    for doc in all_docs:
        for term in doc:
            df[term] += 1
    idf = {term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

    def _tfidf_unit(doc: Mapping[str, float]) -> dict[str, float]:
        vec = {t: w * idf.get(t, 1.0) for t, w in doc.items() if w > 0.0}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm <= 0.0:
            return {}
        return {t: v / norm for t, v in vec.items()}

    pos_vecs: list[dict[str, float]] = []
    pos_sum: dict[str, float] = {}
    for d in pos_docs:
        uv = _tfidf_unit(d)
        pos_vecs.append(uv)
        for t, v in uv.items():
            pos_sum[t] = pos_sum.get(t, 0.0) + v

    neg_sum: dict[str, float] = {}
    n_neg = 0
    for d in neg_docs:
        uv = _tfidf_unit(d)
        if not uv:
            continue
        n_neg += 1
        for t, v in uv.items():
            neg_sum[t] = neg_sum.get(t, 0.0) + v
    neg_mean = {t: (v / n_neg) for t, v in neg_sum.items()} if n_neg > 0 else {}

    def _finalize(p_sum: Mapping[str, float], n_pos: int) -> dict[str, float]:
        if n_pos <= 0:
            return {}
        centroid: dict[str, float] = {}
        inv_p = 1.0 / float(n_pos)
        for t, v in p_sum.items():
            val = v * inv_p - (beta * neg_mean.get(t, 0.0) if neg_mean else 0.0)
            if val > 0.0:
                centroid[t] = val
        cnorm = math.sqrt(sum(v * v for v in centroid.values()))
        if cnorm <= 0.0:
            return {}
        return {t: v / cnorm for t, v in centroid.items()}

    full_centroid = _finalize(pos_sum, sum(1 for v in pos_vecs if v))
    return full_centroid, pos_vecs, neg_mean, _tfidf_unit


def _dot_with_loo_centroid(
    cand_vec: Mapping[str, float],
    full_centroid: Mapping[str, float],
    pos_vecs: Sequence[Mapping[str, float]],
    neg_mean: Mapping[str, float],
    *,
    exclude_pos_idx: int | None,
    beta: float,
) -> float:
    if not cand_vec:
        return 0.0
    if exclude_pos_idx is None or exclude_pos_idx < 0 or exclude_pos_idx >= len(pos_vecs):
        return sum(v * full_centroid.get(t, 0.0) for t, v in cand_vec.items()) if full_centroid else 0.0
    # Leave-one-out centroid: exclude the candidate's own positive corpus vector so verified papers
    # reappearing in search results do not inflate their own affinity and crush genuinely new papers.
    non_empty = sum(1 for i, pv in enumerate(pos_vecs) if i != exclude_pos_idx and pv)
    if non_empty <= 0:
        return 0.0
    pos_sum: dict[str, float] = {}
    for i, pv in enumerate(pos_vecs):
        if i == exclude_pos_idx or not pv:
            continue
        for t, v in pv.items():
            pos_sum[t] = pos_sum.get(t, 0.0) + v
    inv_p = 1.0 / float(non_empty)
    loo: dict[str, float] = {}
    for t, v in pos_sum.items():
        val = v * inv_p - (beta * neg_mean.get(t, 0.0) if neg_mean else 0.0)
        if val > 0.0:
            loo[t] = val
    cnorm = math.sqrt(sum(v * v for v in loo.values()))
    if cnorm <= 0.0:
        return 0.0
    return sum(v * (loo.get(t, 0.0) / cnorm) for t, v in cand_vec.items())


def score_and_rerank_candidates(
    candidates: list[dict[str, Any]],
    *,
    corpus_positives: Sequence[Mapping[str, Any]] = (),
    corpus_negatives: Sequence[Mapping[str, Any]] = (),
    sort: str = "relevance",
    has_snowball: bool = False,
    has_queries: bool = True,
    fetch_citation_graph: bool = False,
    rerank_weights: Mapping[str, Any] | str | None = None,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute deterministic citation-graph overlap and abstract-rich lexical corpus affinity on candidates."""
    explicit_weights = rerank_weights is not None and rerank_weights != "" and rerank_weights != {}
    weights = parse_rerank_weights(rerank_weights)
    if not candidates:
        return candidates, {
            "reranked": False,
            "positive_pool": len(corpus_positives),
            "negative_pool": len(corpus_negatives),
            "weights": weights,
            "warnings": [],
        }

    pos_list = [p for p in corpus_positives if isinstance(p, Mapping)]
    neg_list = [n for n in corpus_negatives if isinstance(n, Mapping)]

    for rec in candidates:
        seeds = rec.get("_seed_links")
        if isinstance(seeds, list) and seeds:
            rec["seed_overlap"] = len(set(seeds))
        elif has_snowball:
            rec["seed_overlap"] = 0

    pos_wids: set[str] = set()
    ref_to_pos_count: Counter[str] = Counter()
    pos_refs_by_wid: dict[str, set[str]] = {}
    cit_warnings: list[str] = []
    if fetch_citation_graph and pos_list:
        pos_wids, ref_to_pos_count, pos_refs_by_wid, cit_warnings = _fetch_corpus_citation_graph(
            pos_list,
            contact_email=contact_email,
            http_get=http_get,
            timeout=timeout,
        )

    any_citation_signal = False
    for rec in candidates:
        oa_id = str(rec.get("openalex_id") or "").strip().upper()
        cand_refs = set(rec.get("referenced_works") or ())
        own_refs = pos_refs_by_wid.get(oa_id, set()) if oa_id else set()
        other_pos_wids = (pos_wids - {oa_id}) if oa_id else pos_wids
        direct_citing_pos = (
            max(0, int(ref_to_pos_count.get(oa_id, 0)) - (1 if oa_id in own_refs else 0))
            if oa_id
            else 0
        )
        direct_cited_pos = len((cand_refs - {oa_id}) & other_pos_wids) if (cand_refs and other_pos_wids) else 0
        corpus_links = direct_citing_pos + direct_cited_pos
        shared_refs = (
            sum(1 for r in cand_refs if int(ref_to_pos_count.get(r, 0)) > (1 if r in own_refs else 0))
            if (cand_refs and ref_to_pos_count)
            else 0
        )
        if corpus_links > 0:
            rec["corpus_links"] = corpus_links
        if shared_refs > 0:
            rec["shared_refs"] = shared_refs
        if rec.get("seed_overlap", 0) > 0 or corpus_links > 0 or shared_refs > 0:
            any_citation_signal = True

    pos_entries: list[tuple[Mapping[str, Any], tuple[dict[str, float], dict[str, float], bool]]] = []
    pos_key_to_idx: dict[str, int] = {}
    for p in pos_list:
        feat = _extract_weighted_doc_features(
            title=str(p.get("title") or ""),
            abstract=str(p.get("abstract") or ""),
            findings=str(p.get("findings") or ""),
        )
        if not feat[0]:
            continue
        pidx = len(pos_entries)
        pos_entries.append((p, feat))
        for k in _candidate_identity_keys(p):
            pos_key_to_idx.setdefault(k, pidx)
    pos_feats = [f for _, f in pos_entries]

    neg_keys: set[str] = set()
    neg_feats: list[tuple[dict[str, float], dict[str, float], bool]] = []
    for n in neg_list:
        neg_keys.update(_candidate_identity_keys(n))
        feat = _extract_weighted_doc_features(
            title=str(n.get("title") or ""),
            abstract=str(n.get("abstract") or ""),
        )
        if feat[0]:
            neg_feats.append(feat)

    cand_pos_idx: list[int | None] = []
    cand_is_excluded: list[bool] = []
    for rec in candidates:
        ckeys = _candidate_identity_keys(rec)
        matched_idx: int | None = None
        for k in ckeys:
            if k in pos_key_to_idx:
                matched_idx = pos_key_to_idx[k]
                break
        cand_pos_idx.append(matched_idx)
        is_exc = bool(ckeys & neg_keys) and matched_idx is None
        cand_is_excluded.append(is_exc)
        if is_exc:
            rec["_corpus_excluded"] = True

    has_lexical_model = False
    if pos_feats:
        cand_feats = [
            _extract_weighted_doc_features(
                title=str(c.get("title") or ""),
                abstract=str(c.get("abstract") or ""),
            )
            for c in candidates
        ]
        all_uni = [f[0] for f in pos_feats] + [f[0] for f in neg_feats] + [f[0] for f in cand_feats]
        all_bi = [f[1] for f in pos_feats] + [f[1] for f in neg_feats] + [f[1] for f in cand_feats]
        neg_beta = weights["neg_beta"]
        uni_centroid, uni_pos_vecs, uni_neg_mean, uni_vec_fn = _build_rocchio_scorer(
            [f[0] for f in pos_feats], [f[0] for f in neg_feats], all_uni, beta=neg_beta
        )
        bi_centroid, bi_pos_vecs, bi_neg_mean, bi_vec_fn = _build_rocchio_scorer(
            [f[1] for f in pos_feats], [f[1] for f in neg_feats], all_bi, beta=neg_beta
        )
        has_lexical_model = bool(uni_centroid or bi_centroid)
        if has_lexical_model:
            for rec, (c_uni, c_bi, c_has_abs), pidx in zip(candidates, cand_feats, cand_pos_idx):
                u_dot = _dot_with_loo_centroid(
                    uni_vec_fn(c_uni),
                    uni_centroid,
                    uni_pos_vecs,
                    uni_neg_mean,
                    exclude_pos_idx=pidx,
                    beta=neg_beta,
                )
                b_dot = _dot_with_loo_centroid(
                    bi_vec_fn(c_bi),
                    bi_centroid,
                    bi_pos_vecs,
                    bi_neg_mean,
                    exclude_pos_idx=pidx,
                    beta=neg_beta,
                )
                if uni_centroid and bi_centroid:
                    score = 0.70 * u_dot + 0.30 * b_dot
                elif uni_centroid:
                    score = u_dot
                else:
                    score = b_dot
                if not c_has_abs:
                    score *= 0.75
                rec["corpus_affinity"] = round(max(0.0, min(1.0, score)), 3)

    reranked = False
    clean_sort = str(sort or "relevance").strip().lower()
    use_rrf = (
        (clean_sort == "corpus" and (has_lexical_model or any_citation_signal))
        or (has_snowball and has_queries and clean_sort == "relevance" and (has_lexical_model or any_citation_signal))
    )
    if use_rrf:
        n = len(candidates)
        idx_list = list(range(n))
        rrf_k = float(weights["rrf_k"])
        w_cit = float(weights["citation"])
        w_coup = float(weights["coupling"])
        w_lex = float(weights["lexical"])
        w_prov = float(weights["provider"])

        # Use each candidate's own best within-provider rank directly (no pooled competition-rank cliff
        # when fanning out multiple queries/providers). Snowball-only hits have no query rank (prov=0.0).
        has_any_explicit_pr = any(
            isinstance(candidates[i].get("_provider_rank"), int)
            and not isinstance(candidates[i].get("_provider_rank"), bool)
            and candidates[i]["_provider_rank"] > 0
            for i in idx_list
        )
        cit_contrib: dict[int, float] = {i: 0.0 for i in idx_list}
        coup_contrib: dict[int, float] = {i: 0.0 for i in idx_list}
        lex_contrib: dict[int, float] = {i: 0.0 for i in idx_list}
        prov_contrib: dict[int, float] = {}
        for i in idx_list:
            if w_prov <= 0.0:
                prov_contrib[i] = 0.0
                continue
            pr = candidates[i].get("_provider_rank")
            if isinstance(pr, int) and not isinstance(pr, bool) and pr > 0:
                prov_contrib[i] = w_prov * (rrf_k / (rrf_k + max(0, pr - 1)))
            elif not has_any_explicit_pr and has_queries:
                prov_contrib[i] = w_prov * (rrf_k / (rrf_k + i))
            else:
                prov_contrib[i] = 0.0

        if any_citation_signal:
            raw_direct = [
                2 * int(candidates[i].get("seed_overlap") or 0) + int(candidates[i].get("corpus_links") or 0)
                for i in idx_list
            ]
            max_direct = max(raw_direct, default=0)
            if w_cit > 0.0 and max_direct > 0:
                denom_d = math.log1p(float(max_direct))
                for idx, val in zip(idx_list, raw_direct):
                    if val > 0:
                        cit_contrib[idx] = w_cit * (math.log1p(float(val)) / denom_d)

            raw_coup: list[float] = []
            for i in idx_list:
                sr = int(candidates[i].get("shared_refs") or 0)
                if sr < 2:
                    raw_coup.append(0.0)
                else:
                    ref_len = max(1, len(candidates[i].get("referenced_works") or ()))
                    raw_coup.append(sr / math.sqrt(float(ref_len)))
            max_coup = max(raw_coup, default=0.0)
            if w_coup > 0.0 and max_coup > 0.0:
                for idx, val in zip(idx_list, raw_coup):
                    if val > 0.0:
                        coup_contrib[idx] = w_coup * (val / max_coup)

        if has_lexical_model and w_lex > 0.0:
            raw_aff = [float(candidates[i].get("corpus_affinity") or 0.0) for i in idx_list]
            max_aff = max(raw_aff, default=0.0)
            if max_aff > 0.0:
                # Floor denominator at 0.08 so a single tiny noisy match (e.g. 0.005) does not get full w_lex.
                aff_denom = max(max_aff, 0.08)
                for idx, val in zip(idx_list, raw_aff):
                    if val > 0.0:
                        lex_contrib[idx] = w_lex * (val / aff_denom)

        rrf_scores: dict[int, float] = {}
        for idx in idx_list:
            total = cit_contrib[idx] + coup_contrib[idx] + lex_contrib[idx] + prov_contrib[idx]
            rrf_scores[idx] = total
            parts: dict[str, float] = {}
            for pname, pval in (
                ("cit", cit_contrib[idx]),
                ("coup", coup_contrib[idx]),
                ("lex", lex_contrib[idx]),
                ("prov", prov_contrib[idx]),
            ):
                if pval >= 0.005:
                    parts[pname] = round(pval, 2)
            candidates[idx]["rrf_score"] = round(total, 2)
            candidates[idx]["rrf_parts"] = parts

        order = sorted(
            idx_list,
            key=lambda i: (
                1 if cand_is_excluded[i] else 0,
                -rrf_scores[i],
                -int(candidates[i].get("seed_overlap") or 0),
                -int(candidates[i].get("corpus_links") or 0),
                -float(candidates[i].get("corpus_affinity") or 0.0),
                i,
            ),
        )
        candidates = [candidates[i] for i in order]
        reranked = True
    elif has_snowball and not has_queries and clean_sort == "relevance":
        candidates = sorted(
            candidates,
            key=lambda rec: (
                -int(rec.get("seed_overlap") or 0),
                -int(rec.get("corpus_links") or 0),
                -int(rec.get("shared_refs") or 0),
                -float(rec.get("corpus_affinity") or 0.0),
                -(int(rec["citations"]) if isinstance(rec.get("citations"), int) else -1),
            ),
        )
        reranked = True

    if explicit_weights and not use_rrf:
        cit_warnings.append(
            f"rerank_weights was provided but ignored because sort={clean_sort!r} did not run corpus score fusion (pass sort='corpus' to apply rerank_weights)."
        )

    return candidates, {
        "reranked": reranked,
        "rrf_used": bool(use_rrf),
        "sort": clean_sort,
        "weights": weights,
        "positive_pool": len(pos_feats),
        "negative_pool": len(neg_feats),
        "positive_citation_nodes": len(pos_wids),
        "any_citation_signal": any_citation_signal,
        "warnings": cit_warnings,
    }


def run_database_search(
    *,
    queries: Sequence[str] | str = (),
    sources: Sequence[str] | str = ("openalex", "arxiv"),
    max_results_per_source: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
    sort: str = "relevance",
    snowball_seeds: Sequence[Mapping[str, Any]] = (),
    snowball_direction: str = "both",
    snowball_max_per_seed: int = 25,
    corpus_positives: Sequence[Mapping[str, Any]] = (),
    corpus_negatives: Sequence[Mapping[str, Any]] = (),
    rerank_weights: Mapping[str, Any] | str | None = None,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
    arxiv_delay_s: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic queries across keyless scholarly databases and merge results."""
    clean_sort = str(sort or "relevance").strip().lower()
    if clean_sort not in {"relevance", "date", "citations", "corpus"}:
        raise ValueError(f"Unsupported sort {sort!r}; expected one of 'relevance', 'date', 'citations', 'corpus'.")
    # Validate rerank_weights up front before making network calls!
    parsed_weights = parse_rerank_weights(rerank_weights)
    provider_sort = "relevance" if clean_sort == "corpus" else clean_sort
    raw_sources = _coerce_str_list(sources) if sources else ["openalex", "arxiv"]
    clean_sources: list[str] = []
    for s in raw_sources:
        low = s.lower()
        if low in {"openalex", "arxiv", "crossref"} and low not in clean_sources:
            clean_sources.append(low)
    if not clean_sources and not snowball_seeds:
        raise ValueError("Provide at least one supported source ('openalex', 'arxiv', 'crossref') or snowball_from.")

    warnings: list[str] = []
    clean_queries = _coerce_str_list(queries)
    if len(clean_queries) > MAX_QUERIES_PER_SEARCH:
        warnings.append(
            f"Capped queries from {len(clean_queries)} to {MAX_QUERIES_PER_SEARCH} per search_databases call."
        )
        clean_queries = clean_queries[:MAX_QUERIES_PER_SEARCH]

    seeds_list = list(snowball_seeds or ())
    if len(seeds_list) > MAX_SNOWBALL_SEEDS:
        warnings.append(
            f"Capped snowball_from seeds from {len(seeds_list)} to {MAX_SNOWBALL_SEEDS} per search_databases call."
        )
        seeds_list = seeds_list[:MAX_SNOWBALL_SEEDS]

    raw_hits: list[dict[str, Any]] = []
    provider_stats: list[dict[str, Any]] = []
    arxiv_calls = 0

    for clean_q in clean_queries:
        for prov in clean_sources:
            if prov == "openalex":
                recs, meta = search_openalex(
                    clean_q,
                    max_results=max_results_per_source,
                    year_from=year_from,
                    year_to=year_to,
                    sort=provider_sort,
                    contact_email=contact_email,
                    http_get=http_get,
                    timeout=timeout,
                )
            elif prov == "arxiv":
                if arxiv_calls > 0 and arxiv_delay_s > 0:
                    time.sleep(arxiv_delay_s)
                arxiv_calls += 1
                recs, meta = search_arxiv(
                    clean_q,
                    max_results=max_results_per_source,
                    year_from=year_from,
                    year_to=year_to,
                    sort=provider_sort,
                    contact_email=contact_email,
                    http_get=http_get,
                    timeout=timeout,
                )
            elif prov == "crossref":
                recs, meta = search_crossref(
                    clean_q,
                    max_results=max_results_per_source,
                    year_from=year_from,
                    year_to=year_to,
                    contact_email=contact_email,
                    http_get=http_get,
                    timeout=timeout,
                )
            else:
                continue
            for rank_in_prov, rec in enumerate(recs, 1):
                rec["_provider_rank"] = rank_in_prov
            raw_hits.extend(recs)
            provider_stats.append({"query": clean_q, **meta})
            warnings.extend(meta.get("warnings") or ())

    if seeds_list:
        sb_recs, sb_meta = snowball_openalex(
            seeds_list,
            direction=snowball_direction,
            max_per_seed=snowball_max_per_seed,
            year_from=year_from,
            year_to=year_to,
            contact_email=contact_email,
            http_get=http_get,
            timeout=timeout,
        )
        raw_hits.extend(sb_recs)
        provider_stats.append(sb_meta)
        warnings.extend(sb_meta.get("warnings") or ())

    merged = dedupe_and_merge_candidates(raw_hits)
    fetch_cit_graph = bool(corpus_positives) and any(
        c.get("openalex_id") or c.get("referenced_works") for c in merged
    )
    merged, corpus_rank_meta = score_and_rerank_candidates(
        merged,
        corpus_positives=corpus_positives,
        corpus_negatives=corpus_negatives,
        sort=clean_sort,
        has_snowball=bool(seeds_list),
        has_queries=bool(clean_queries),
        fetch_citation_graph=fetch_cit_graph,
        rerank_weights=rerank_weights,
        contact_email=contact_email,
        http_get=http_get,
        timeout=timeout,
    )
    warnings.extend(corpus_rank_meta.pop("warnings", ()))
    if merged and clean_sort == "corpus" and not corpus_rank_meta.get("reranked"):
        warnings.append(
            "sort='corpus' requested, but no verified/pinned papers with abstracts or citation links exist in the corpus yet; "
            "keeping provider relevance order."
        )
    return merged, {
        "raw_count": len(raw_hits),
        "deduped_count": len(merged),
        "provider_stats": provider_stats,
        "warnings": warnings,
        "corpus_ranking": corpus_rank_meta,
        "openalex_api_key_used": bool(str(os.environ.get("OPENALEX_API_KEY") or "").strip()),
    }


__all__ = [
    "DEFAULT_HTTP_TIMEOUT_S",
    "DEFAULT_RERANK_WEIGHTS",
    "HttpGetFn",
    "classify_corpus_polarity",
    "dedupe_and_merge_candidates",
    "default_http_get",
    "extract_arxiv_id",
    "extract_numeral_signature",
    "lookup_doi",
    "normalize_doi",
    "normalize_title_key",
    "parse_rerank_weights",
    "reconstruct_openalex_abstract",
    "run_database_search",
    "score_and_rerank_candidates",
    "search_arxiv",
    "search_crossref",
    "search_openalex",
    "snowball_openalex",
    "strip_jats_xml",
    "titles_match_conservatively",
]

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

from collections.abc import Callable, Mapping, Sequence
import html
import json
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
OPENALEX_BASE = "https://api.openalex.org"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
CROSSREF_BASE = "https://api.crossref.org"
DATACITE_BASE = "https://api.datacite.org"

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.|arxiv:)"
    r"([a-z\-]+(?:\.[a-z\-]+)?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_BARE_ARXIV_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$")
_ROMAN_TOKEN_RE = re.compile(r"^(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii|xiv|xv)$")
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_JATS_TAG_RE = re.compile(r"<[^>]+>")
_ARXIV_OPERATOR_RE = re.compile(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all):", re.IGNORECASE)


def default_http_get(
    url: str, headers: dict[str, str], timeout: float = DEFAULT_HTTP_TIMEOUT_S
) -> tuple[int, bytes, dict[str, str]]:
    """Perform a simple stdlib HTTP GET returning ``(status_code, body_bytes, headers_lower)``."""
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp.read(), hdrs
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        try:
            body = exc.read()
        except Exception:
            body = b""
        return int(exc.code), body, hdrs


def _polite_email(contact_email: str = "", *, env_var: str = "") -> str:
    clean = str(contact_email or "").strip()
    if clean:
        return clean
    if env_var:
        val = str(os.environ.get(env_var) or "").strip()
        if val:
            return val
    for fallback in ("OPENALEX_EMAIL", "CROSSREF_MAILTO"):
        val = str(os.environ.get(fallback) or "").strip()
        if val:
            return val
    return ""


def _user_agent(contact_email: str = "", *, env_var: str = "") -> str:
    email = _polite_email(contact_email, env_var=env_var)
    if email:
        return f"azo-science-workbench/0.2 (mailto:{email})"
    return "azo-science-workbench/0.2"


def normalize_doi(raw: str) -> str:
    clean = str(raw or "").strip()
    lower = clean.lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if lower.startswith(prefix):
            clean = clean[len(prefix) :].strip()
            lower = clean.lower()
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
    """Unicode-folded, punctuation-stripped lowercase title key for deduplication."""
    raw = unicodedata.normalize("NFKD", str(title or ""))
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = _DASH_RE.sub(" ", raw)
    raw = re.sub(r"[^a-zA-Z0-9\s]", " ", raw.lower())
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
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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

    authorships = work.get("authorships") if isinstance(work.get("authorships"), Sequence) else ()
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

    primary_loc = work.get("primary_location") if isinstance(work.get("primary_location"), Mapping) else {}
    primary_source = primary_loc.get("source") if isinstance(primary_loc.get("source"), Mapping) else {}
    venue = str(primary_source.get("display_name") or "").strip()

    oa_info = work.get("open_access") if isinstance(work.get("open_access"), Mapping) else {}
    oa_url = str(oa_info.get("oa_url") or "").strip()
    landing_url = str(primary_loc.get("landing_page_url") or "").strip()
    pdf_url = str(primary_loc.get("pdf_url") or "").strip()

    arxiv_id = extract_arxiv_id(doi) or extract_arxiv_id(landing_url) or extract_arxiv_id(oa_url) or extract_arxiv_id(pdf_url)
    url = landing_url or oa_url or pdf_url or (f"https://doi.org/{doi}" if doi else oa_id_raw)

    refs = work.get("referenced_works") if isinstance(work.get("referenced_works"), Sequence) else ()
    ref_ids = [str(r).rsplit("/", 1)[-1] for r in refs if str(r or "").strip()]

    note_bits: list[str] = []
    if oa_id:
        note_bits.append(f"OpenAlex: {oa_id}")
    if arxiv_id:
        note_bits.append(f"arXiv: {arxiv_id}")
    if oa_url and oa_url != url:
        note_bits.append(f"OA URL: {oa_url}")
    if pdf_url and pdf_url not in {url, oa_url}:
        note_bits.append(f"PDF URL: {pdf_url}")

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

    limit = max(1, min(200, int(max_results)))
    api_key = str(os.environ.get("OPENALEX_API_KEY") or "").strip()
    headers = {"User-Agent": _user_agent(contact_email, env_var="OPENALEX_EMAIL")}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    filters: list[str] = []
    if year_from is not None:
        filters.append(f"from_publication_date:{int(year_from)}-01-01")
    if year_to is not None:
        filters.append(f"to_publication_date:{int(year_to)}-12-31")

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

    # Keyless OpenAlex only supports page 1 (up to 100-200 items); cursor paging requires a free key.
    per_page = min(100, limit)
    cursor: str | None = "*" if (api_key and limit > 100) else None
    if not api_key and limit > 100:
        per_page = min(200, limit)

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
        status, body, _hdrs = http_get(url, headers, timeout)
        pages_fetched += 1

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

        meta = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
        if pages_fetched == 1:
            total_hits = int(meta.get("count") or 0)
        results = data.get("results") if isinstance(data.get("results"), Sequence) else ()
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

    if not api_key and total_hits > len(records) and limit > 100:
        warnings.append(
            "OpenAlex cursor paging past page 1 requires a free OPENALEX_API_KEY environment variable."
        )

    return records, {
        "provider": "openalex",
        "total_hits": total_hits,
        "returned": len(records),
        "api_key_used": bool(api_key),
        "warnings": warnings,
    }


def _resolve_openalex_seed(
    seed: Mapping[str, Any],
    *,
    headers: dict[str, str],
    http_get: HttpGetFn,
    timeout: float,
) -> tuple[str, list[str], str | None]:
    """Resolve a corpus source dict into ``(openalex_id, referenced_works, warning)``."""
    select_fields = "id,doi,display_name,title,publication_year,referenced_works"

    # 1. Explicit OpenAlex ID in notes (e.g. "OpenAlex: W123456")
    notes = str(seed.get("notes") or "")
    m = re.search(r"\bOpenAlex:\s*(W\d+)\b", notes)
    if m:
        wid = m.group(1)
        url = f"{OPENALEX_BASE}/works/{wid}?select={select_fields}"
        st, body, _ = http_get(url, headers, timeout)
        if st == 200:
            data = json.loads(body.decode("utf-8"))
            refs = [str(r).rsplit("/", 1)[-1] for r in (data.get("referenced_works") or []) if str(r or "").strip()]
            return wid, refs, None

    # 2. DOI lookup
    doi = normalize_doi(str(seed.get("doi") or ""))
    if doi:
        doi_url = urllib.parse.quote(f"https://doi.org/{doi}", safe="")
        url = f"{OPENALEX_BASE}/works/{doi_url}?select={select_fields}"
        st, body, _ = http_get(url, headers, timeout)
        if st == 200:
            data = json.loads(body.decode("utf-8"))
            found_title = str(data.get("display_name") or data.get("title") or "")
            seed_title = str(seed.get("title") or "")
            # Guard against OpenAlex mis-mapped arXiv DOIs by checking title consistency when both exist.
            if not seed_title or not found_title or titles_match_conservatively(seed_title, found_title):
                wid = str(data.get("id") or "").rsplit("/", 1)[-1]
                refs = [str(r).rsplit("/", 1)[-1] for r in (data.get("referenced_works") or []) if str(r or "").strip()]
                if wid:
                    return wid, refs, None

    # 3. Title search fallback (verified against title)
    seed_title = str(seed.get("title") or "").strip()
    if seed_title:
        params = urllib.parse.urlencode({"search": seed_title, "per-page": "5", "select": select_fields})
        url = f"{OPENALEX_BASE}/works?{params}"
        st, body, _ = http_get(url, headers, timeout)
        if st == 200:
            data = json.loads(body.decode("utf-8"))
            for item in data.get("results") or ():
                if not isinstance(item, Mapping):
                    continue
                cand_title = str(item.get("display_name") or item.get("title") or "")
                if titles_match_conservatively(seed_title, cand_title):
                    wid = str(item.get("id") or "").rsplit("/", 1)[-1]
                    refs = [str(r).rsplit("/", 1)[-1] for r in (item.get("referenced_works") or []) if str(r or "").strip()]
                    if wid:
                        return wid, refs, None

    return "", [], f"Could not resolve OpenAlex record for {seed.get('id') or seed_title!r}."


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

    per_seed = max(1, min(100, int(max_per_seed)))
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
        wid, ref_ids, warn = _resolve_openalex_seed(seed, headers=headers, http_get=http_get, timeout=timeout)
        if warn or not wid:
            if warn:
                warnings.append(warn)
            continue
        resolved_seeds += 1
        seed_label = str(seed.get("id") or wid)

        if clean_dir in {"forward", "both"}:
            filters = [f"cites:{wid}"]
            if year_from is not None:
                filters.append(f"from_publication_date:{int(year_from)}-01-01")
            if year_to is not None:
                filters.append(f"to_publication_date:{int(year_to)}-12-31")
            params = urllib.parse.urlencode(
                {
                    "filter": ",".join(filters),
                    "per-page": str(per_seed),
                    "sort": "cited_by_count:desc",
                    "select": select_fields,
                }
            )
            st, body, _ = http_get(f"{OPENALEX_BASE}/works?{params}", headers, timeout)
            if st == 200:
                data = json.loads(body.decode("utf-8"))
                for raw_work in data.get("results") or ():
                    if isinstance(raw_work, Mapping):
                        parsed = _parse_openalex_work(raw_work)
                        if parsed is not None:
                            parsed["tags"] = list(parsed.get("tags") or []) + ["snowball:forward", f"cites:{seed_label}"]
                            records.append(parsed)
            elif st == 429:
                warnings.append(
                    f"OpenAlex forward snowball hit HTTP 429 for {seed_label}. "
                    + ("" if api_key else "Set OPENALEX_API_KEY for a free $1/day personal budget.")
                )
            else:
                warnings.append(f"OpenAlex forward snowball failed for {seed_label} (HTTP {st}).")

        if clean_dir in {"backward", "both"} and ref_ids:
            batch_ids = ref_ids[: min(50, per_seed)]
            filters = [f"openalex:{'|'.join(batch_ids)}"]
            if year_from is not None:
                filters.append(f"from_publication_date:{int(year_from)}-01-01")
            if year_to is not None:
                filters.append(f"to_publication_date:{int(year_to)}-12-31")
            params = urllib.parse.urlencode(
                {
                    "filter": ",".join(filters),
                    "per-page": str(len(batch_ids)),
                    "select": select_fields,
                }
            )
            st, body, _ = http_get(f"{OPENALEX_BASE}/works?{params}", headers, timeout)
            if st == 200:
                data = json.loads(body.decode("utf-8"))
                for raw_work in data.get("results") or ():
                    if isinstance(raw_work, Mapping):
                        parsed = _parse_openalex_work(raw_work)
                        if parsed is not None:
                            parsed["tags"] = list(parsed.get("tags") or []) + ["snowball:backward", f"cited_by:{seed_label}"]
                            records.append(parsed)
            elif st == 429:
                warnings.append(
                    f"OpenAlex backward snowball hit HTTP 429 for {seed_label}. "
                    + ("" if api_key else "Set OPENALEX_API_KEY for a free $1/day personal budget.")
                )
            else:
                warnings.append(f"OpenAlex backward snowball failed for {seed_label} (HTTP {st}).")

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
    # Split quoted phrases and bare terms into an all: query without fragile punctuation.
    parts: list[str] = []
    for m in re.finditer(r'"([^"]+)"|(\S+)', raw):
        phrase, word = m.group(1), m.group(2)
        if phrase:
            clean = re.sub(r"\s+", " ", phrase).strip()
            if clean:
                parts.append(f'all:"{clean}"')
        elif word:
            upper = word.upper()
            if upper in {"AND", "OR", "ANDNOT"}:
                parts.append(upper)
            else:
                clean = word.strip("(),;:")
                if clean:
                    parts.append(f"all:{clean}")
    if not parts:
        return f"all:{raw}"
    # Insert implicit AND between adjacent non-operator clauses.
    out: list[str] = []
    for part in parts:
        if out and part not in {"AND", "OR", "ANDNOT"} and out[-1] not in {"AND", "OR", "ANDNOT"}:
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

    limit = max(1, min(100, int(max_results)))
    fetch_limit = min(150, limit * 2) if (year_from is not None or year_to is not None) else limit
    sort_key = str(sort or "relevance").strip().lower()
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
    status, body, _hdrs = http_get(f"{ARXIV_API_URL}?{params}", headers, timeout)
    warnings: list[str] = []
    if status != 200:
        snippet = body.decode("utf-8", errors="replace")[:200]
        warnings.append(f"arXiv returned HTTP {status}: {snippet}")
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
        if not raw_title or raw_title.lower() == "error":
            continue
        raw_id = (entry.findtext("a:id", "", ns) or "").strip()
        arxiv_id = extract_arxiv_id(raw_id)
        published = (entry.findtext("a:published", "", ns) or "").strip()
        year = _safe_int(published[:4]) if len(published) >= 4 else None
        if year_from is not None and (year is None or year < int(year_from)):
            continue
        if year_to is not None and (year is None or year > int(year_to)):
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

    return records, {
        "provider": "arxiv",
        "total_hits": total_hits,
        "returned": len(records),
        "warnings": warnings,
    }


def _parse_crossref_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    titles = item.get("title") if isinstance(item.get("title"), Sequence) else ()
    title = re.sub(r"\s+", " ", str(titles[0] if titles else "")).strip()
    if not title:
        return None
    doi = normalize_doi(str(item.get("DOI") or ""))

    author_names: list[str] = []
    for a in item.get("author") or ():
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
        if isinstance(dp, Sequence) and dp and isinstance(dp[0], Sequence) and dp[0]:
            year = _safe_int(dp[0][0])
            if year is not None:
                break

    containers = item.get("container-title") if isinstance(item.get("container-title"), Sequence) else ()
    venue = re.sub(r"\s+", " ", str(containers[0] if containers else item.get("publisher") or "")).strip()
    url = str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
    citations = _safe_int(item.get("is-referenced-by-count"))
    abstract = strip_jats_xml(str(item.get("abstract") or ""))

    refs = item.get("reference") if isinstance(item.get("reference"), Sequence) else ()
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
    titles = attrs.get("titles") if isinstance(attrs.get("titles"), Sequence) else ()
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

    st, body, _ = http_get(f"{CROSSREF_BASE}/works/{encoded}", headers, timeout)
    if st == 200:
        try:
            msg = json.loads(body.decode("utf-8")).get("message")
            rec = _parse_crossref_item(msg) if isinstance(msg, Mapping) else None
            if rec is not None:
                return rec, {"provider": "crossref", "resolved": True, "warnings": warnings}
        except Exception as exc:
            warnings.append(f"Crossref JSON parse error: {exc}")
    elif st != 404:
        warnings.append(f"Crossref returned HTTP {st} for {clean}.")

    # Fallback to DataCite (covers arXiv 10.48550/arXiv.*, Zenodo, OSF, datasets).
    dc_st, dc_body, _ = http_get(f"{DATACITE_BASE}/dois/{encoded}", headers, timeout)
    if dc_st == 200:
        try:
            payload = json.loads(dc_body.decode("utf-8")).get("data")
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

    rows = max(1, min(100, int(max_results)))
    params: dict[str, str] = {"query": q, "rows": str(rows)}
    filters: list[str] = []
    if year_from is not None:
        filters.append(f"from-pub-date:{int(year_from)}-01-01")
    if year_to is not None:
        filters.append(f"until-pub-date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)

    headers = {"User-Agent": _user_agent(contact_email, env_var="CROSSREF_MAILTO")}
    st, body, _ = http_get(f"{CROSSREF_BASE}/works?{urllib.parse.urlencode(params)}", headers, timeout)
    warnings: list[str] = []
    if st != 200:
        snippet = body.decode("utf-8", errors="replace")[:200]
        warnings.append(f"Crossref returned HTTP {st}: {snippet}")
        return [], {"provider": "crossref", "total_hits": 0, "returned": 0, "warnings": warnings}

    try:
        msg = json.loads(body.decode("utf-8")).get("message") or {}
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


def run_database_search(
    *,
    queries: Sequence[str] = (),
    sources: Sequence[str] = ("openalex", "arxiv"),
    max_results_per_source: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
    sort: str = "relevance",
    snowball_seeds: Sequence[Mapping[str, Any]] = (),
    snowball_direction: str = "both",
    snowball_max_per_seed: int = 25,
    contact_email: str = "",
    http_get: HttpGetFn = default_http_get,
    timeout: float = DEFAULT_HTTP_TIMEOUT_S,
    arxiv_delay_s: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic queries across keyless scholarly databases and merge results."""
    clean_sources: list[str] = []
    for s in sources or ("openalex", "arxiv"):
        low = str(s or "").strip().lower()
        if low in {"openalex", "arxiv", "crossref"} and low not in clean_sources:
            clean_sources.append(low)
    if not clean_sources and not snowball_seeds:
        raise ValueError("Provide at least one supported source ('openalex', 'arxiv', 'crossref') or snowball_from.")

    raw_hits: list[dict[str, Any]] = []
    provider_stats: list[dict[str, Any]] = []
    warnings: list[str] = []
    arxiv_calls = 0

    for q in queries:
        clean_q = str(q or "").strip()
        if not clean_q:
            continue
        for prov in clean_sources:
            if prov == "openalex":
                recs, meta = search_openalex(
                    clean_q,
                    max_results=max_results_per_source,
                    year_from=year_from,
                    year_to=year_to,
                    sort=sort,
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
                    sort=sort,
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
            raw_hits.extend(recs)
            provider_stats.append({"query": clean_q, **meta})
            warnings.extend(meta.get("warnings") or ())

    if snowball_seeds:
        sb_recs, sb_meta = snowball_openalex(
            snowball_seeds,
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
    return merged, {
        "raw_count": len(raw_hits),
        "deduped_count": len(merged),
        "provider_stats": provider_stats,
        "warnings": warnings,
        "openalex_api_key_used": bool(str(os.environ.get("OPENALEX_API_KEY") or "").strip()),
    }


__all__ = [
    "DEFAULT_HTTP_TIMEOUT_S",
    "HttpGetFn",
    "dedupe_and_merge_candidates",
    "default_http_get",
    "extract_arxiv_id",
    "extract_numeral_signature",
    "lookup_doi",
    "normalize_doi",
    "normalize_title_key",
    "reconstruct_openalex_abstract",
    "run_database_search",
    "search_arxiv",
    "search_crossref",
    "search_openalex",
    "snowball_openalex",
    "strip_jats_xml",
    "titles_match_conservatively",
]

"""Safe AST-based ``where`` filter expressions and structured ``fields`` helpers for Science Workbench.

All helpers in this module are pure and Sans-I/O (zero ``eval``/``exec``, zero disk or network I/O).
They power unified querying, sorting, grouping, batch annotation, and batch pruning across
``list_sources``, ``update_source``, ``remove_source``, ``scan_abstracts``, and ``search_corpus``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
import functools
import json
import math
import re
from typing import Any

from science_workbench_lib.state import (
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
)

MAX_WHERE_LEN = 1000
MAX_WHERE_NODES = 128

_RETRIEVAL_ONLY_FIELD_KEYS: frozenset[str] = frozenset(
    {"seed_overlap", "corpus_links", "shared_refs", "corpus_affinity"}
)

BUILTIN_SOURCE_FIELDS: frozenset[str] = frozenset(
    {
        "source_id",
        "id",
        "title",
        "authors",
        "year",
        "venue",
        "doi",
        "url",
        "citations",
        "verification_status",
        "access_tier",
        "pinned",
        "tags",
        "findings",
        "notes",
        "has_abstract",
        "has_fulltext",
        "span_count",
        "reader_count",
        "note_count",
        "scanned",
    }
)

_LITERAL_NAME_ALIASES: dict[str, Any] = {
    "true": True,
    "True": True,
    "false": False,
    "False": False,
    "null": None,
    "None": None,
}

_BUILTIN_SORT_KINDS: dict[str, str] = {
    "year": "number",
    "citations": "number",
    "span_count": "number",
    "reader_count": "number",
    "note_count": "number",
    "pinned": "boolean",
    "has_abstract": "boolean",
    "has_fulltext": "boolean",
    "scanned": "boolean",
    "title": "string",
    "authors": "string",
    "venue": "string",
    "verification_status": "string",
    "access_tier": "string",
    "source_id": "string",
    "id": "string",
}


@functools.total_ordering
class _RevOrd:
    """Invert comparison order for strings/tuples inside multi-key sort tuples."""

    __slots__ = ("val",)

    def __init__(self, val: Any) -> None:
        self.val = val

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, _RevOrd):
            return NotImplemented
        return self.val > other.val

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _RevOrd):
            return NotImplemented
        return self.val == other.val


def _source_sort_key(sid: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", sid)
    return (int(m.group(1)), sid) if m else (10**9, sid)


def sanitize_md_inline(value: Any, *, max_len: int = 120) -> str:
    """Sanitize untrusted text for single-line Markdown headings and list items."""
    raw_str = "" if value is None else str(value)
    text = re.sub(r"[\r\n\t]+", " ", raw_str)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("`", "'").lstrip("#").strip()
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "(empty)"


_FIELD_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def validate_field_prefix(prefix: str) -> str:
    """Validate an optional persisted field prefix so generated keys are always valid ``where`` identifiers."""
    clean = str(prefix or "").strip()
    if not clean:
        return ""
    if not _FIELD_PREFIX_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid field_prefix {prefix!r}: must start with a letter and contain only ASCII letters, digits, and '_'."
        )
    return clean


def sanitize_field_value(value: Any, *, _depth: int = 0) -> Any:
    """Recursively normalize a JSON value for durable storage in ``src['fields']``."""
    if _depth > 8:
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [sanitize_field_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k).strip()
            if key:
                out[key] = sanitize_field_value(v, _depth=_depth + 1)
        return out
    return str(value)


def parse_fields_arg(raw: Any) -> dict[str, Any]:
    """Parse a dict or JSON-encoded object string into a sanitized fields mapping."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in fields argument: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("fields must be a JSON object mapping field names to values.")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key or key.startswith("_"):
            raise ValueError(f"Invalid field name {k!r}: must be non-empty and not start with '_'.")
        out[key] = sanitize_field_value(v)
    return out


def _values_equal_strict_types(a: Any, b: Any) -> bool:
    """Deep equality preserving bool vs int distinction (e.g., [True] != [1])."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_values_equal_strict_types(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_values_equal_strict_types(a[k], b[k]) for k in a)
    return a == b


def merge_source_fields(
    src: dict[str, Any],
    updates: Mapping[str, Any],
    *,
    prefix: str = "",
) -> bool:
    """Merge sanitized key/value annotations into ``src['fields']`` (preserving None values).

    Returns True if ``src['fields']`` was modified.
    """
    existing = src.get("fields")
    fields_map: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    pref = validate_field_prefix(prefix) if str(prefix or "").strip() else ""
    changed = False
    for k, v in updates.items():
        raw_key = str(k).strip()
        if not raw_key or raw_key.startswith("_"):
            continue
        full_key = f"{pref}{raw_key}" if pref else raw_key
        clean_val = sanitize_field_value(v)
        if full_key not in fields_map or not _values_equal_strict_types(fields_map[full_key], clean_val):
            fields_map[full_key] = clean_val
            changed = True
    if changed or not isinstance(existing, dict):
        src["fields"] = fields_map
    return changed


def resolve_source_field(
    src: Mapping[str, Any],
    field_name: str,
    *,
    durable: Any = None,
    rt: Any = None,
    explicit_fields_ns: bool = False,
) -> Any:
    """Resolve a built-in metadata field or persisted scan field on ``src``."""
    name = str(field_name or "").strip()
    if not name:
        return None
    if name.startswith("fields."):
        explicit_fields_ns = True
        name = name[len("fields.") :].strip()
        if not name:
            return None

    if explicit_fields_ns:
        fields = src.get("fields")
        return fields.get(name) if isinstance(fields, Mapping) else None

    if name == "fields":
        fmap = src.get("fields")
        return dict(fmap) if isinstance(fmap, Mapping) else {}

    sid = str(src.get("id") or "")
    if name in ("source_id", "id"):
        return sid
    if name == "has_abstract":
        if str(src.get("abstract") or "").strip() or str(src.get("abstract_sha256") or "").strip():
            return True
        if rt is not None and sid:
            return bool(str(rt.ref_texts.get(ref_abstract_buffer_id(sid), "") or "").strip())
        return False
    if name == "has_fulltext":
        if str(src.get("access_tier") or "") == "full_text" or str(src.get("fulltext_sha256") or "").strip():
            return True
        if rt is not None and sid:
            return bool(str(rt.ref_texts.get(ref_fulltext_buffer_id(sid), "") or "").strip())
        return False
    if name == "span_count":
        if durable is not None and sid:
            return sum(1 for sp in (durable.spans or {}).values() if sp.get("source_id") == sid)
        return 0
    if name == "reader_count":
        rlog = src.get("reader_log")
        if isinstance(rlog, list):
            return sum(
                1
                for entry in rlog
                if isinstance(entry, Mapping)
                and str(entry.get("status") or "") == "completed"
                and not str(entry.get("summary") or "").lstrip().startswith("RLM task failed:")
            )
        return 0
    if name == "note_count":
        if durable is not None and sid:
            return sum(
                1
                for note in (durable.notes or {}).values()
                if isinstance(note, Mapping) and sid in (note.get("source_ids") or ())
            )
        return 0
    if name == "scanned":
        fmap = src.get("fields")
        if isinstance(fmap, Mapping):
            return any(k not in _RETRIEVAL_ONLY_FIELD_KEYS for k in fmap)
        return False
    if name in BUILTIN_SOURCE_FIELDS:
        return src.get(name)

    fields = src.get("fields")
    if isinstance(fields, Mapping):
        return fields.get(name)
    return None


def _is_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _safe_eq(lhs: Any, rhs: Any) -> bool:
    if lhs is None or rhs is None:
        return lhs is None and rhs is None
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return isinstance(lhs, bool) and isinstance(rhs, bool) and lhs is rhs
    if _is_number(lhs) and _is_number(rhs):
        return lhs == rhs
    if isinstance(lhs, str) and isinstance(rhs, str):
        return lhs == rhs
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        return len(lhs) == len(rhs) and all(_safe_eq(a, b) for a, b in zip(lhs, rhs))
    if isinstance(lhs, (set, frozenset)) and isinstance(rhs, (set, frozenset)):
        return len(lhs) == len(rhs) and all(any(_safe_eq(a, b) for b in rhs) for a in lhs)
    return type(lhs) is type(rhs) and lhs == rhs


def _safe_in(lhs: Any, rhs: Any) -> bool:
    if rhs is None:
        return False
    if isinstance(rhs, str):
        if not isinstance(lhs, str):
            return False
        return lhs.casefold() in rhs.casefold()
    if isinstance(rhs, Mapping):
        if not isinstance(lhs, str):
            return False
        return lhs in rhs
    if isinstance(rhs, (list, tuple, set, frozenset)):
        if isinstance(lhs, str):
            lhs_cf = lhs.casefold()
            for elem in rhs:
                if isinstance(elem, str) and elem.casefold() == lhs_cf:
                    return True
            return False
        return any(_safe_eq(lhs, elem) for elem in rhs)
    return False


def _safe_ordered_cmp(op: ast.cmpop, lhs: Any, rhs: Any) -> bool:
    if lhs is None or rhs is None:
        return False
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return False
    if _is_number(lhs) and _is_number(rhs):
        a, b = lhs, rhs
    elif isinstance(lhs, str) and isinstance(rhs, str):
        a, b = lhs, rhs
    else:
        return False
    if isinstance(op, ast.Lt):
        return a < b
    if isinstance(op, ast.LtE):
        return a <= b
    if isinstance(op, ast.Gt):
        return a > b
    if isinstance(op, ast.GtE):
        return a >= b
    return False


def _validate_ast(node: ast.AST) -> None:
    nodes = list(ast.walk(node))
    if len(nodes) > MAX_WHERE_NODES:
        raise ValueError(f"where expression is too complex ({len(nodes)} AST nodes; max {MAX_WHERE_NODES}).")
    for n in nodes:
        if isinstance(n, ast.Expression):
            continue
        if isinstance(n, ast.BoolOp):
            if not isinstance(n.op, (ast.And, ast.Or)):
                raise ValueError(f"Unsupported boolean operator in where expression: {type(n.op).__name__}.")
            continue
        if isinstance(n, (ast.And, ast.Or)):
            continue
        if isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.Not, ast.UAdd, ast.USub)):
                raise ValueError(f"Unsupported unary operator in where expression: {type(n.op).__name__}.")
            if isinstance(n.op, (ast.UAdd, ast.USub)) and not (
                isinstance(n.operand, ast.Constant)
                and isinstance(n.operand.value, (int, float))
                and not isinstance(n.operand.value, bool)
            ):
                raise ValueError("Unary +/- in where expression is only allowed on numeric literals.")
            continue
        if isinstance(n, (ast.Not, ast.UAdd, ast.USub)):
            continue
        if isinstance(n, ast.Compare):
            for op, comp in zip(n.ops, n.comparators):
                if not isinstance(
                    op,
                    (
                        ast.Eq,
                        ast.NotEq,
                        ast.Lt,
                        ast.LtE,
                        ast.Gt,
                        ast.GtE,
                        ast.In,
                        ast.NotIn,
                        ast.Is,
                        ast.IsNot,
                    ),
                ):
                    raise ValueError(f"Unsupported comparison operator in where expression: {type(op).__name__}.")
                if isinstance(op, (ast.Is, ast.IsNot)):
                    is_null_or_bool = (
                        isinstance(comp, ast.Constant) and (comp.value is None or isinstance(comp.value, bool))
                    ) or (isinstance(comp, ast.Name) and comp.id in _LITERAL_NAME_ALIASES)
                    if not is_null_or_bool:
                        raise ValueError(
                            "The 'is' / 'is not' operator in where expressions is only allowed with null/None/true/false; "
                            "use '==' or '!=' for value comparisons."
                        )
            continue
        if isinstance(
            n,
            (
                ast.Eq,
                ast.NotEq,
                ast.Lt,
                ast.LtE,
                ast.Gt,
                ast.GtE,
                ast.In,
                ast.NotIn,
                ast.Is,
                ast.IsNot,
            ),
        ):
            continue
        if isinstance(n, ast.Constant):
            val = n.value
            if val is None or isinstance(val, (bool, int, str)):
                continue
            if isinstance(val, float) and math.isfinite(val):
                continue
            raise ValueError(f"Unsupported literal in where expression: {val!r}.")
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            for elt in n.elts:
                if isinstance(elt, ast.Constant):
                    continue
                if isinstance(elt, ast.UnaryOp) and isinstance(elt.op, (ast.UAdd, ast.USub)):
                    continue
                if isinstance(elt, ast.Name) and elt.id in _LITERAL_NAME_ALIASES:
                    continue
                raise ValueError("List/tuple/set literals in where expressions may only contain constant values.")
            continue
        if isinstance(n, ast.Name):
            if n.id.startswith("_"):
                raise ValueError(f"Private identifier {n.id!r} is not allowed in where expression.")
            continue
        if isinstance(n, ast.Attribute):
            if not (isinstance(n.value, ast.Name) and n.value.id == "fields"):
                raise ValueError("Attribute access in where expression is only supported for 'fields.<name>'.")
            if n.attr.startswith("_"):
                raise ValueError(f"Private attribute {n.attr!r} is not allowed in where expression.")
            continue
        if isinstance(n, ast.Load):
            continue
        raise ValueError(
            f"Unsupported syntax in where expression ({type(n).__name__}). "
            "Use comparisons (==, !=, <, <=, >, >=, in, not in), boolean operators (and, or, not), "
            "literals, built-in source fields, and scan fields (or fields.<name>)."
        )


def _eval_node(node: ast.AST, src: Mapping[str, Any], durable: Any, rt: Any) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, src, durable, rt)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _LITERAL_NAME_ALIASES:
            return _LITERAL_NAME_ALIASES[node.id]
        return resolve_source_field(src, node.id, durable=durable, rt=rt)
    if isinstance(node, ast.Attribute):
        # Validated to be fields.<attr>
        return resolve_source_field(src, node.attr, durable=durable, rt=rt, explicit_fields_ns=True)
    if isinstance(node, ast.List):
        return [_eval_node(e, src, durable, rt) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(e, src, durable, rt) for e in node.elts)
    if isinstance(node, ast.Set):
        return set(_eval_node(e, src, durable, rt) for e in node.elts)
    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, src, durable, rt)
        if isinstance(node.op, ast.Not):
            return not bool(val)
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return +val
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for v in node.values:
                if not bool(_eval_node(v, src, durable, rt)):
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for v in node.values:
                if bool(_eval_node(v, src, durable, rt)):
                    return True
            return False
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, src, durable, rt)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, src, durable, rt)
            if isinstance(op, ast.Eq):
                ok = _safe_eq(left, right)
            elif isinstance(op, ast.NotEq):
                ok = not _safe_eq(left, right)
            elif isinstance(op, ast.Is):
                ok = left is right
            elif isinstance(op, ast.IsNot):
                ok = left is not right
            elif isinstance(op, ast.In):
                ok = _safe_in(left, right)
            elif isinstance(op, ast.NotIn):
                ok = not _safe_in(left, right)
            else:
                ok = _safe_ordered_cmp(op, left, right)
            if not ok:
                return False
            left = right
        return True
    return False


WherePredicate = Callable[[Mapping[str, Any], Any, Any], bool]


def compile_where_expr(expr: str) -> WherePredicate:
    """Validate and compile a safe ``where`` expression into a pure predicate ``(src, durable, rt) -> bool``."""
    raw = str(expr or "").strip()
    if not raw:
        raise ValueError("where expression must not be empty.")
    if len(raw) > MAX_WHERE_LEN:
        raise ValueError(f"where expression exceeds maximum length ({MAX_WHERE_LEN} chars).")
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid where expression syntax: {exc.msg}") from exc
    _validate_ast(tree)

    def _pred(src: Mapping[str, Any], durable: Any = None, rt: Any = None) -> bool:
        return bool(_eval_node(tree, src, durable, rt))

    return _pred


def _infer_field_kind(
    records: Sequence[Mapping[str, Any]],
    field: str,
    *,
    durable: Any = None,
    rt: Any = None,
) -> str:
    if not field.startswith("fields.") and field in _BUILTIN_SORT_KINDS:
        return _BUILTIN_SORT_KINDS[field]
    seen_num = False
    seen_bool = False
    seen_str = False
    for src in records:
        val = resolve_source_field(src, field, durable=durable, rt=rt)
        if val is None or val == "":
            continue
        if isinstance(val, bool):
            seen_bool = True
        elif _is_number(val):
            seen_num = True
        elif isinstance(val, str):
            seen_str = True
    if seen_num and not seen_str and not seen_bool:
        return "number"
    if seen_bool and not seen_num and not seen_str:
        return "boolean"
    return "string"


def _validate_field_spec(field: str, *, param_name: str) -> str:
    clean = str(field or "").strip()
    if not clean:
        raise ValueError(f"{param_name} must specify a field name.")
    if clean.startswith("fields."):
        sub = clean[len("fields.") :].strip()
        if not sub or sub.startswith("_"):
            raise ValueError(f"Invalid {param_name} field {field!r}.")
        return f"fields.{sub}"
    if clean.startswith("_"):
        raise ValueError(f"Invalid {param_name} field {field!r}.")
    return clean


def sort_source_records(
    records: Sequence[Mapping[str, Any]],
    *,
    sort_by: str = "",
    durable: Any = None,
    rt: Any = None,
) -> tuple[list[Mapping[str, Any]], str]:
    """Deterministically sort source records by a built-in or persisted scan field.

    Returns ``(sorted_records, normalized_sort_spec)``.
    """
    raw = str(sort_by or "").strip()
    if not raw:
        return list(records), ""

    direction = ""
    field = raw
    if raw[0] in ("+", "-"):
        direction = raw[0]
        field = raw[1:].strip()
    field = _validate_field_spec(field, param_name="sort_by")

    kind = _infer_field_kind(records, field, durable=durable, rt=rt)
    if not direction:
        direction = "-" if kind in ("number", "boolean") else "+"
    descending = direction == "-"
    norm_spec = f"{direction}{field}"

    def _key(src: Mapping[str, Any]) -> tuple[Any, ...]:
        sid = str(src.get("id") or "")
        if field in ("source_id", "id"):
            sk = _source_sort_key(sid)
            primary: tuple[Any, ...] = (0, _RevOrd(sk) if descending else sk)
        else:
            val = resolve_source_field(src, field, durable=durable, rt=rt)
            if val is None or val == "" or isinstance(val, (list, dict)) or (isinstance(val, float) and not math.isfinite(val)):
                primary = (1, 0)
            elif kind == "boolean":
                num = 1 if bool(val) else 0
                primary = (0, -num if descending else num)
            elif kind == "number":
                if _is_number(val):
                    primary = (0, -val if descending else val)
                else:
                    primary = (1, 0)
            else:
                sval = str(val).strip().casefold()
                primary = (0, _RevOrd(sval) if descending else sval)

        cites = src.get("citations")
        cites_key = (0, -int(cites)) if isinstance(cites, int) and not isinstance(cites, bool) else (1, 0)
        return (primary, cites_key, _source_sort_key(sid))

    return sorted(records, key=_key), norm_spec


def group_source_records(
    records: Sequence[Mapping[str, Any]],
    *,
    group_by: str,
    durable: Any = None,
    rt: Any = None,
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    """Group already-sorted source records by a scalar built-in or persisted scan field."""
    field = _validate_field_spec(group_by, param_name="group_by")

    kind = _infer_field_kind(records, field, durable=durable, rt=rt)
    buckets: dict[str, tuple[Any, list[Mapping[str, Any]]]] = {}
    for src in records:
        val = resolve_source_field(src, field, durable=durable, rt=rt)
        if val is None or val == "":
            raw_key: Any = "(unset)"
        elif isinstance(val, bool):
            raw_key = "true" if val else "false"
        elif isinstance(val, float) and not math.isfinite(val):
            raw_key = "(unset)"
        elif isinstance(val, (int, float, str)):
            raw_key = val
        else:
            raw_key = json.dumps(val, sort_keys=True, ensure_ascii=False)
        label = "(unset)" if raw_key == "(unset)" else sanitize_md_inline(raw_key, max_len=100)
        if label not in buckets:
            buckets[label] = (raw_key, [])
        buckets[label][1].append(src)

    def _bucket_order(kv: tuple[str, tuple[Any, list[Mapping[str, Any]]]]) -> tuple[Any, ...]:
        label, (gk, items) = kv
        if kind == "number":
            if _is_number(gk):
                return (0, -gk, "")
            return (1, 0, label.casefold())
        is_unset = 1 if gk == "(unset)" else 0
        return (is_unset, -len(items), label.casefold())

    return [(label, items) for label, (_gk, items) in sorted(buckets.items(), key=_bucket_order)]


def compute_sources_breakdown(
    records: Sequence[Mapping[str, Any]],
    *,
    group_by: str = "",
    durable: Any = None,
    rt: Any = None,
) -> list[tuple[str, list[tuple[str, int]]]]:
    """Compute concise histograms across ``group_by`` and persisted scan ``fields`` present on ``records``."""
    if not records:
        return []
    # Track (display_name, lookup_name, explicit_fields_ns, is_group_by) so scan fields colliding with built-ins never shadow!
    candidates: list[tuple[str, str, bool, bool]] = []
    seen_specs: set[tuple[str, bool]] = set()
    gb = str(group_by or "").strip()
    if gb:
        gb_explicit = gb.startswith("fields.")
        gb_lookup = gb[len("fields.") :].strip() if gb_explicit else gb
        candidates.append((gb, gb_lookup, gb_explicit, True))
        seen_specs.add((gb_lookup, gb_explicit))
    for src in records:
        fmap = src.get("fields")
        if isinstance(fmap, Mapping):
            for k in fmap:
                if (k, True) in seen_specs:
                    continue
                if not gb_explicit if gb else False:
                    pass
                disp = f"fields.{k}" if k in BUILTIN_SOURCE_FIELDS else k
                if gb and disp == gb:
                    continue
                candidates.append((disp, k, True, False))
                seen_specs.add((k, True))

    out: list[tuple[str, list[tuple[str, int]]]] = []
    for display_name, lookup_name, explicit_ns, is_gb in candidates:
        counts: dict[str, tuple[Any, int]] = {}
        max_str_len = 0
        has_complex = False
        for src in records:
            val = resolve_source_field(
                src,
                lookup_name,
                durable=durable,
                rt=rt,
                explicit_fields_ns=explicit_ns,
            )
            if isinstance(val, (list, dict)):
                has_complex = True
                if not is_gb:
                    break
                raw_k: Any = json.dumps(val, sort_keys=True, ensure_ascii=False)
            elif val is None or val == "":
                raw_k = "(unset)"
            elif isinstance(val, bool):
                raw_k = "true" if val else "false"
            elif isinstance(val, float) and not math.isfinite(val):
                raw_k = "(unset)"
            else:
                raw_k = val
                if isinstance(val, str):
                    max_str_len = max(max_str_len, len(val))
            lbl = "(unset)" if raw_k == "(unset)" else sanitize_md_inline(raw_k, max_len=60)
            if lbl not in counts:
                counts[lbl] = (raw_k, 1)
            else:
                counts[lbl] = (counts[lbl][0], counts[lbl][1] + 1)
        if has_complex and not is_gb:
            continue
        if not counts or (len(counts) == 1 and "(unset)" in counts and not is_gb):
            continue
        if not is_gb:
            if len(counts) > 12:
                continue
            if max_str_len > 48:
                continue
            non_unset = {k for k in counts if k != "(unset)"}
            if non_unset and all(isinstance(counts[k][0], str) for k in non_unset) and len(non_unset) >= max(5, len(records) // 2):
                continue

        kind_field = f"fields.{lookup_name}" if explicit_ns else lookup_name
        kind = _infer_field_kind(records, kind_field, durable=durable, rt=rt)
        if kind == "number":
            ordered = [
                (lbl, cnt)
                for lbl, (rk, cnt) in sorted(
                    counts.items(),
                    key=lambda kv: (0, -kv[1][0], "") if _is_number(kv[1][0]) else (1, 0, kv[0].casefold()),
                )
            ]
        else:
            ordered = [
                (lbl, cnt)
                for lbl, (rk, cnt) in sorted(
                    counts.items(),
                    key=lambda kv: (1 if kv[1][0] == "(unset)" else 0, -kv[1][1], kv[0].casefold()),
                )
            ]
        out.append((display_name, ordered))
        if len(out) >= 5:
            break
    return out


__all__ = [
    "BUILTIN_SOURCE_FIELDS",
    "MAX_WHERE_LEN",
    "MAX_WHERE_NODES",
    "WherePredicate",
    "compile_where_expr",
    "compute_sources_breakdown",
    "group_source_records",
    "merge_source_fields",
    "parse_fields_arg",
    "resolve_source_field",
    "sanitize_field_value",
    "sanitize_md_inline",
    "sort_source_records",
    "validate_field_prefix",
]

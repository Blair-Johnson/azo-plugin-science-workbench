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
    "pinned": "boolean",
    "has_abstract": "boolean",
    "has_fulltext": "boolean",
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
    text = re.sub(r"[\r\n\t]+", " ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("`", "'").lstrip("#").strip()
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "(empty)"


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


def merge_source_fields(
    src: dict[str, Any],
    updates: Mapping[str, Any],
    *,
    prefix: str = "",
) -> bool:
    """Merge sanitized key/value annotations into ``src['fields']`` (None removes a key if already absent? No, stores None).

    Returns True if ``src['fields']`` changed.
    """
    existing = src.get("fields")
    fields_map: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    pref = str(prefix or "").strip()
    changed = not isinstance(existing, dict)
    for k, v in updates.items():
        raw_key = str(k).strip()
        if not raw_key or raw_key.startswith("_"):
            continue
        full_key = f"{pref}{raw_key}" if pref else raw_key
        clean_val = sanitize_field_value(v)
        if full_key not in fields_map or fields_map[full_key] != clean_val or type(fields_map[full_key]) is not type(clean_val):
            fields_map[full_key] = clean_val
            changed = True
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

    sid = str(src.get("id") or "")
    if name in ("source_id", "id"):
        return sid
    if name == "has_abstract":
        if str(src.get("abstract") or "").strip():
            return True
        if rt is not None and sid:
            return bool(str(rt.ref_texts.get(ref_abstract_buffer_id(sid), "") or "").strip())
        return False
    if name == "has_fulltext":
        if str(src.get("access_tier") or "") == "full_text":
            return True
        if rt is not None and sid:
            return bool(str(rt.ref_texts.get(ref_fulltext_buffer_id(sid), "") or "").strip())
        return False
    if name == "span_count":
        if durable is not None and sid:
            return sum(1 for sp in (durable.spans or {}).values() if sp.get("source_id") == sid)
        return 0
    if name in BUILTIN_SOURCE_FIELDS:
        return src.get(name)

    fields = src.get("fields")
    if isinstance(fields, Mapping):
        return fields.get(name)
    return None


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _safe_eq(lhs: Any, rhs: Any) -> bool:
    if lhs is None or rhs is None:
        return lhs is None and rhs is None
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return isinstance(lhs, bool) and isinstance(rhs, bool) and lhs is rhs
    if _is_number(lhs) and _is_number(rhs):
        return float(lhs) == float(rhs)
    if isinstance(lhs, str) and isinstance(rhs, str):
        return lhs == rhs
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        return len(lhs) == len(rhs) and all(_safe_eq(a, b) for a, b in zip(lhs, rhs))
    return type(lhs) is type(rhs) and lhs == rhs


def _safe_in(lhs: Any, rhs: Any) -> bool:
    if rhs is None:
        return False
    if isinstance(rhs, str):
        if not isinstance(lhs, str):
            return False
        return lhs.casefold() in rhs.casefold()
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
        a, b = float(lhs), float(rhs)
    elif isinstance(lhs, str) and isinstance(rhs, str):
        a, b = lhs.casefold(), rhs.casefold()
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
            for op in n.ops:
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
        return [_eval_node(e, src, durable, rt) for e in node.elts]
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
    if not field:
        raise ValueError("sort_by must specify a field name (e.g. '-relevance_score', '-citations', 'year').")
    if field.startswith("_") or (field.startswith("fields.") and field[len("fields.") :].startswith("_")):
        raise ValueError(f"Invalid sort_by field {field!r}.")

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
            if val is None or val == "" or isinstance(val, (list, dict)):
                primary = (1, 0)
            elif kind == "boolean":
                num = 1 if bool(val) else 0
                primary = (0, -num if descending else num)
            elif kind == "number":
                if _is_number(val):
                    num_f = float(val)
                    primary = (0, -num_f if descending else num_f)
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
    field = str(group_by or "").strip()
    if not field:
        return []
    if field.startswith("_") or (field.startswith("fields.") and field[len("fields.") :].startswith("_")):
        raise ValueError(f"Invalid group_by field {field!r}.")

    kind = _infer_field_kind(records, field, durable=durable, rt=rt)
    buckets: dict[Any, list[Mapping[str, Any]]] = {}
    for src in records:
        val = resolve_source_field(src, field, durable=durable, rt=rt)
        if val is None or val == "":
            gkey: Any = "(unset)"
        elif isinstance(val, bool):
            gkey = "true" if val else "false"
        elif isinstance(val, float) and not math.isfinite(val):
            gkey = "(unset)"
        elif isinstance(val, (int, float, str)):
            gkey = val
        else:
            gkey = json.dumps(val, sort_keys=True, ensure_ascii=False)
        buckets.setdefault(gkey, []).append(src)

    def _bucket_order(kv: tuple[Any, list[Mapping[str, Any]]]) -> tuple[Any, ...]:
        gk, items = kv
        if kind == "number":
            if _is_number(gk):
                return (0, -float(gk), "")
            return (1, 0.0, str(gk))
        is_unset = 1 if gk == "(unset)" else 0
        return (is_unset, -len(items), str(gk).casefold())

    return [
        (sanitize_md_inline(gk, max_len=100), items)
        for gk, items in sorted(buckets.items(), key=_bucket_order)
    ]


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
    candidate_fields: list[str] = []
    if group_by:
        candidate_fields.append(group_by)
    for src in records:
        fmap = src.get("fields")
        if isinstance(fmap, Mapping):
            for k in fmap:
                if k not in candidate_fields:
                    candidate_fields.append(k)

    out: list[tuple[str, list[tuple[str, int]]]] = []
    for field in candidate_fields:
        counts: dict[Any, int] = {}
        max_str_len = 0
        has_complex = False
        for src in records:
            val = resolve_source_field(src, field, durable=durable, rt=rt)
            if isinstance(val, (list, dict)):
                has_complex = True
                if field != group_by:
                    break
                key: Any = json.dumps(val, sort_keys=True, ensure_ascii=False)
            elif val is None or val == "":
                key = "(unset)"
            elif isinstance(val, bool):
                key = "true" if val else "false"
            elif isinstance(val, float) and not math.isfinite(val):
                key = "(unset)"
            else:
                key = val
                if isinstance(val, str):
                    max_str_len = max(max_str_len, len(val))
            counts[key] = counts.get(key, 0) + 1
        if has_complex and field != group_by:
            continue
        if not counts or (len(counts) == 1 and "(unset)" in counts and field != group_by):
            continue
        if field != group_by:
            if len(counts) > 12:
                continue
            if max_str_len > 48:
                continue
            # Avoid noisy free-text fields where nearly every row is unique
            non_unset = {k for k in counts if k != "(unset)"}
            if non_unset and all(isinstance(k, str) for k in non_unset) and len(non_unset) >= max(5, len(records) // 2):
                continue

        kind = _infer_field_kind(records, field, durable=durable, rt=rt)
        if kind == "number":
            ordered = [
                (sanitize_md_inline(k, max_len=60), c)
                for k, c in sorted(
                    counts.items(),
                    key=lambda kv: (0, -float(kv[0]), "") if _is_number(kv[0]) else (1, 0.0, str(kv[0])),
                )
            ]
        else:
            ordered = [
                (sanitize_md_inline(k, max_len=60), c)
                for k, c in sorted(
                    counts.items(),
                    key=lambda kv: (1 if kv[0] == "(unset)" else 0, -kv[1], str(kv[0]).casefold()),
                )
            ]
        out.append((field, ordered))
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
]

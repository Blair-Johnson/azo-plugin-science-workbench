"""User-facing YAML configuration for Science Workbench.

Stored via ``agent_zoo.durability.PluginStorage("science-workbench", config_format="yaml")``
at ``<state_root>/plugin-configs/science-workbench/config.yaml``.

On first load, a richly commented default ``config.yaml`` is materialized so users
can immediately point the harness at local OCR/PDF tools (e.g., ``marker_single``,
``pdftotext``), assign sub-agent profiles per role, and tune truncation/batch limits.
Existing user files are never overwritten.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_zoo.durability import PluginStorage, atomic_write_text, file_lock

CONFIG_PLUGIN_NAME = "science-workbench"

DEFAULT_OCR_COMMAND = "marker_single"
DEFAULT_PDF_TEXT_COMMAND = "pdftotext -layout"
DEFAULT_LOCAL_TOOLS_GUIDANCE = (
    "- For PDFs with clean embedded text layers, try `pdftotext -layout <input.pdf> <output.txt>` first.\n"
    "- For scanned PDFs, complex multi-column layouts, equations, or dense tables, use `marker_single <input.pdf> --output_dir <dir>` to produce clean Markdown.\n"
    "- Prefer official HTML, XML/JATS, or LaTeX source (e.g. arXiv HTML/e-print source, PubMed Central full text) over lossy extractions whenever publicly available."
)

DEFAULT_MAX_READER_INLINE_CHARS = 280_000
DEFAULT_MAX_INLINE_ANSWER_CHARS = 1_500
MAX_SAFE_INLINE_ANSWER_CHARS = 3_000
DEFAULT_MAX_BATCH_QUESTIONS = 12
DEFAULT_MAX_SPAN_CHARS = 16_000
DEFAULT_TOOL_PREVIEW_CHARS = 1500
DEFAULT_MAX_CONCURRENT_VERIFIERS = 4
DEFAULT_MAX_CONCURRENT_SCANNERS = 16
DEFAULT_MAX_SCAN_SOURCES = 200

DEFAULT_CONFIG_YAML = """\
# Science Workbench Configuration
# -------------------------------
# Edit this file (or use /config in AZO) to configure sub-agent profiles, local PDF/OCR tools, and limits.
# Changes take effect live via /config, or on session startup / /reload when edited on disk.

profiles:
  # Named Agent Zoo profile (from your main config.yaml) OR model key for each worker role.
  # Leave empty ("") to inherit the active session model.
  # Note: structural mode constraints are always preserved (e.g. science-reader has no grep/terminal).
  verifier: ""
  reader: ""
  interactive_reader: ""
  # Cheap/fast profile or model used exclusively by scan_abstracts (managed here or in /config).
  scanner: ""

databases:
  # Optional contact email sent in User-Agent / mailto for Crossref and OpenAlex polite pools.
  # OpenAlex API keys are never stored here — set OPENALEX_API_KEY in your environment if desired.
  contact_email: ""

local_tools:
  # Local PDF-to-Markdown OCR tool installed on this machine (e.g. marker_single, nougat, docling).
  ocr_command: "marker_single"
  # Fast text-layer PDF extractor (e.g. pdftotext -layout).
  pdf_text_command: "pdftotext -layout"
  # Additional machine-specific extraction guidance injected into science and verifier prompts.
  guidance: |
    - For PDFs with clean embedded text layers, try `pdftotext -layout <input.pdf> <output.txt>` first.
    - For scanned PDFs, complex multi-column layouts, equations, or dense tables, use `marker_single <input.pdf> --output_dir <dir>` to produce clean Markdown.
    - Prefer official HTML, XML/JATS, or LaTeX source (e.g. arXiv HTML/e-print source, PubMed Central full text) over lossy extractions whenever publicly available.

corpus:
  # Default persistence scope for new sessions ("session" keys corpora by project + session_id).
  # Use save_corpus / import_corpus (or /sources corpus) to carry a corpus into a fresh session.
  default_scope: "session"

limits:
  # Full reader answers are always persisted to a scratch buffer; answers up to this
  # size are also shown inline in the completion notice (0 = summary + buffer ID only,
  # hard-capped at 3000 chars to prevent interrupt truncation).
  max_inline_answer_chars: 1500
  # Maximum questions allowed in a single ask_source batch call.
  max_batch_questions: 12
  # Maximum characters captured by a single regex-anchored span citation.
  max_span_chars: 16000
  # Preview length cap for long abstracts in get_source (full text always in ref_src_XX_abstract).
  tool_preview_chars: 1500
  # Maximum concurrent science-verifier workers within a single root science session tree (0 = unlimited).
  max_concurrent_verifiers: 4
  # Maximum concurrent single-abstract LLM calls executed by scan_abstracts.
  max_concurrent_scanners: 16
  # Hard ceiling on the number of abstracts planned/scanned in a single scan_abstracts call.
  max_scan_sources: 200
"""


def _positive_int(raw: Any, default: int, *, minimum: int = 1) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, val)


@dataclass(frozen=True)
class ScienceProfilesConfig:
    verifier: str = ""
    reader: str = ""
    interactive_reader: str = ""
    scanner: str = ""


@dataclass(frozen=True)
class ScienceDatabasesConfig:
    contact_email: str = ""


@dataclass(frozen=True)
class ScienceLocalToolsConfig:
    ocr_command: str = DEFAULT_OCR_COMMAND
    pdf_text_command: str = DEFAULT_PDF_TEXT_COMMAND
    guidance: str = DEFAULT_LOCAL_TOOLS_GUIDANCE


@dataclass(frozen=True)
class ScienceCorpusConfig:
    default_scope: str = "session"


@dataclass(frozen=True)
class ScienceLimitsConfig:
    max_reader_inline_chars: int = DEFAULT_MAX_READER_INLINE_CHARS
    max_inline_answer_chars: int = DEFAULT_MAX_INLINE_ANSWER_CHARS
    max_batch_questions: int = DEFAULT_MAX_BATCH_QUESTIONS
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS
    tool_preview_chars: int = DEFAULT_TOOL_PREVIEW_CHARS
    max_concurrent_verifiers: int = DEFAULT_MAX_CONCURRENT_VERIFIERS
    max_concurrent_scanners: int = DEFAULT_MAX_CONCURRENT_SCANNERS
    max_scan_sources: int = DEFAULT_MAX_SCAN_SOURCES


@dataclass(frozen=True)
class ScienceWorkbenchConfig:
    """Validated user configuration for Science Workbench."""

    profiles: ScienceProfilesConfig = field(default_factory=ScienceProfilesConfig)
    databases: ScienceDatabasesConfig = field(default_factory=ScienceDatabasesConfig)
    local_tools: ScienceLocalToolsConfig = field(default_factory=ScienceLocalToolsConfig)
    corpus: ScienceCorpusConfig = field(default_factory=ScienceCorpusConfig)
    limits: ScienceLimitsConfig = field(default_factory=ScienceLimitsConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profiles": {
                "verifier": self.profiles.verifier,
                "reader": self.profiles.reader,
                "interactive_reader": self.profiles.interactive_reader,
                "scanner": self.profiles.scanner,
            },
            "databases": {
                "contact_email": self.databases.contact_email,
            },
            "local_tools": {
                "ocr_command": self.local_tools.ocr_command,
                "pdf_text_command": self.local_tools.pdf_text_command,
                "guidance": self.local_tools.guidance,
            },
            "corpus": {
                "default_scope": self.corpus.default_scope,
            },
            "limits": {
                "max_reader_inline_chars": self.limits.max_reader_inline_chars,
                "max_inline_answer_chars": self.limits.max_inline_answer_chars,
                "max_batch_questions": self.limits.max_batch_questions,
                "max_span_chars": self.limits.max_span_chars,
                "tool_preview_chars": self.limits.tool_preview_chars,
                "max_concurrent_verifiers": self.limits.max_concurrent_verifiers,
                "max_concurrent_scanners": self.limits.max_concurrent_scanners,
                "max_scan_sources": self.limits.max_scan_sources,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ScienceWorkbenchConfig:
        raw = data if isinstance(data, Mapping) else {}
        prof = raw.get("profiles") if isinstance(raw.get("profiles"), Mapping) else {}
        dbs = raw.get("databases") if isinstance(raw.get("databases"), Mapping) else {}
        tools = raw.get("local_tools") if isinstance(raw.get("local_tools"), Mapping) else {}
        corpus = raw.get("corpus") if isinstance(raw.get("corpus"), Mapping) else {}
        limits = raw.get("limits") if isinstance(raw.get("limits"), Mapping) else {}

        ocr_cmd = str(tools["ocr_command"]).strip() if "ocr_command" in tools and tools["ocr_command"] is not None else DEFAULT_OCR_COMMAND
        pdf_cmd = str(tools["pdf_text_command"]).strip() if "pdf_text_command" in tools and tools["pdf_text_command"] is not None else DEFAULT_PDF_TEXT_COMMAND
        guidance = str(tools["guidance"]).strip() if "guidance" in tools and tools["guidance"] is not None else DEFAULT_LOCAL_TOOLS_GUIDANCE

        scope = str(corpus.get("default_scope") or "session").strip().lower()
        if scope not in {"session", "project"}:
            scope = "session"

        return cls(
            profiles=ScienceProfilesConfig(
                verifier=str(prof.get("verifier") or "").strip(),
                reader=str(prof.get("reader") or "").strip(),
                interactive_reader=str(prof.get("interactive_reader") or "").strip(),
                scanner=str(prof.get("scanner") or "").strip(),
            ),
            databases=ScienceDatabasesConfig(
                contact_email=str(dbs.get("contact_email") or "").strip(),
            ),
            local_tools=ScienceLocalToolsConfig(
                ocr_command=ocr_cmd,
                pdf_text_command=pdf_cmd,
                guidance=guidance,
            ),
            corpus=ScienceCorpusConfig(default_scope=scope),
            limits=ScienceLimitsConfig(
                max_reader_inline_chars=_positive_int(
                    limits.get("max_reader_inline_chars"),
                    DEFAULT_MAX_READER_INLINE_CHARS,
                    minimum=16_000,
                ),
                max_inline_answer_chars=min(
                    _positive_int(
                        limits.get("max_inline_answer_chars"),
                        DEFAULT_MAX_INLINE_ANSWER_CHARS,
                        minimum=0,
                    ),
                    MAX_SAFE_INLINE_ANSWER_CHARS,
                ),
                max_batch_questions=_positive_int(
                    limits.get("max_batch_questions"),
                    DEFAULT_MAX_BATCH_QUESTIONS,
                    minimum=1,
                ),
                max_span_chars=_positive_int(
                    limits.get("max_span_chars"),
                    DEFAULT_MAX_SPAN_CHARS,
                    minimum=256,
                ),
                tool_preview_chars=_positive_int(
                    limits.get("tool_preview_chars"),
                    DEFAULT_TOOL_PREVIEW_CHARS,
                    minimum=120,
                ),
                max_concurrent_verifiers=_positive_int(
                    limits.get("max_concurrent_verifiers"),
                    DEFAULT_MAX_CONCURRENT_VERIFIERS,
                    minimum=0,
                ),
                max_concurrent_scanners=_positive_int(
                    limits.get("max_concurrent_scanners"),
                    DEFAULT_MAX_CONCURRENT_SCANNERS,
                    minimum=1,
                ),
                max_scan_sources=_positive_int(
                    limits.get("max_scan_sources"),
                    DEFAULT_MAX_SCAN_SOURCES,
                    minimum=1,
                ),
            ),
        )


def config_path_for(state_root: str | Path | None = None) -> Path:
    """Return canonical YAML config path for Science Workbench."""
    storage = PluginStorage(
        CONFIG_PLUGIN_NAME,
        state_root=state_root or None,
        config_format="yaml",
    )
    return storage.config.path


def materialize_and_load_config(
    state_root: str | Path | None = None,
) -> tuple[ScienceWorkbenchConfig, str, bool, str]:
    """Ensure default commented ``config.yaml`` exists and parse it safely.

    Returns ``(config, path_str, created, warning)``.
    """
    storage = PluginStorage(
        CONFIG_PLUGIN_NAME,
        state_root=state_root or None,
        config_format="yaml",
    )
    cfg_store = storage.config
    path = cfg_store.path
    created = False
    warning = ""

    with file_lock(cfg_store.lock_path):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, DEFAULT_CONFIG_YAML)
            created = True
        try:
            raw_text = path.read_text(encoding="utf-8")
            import yaml

            parsed = yaml.safe_load(raw_text) if raw_text.strip() else {}
            if parsed is None:
                parsed = {}
            if not isinstance(parsed, Mapping):
                warning = f"Science Workbench config at {path} is not a YAML mapping; using defaults."
                parsed = {}
            cfg = ScienceWorkbenchConfig.from_dict(parsed)
        except Exception as exc:
            warning = f"Failed to parse Science Workbench config at {path} ({exc}); using defaults."
            cfg = ScienceWorkbenchConfig()

    return cfg, str(path), created, warning


def save_config(
    cfg: ScienceWorkbenchConfig,
    state_root: str | Path | None = None,
) -> str:
    """Persist ``cfg`` atomically to ``config.yaml`` while preserving unrelated keys."""
    import yaml

    storage = PluginStorage(
        CONFIG_PLUGIN_NAME,
        state_root=state_root or None,
        config_format="yaml",
    )
    cfg_store = storage.config
    path = cfg_store.path

    with file_lock(cfg_store.lock_path):
        existing: dict[str, Any] = {}
        if path.exists():
            try:
                raw_text = path.read_text(encoding="utf-8")
                parsed = yaml.safe_load(raw_text) if raw_text.strip() else {}
                if isinstance(parsed, Mapping):
                    existing = dict(parsed)
            except Exception:
                existing = {}
        updated = cfg.to_dict()
        for section, values in updated.items():
            if isinstance(existing.get(section), Mapping) and isinstance(values, Mapping):
                merged = dict(existing[section])
                merged.update(values)
                existing[section] = merged
            else:
                existing[section] = values
        path.parent.mkdir(parents=True, exist_ok=True)
        dumped = yaml.safe_dump(existing, sort_keys=False, allow_unicode=True)
        atomic_write_text(path, dumped)

    return str(path)


def format_local_tools_guidance(
    cfg: ScienceWorkbenchConfig,
    *,
    config_path: str = "",
) -> str:
    """Format user-configured local PDF/OCR tools and guidance for model prompts."""
    lines = ["### Local PDF & Document Extraction Tools"]
    if cfg.local_tools.pdf_text_command:
        lines.append(f"- **PDF text extraction:** `{cfg.local_tools.pdf_text_command}`")
    if cfg.local_tools.ocr_command:
        lines.append(f"- **PDF OCR / Markdown conversion:** `{cfg.local_tools.ocr_command}`")
    if cfg.local_tools.guidance:
        lines.append(cfg.local_tools.guidance)
    if config_path:
        lines.append(f"- *(Configured in `{config_path}`)*")
    return "\n".join(lines)

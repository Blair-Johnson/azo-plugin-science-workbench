"""Native Agent Zoo ``/config`` settings provider for Science Workbench (strict Sans-I/O)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent_zoo.core.config_helpers import enabled_model_choices
from agent_zoo.core.profiles import enabled_profile_keys
from agent_zoo.features.settings import Setting, SettingProvider, SettingsContext

from science_workbench_lib.config import (
    MAX_SAFE_INLINE_ANSWER_CHARS,
    ScienceWorkbenchConfig,
)
from science_workbench_lib.corpus_driver import SaveScienceConfigRequest
from science_workbench_lib.state import workbench_config, workbench_runtime
from science_workbench_lib.tools import _state_root_str

_GROUP = "Science Workbench"


def _profile_and_model_choices(ctx: SettingsContext, current: str) -> tuple[str, ...]:
    saved = ctx.store.read() if ctx.store is not None else (ctx.config or {})
    seen: list[str] = [""]
    for candidate in (*enabled_profile_keys(saved), *enabled_model_choices(saved), current):
        val = str(candidate or "").strip()
        if val and val not in seen:
            seen.append(val)
    return tuple(seen)


def _apply_config_update(
    ctx: SettingsContext,
    updater: Any,
) -> None:
    rt = workbench_runtime(ctx.state)
    prev = workbench_config(ctx.state)
    nxt: ScienceWorkbenchConfig = updater(prev)
    rt.config = nxt
    rt.config_loaded = True

    def _rollback() -> None:
        rt.config = prev

    ctx.submit_persist_io(
        SaveScienceConfigRequest(
            state_root=_state_root_str(ctx.state),
            config=nxt.to_dict(),
        ),
        rollback=_rollback,
    )


def _set_max_concurrent_verifiers(ctx: SettingsContext, value: Any) -> None:
    cap = max(0, int(value))
    _apply_config_update(
        ctx,
        lambda old: replace(
            old,
            limits=replace(old.limits, max_concurrent_verifiers=cap),
        ),
    )
    if ctx.state is not None:
        from science_workbench_lib.workers import request_verifier_queue_drain

        request_verifier_queue_drain(ctx.state)


def _build_science_settings(ctx: SettingsContext) -> list[Setting]:
    cfg = workbench_config(ctx.state) if ctx.state is not None else ScienceWorkbenchConfig()
    return [
        Setting(
            key="science_workbench.profiles.verifier",
            label="Verifier profile / model",
            kind="choice",
            group=_GROUP,
            choices=_profile_and_model_choices(ctx, cfg.profiles.verifier),
            empty_label="Same as session model",
            help="Profile or model used by science-verifier workers for independent citation checks.",
            get=lambda c: workbench_config(c.state).profiles.verifier,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(old, profiles=replace(old.profiles, verifier=str(v or "").strip())),
            ),
        ),
        Setting(
            key="science_workbench.profiles.reader",
            label="Reader profile / model",
            kind="choice",
            group=_GROUP,
            choices=_profile_and_model_choices(ctx, cfg.profiles.reader),
            empty_label="Same as session model",
            help="Profile or model used by ask_source full-text science-reader workers.",
            get=lambda c: workbench_config(c.state).profiles.reader,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(old, profiles=replace(old.profiles, reader=str(v or "").strip())),
            ),
        ),
        Setting(
            key="science_workbench.profiles.interactive_reader",
            label="Interactive reader profile / model",
            kind="choice",
            group=_GROUP,
            choices=_profile_and_model_choices(ctx, cfg.profiles.interactive_reader),
            empty_label="Same as session model",
            help="Profile or model used when launching an interactive paper reader via [a] in the workbench.",
            get=lambda c: workbench_config(c.state).profiles.interactive_reader,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    profiles=replace(old.profiles, interactive_reader=str(v or "").strip()),
                ),
            ),
        ),
        Setting(
            key="science_workbench.profiles.scanner",
            label="Abstract scanner profile / model",
            kind="choice",
            group=_GROUP,
            choices=_profile_and_model_choices(ctx, cfg.profiles.scanner),
            empty_label="Same as session model",
            help="Cheap/fast profile or model used exclusively by scan_abstracts (never overridable by the agent).",
            get=lambda c: workbench_config(c.state).profiles.scanner,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    profiles=replace(old.profiles, scanner=str(v or "").strip()),
                ),
            ),
        ),
        Setting(
            key="science_workbench.databases.contact_email",
            label="Scholarly API polite-pool email",
            kind="text",
            group=_GROUP,
            help=(
                "Optional email sent in User-Agent for Crossref and OpenAlex polite pools. "
                "OpenAlex API keys are read exclusively from the OPENALEX_API_KEY environment variable."
            ),
            get=lambda c: workbench_config(c.state).databases.contact_email,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    databases=replace(old.databases, contact_email=str(v or "").strip()),
                ),
            ),
        ),
        Setting(
            key="science_workbench.local_tools.pdf_text_command",
            label="PDF text extractor command",
            kind="text",
            group=_GROUP,
            help="Fast text-layer PDF extractor command suggested to science/verifier agents (e.g. pdftotext -layout).",
            get=lambda c: workbench_config(c.state).local_tools.pdf_text_command,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    local_tools=replace(old.local_tools, pdf_text_command=str(v or "").strip()),
                ),
            ),
        ),
        Setting(
            key="science_workbench.local_tools.ocr_command",
            label="PDF OCR / Markdown command",
            kind="text",
            group=_GROUP,
            help="Local PDF-to-Markdown OCR tool suggested for scanned/math-heavy PDFs (e.g. marker_single).",
            get=lambda c: workbench_config(c.state).local_tools.ocr_command,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    local_tools=replace(old.local_tools, ocr_command=str(v or "").strip()),
                ),
            ),
        ),
        Setting(
            key="science_workbench.limits.max_inline_answer_chars",
            label="Max inline reader answer chars",
            kind="int",
            min=0,
            max=MAX_SAFE_INLINE_ANSWER_CHARS,
            zero_label="Summary + buffer ID only",
            group=_GROUP,
            help="Full reader answers are always saved to a scratch buffer; answers up to this size also appear inline.",
            get=lambda c: workbench_config(c.state).limits.max_inline_answer_chars,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    limits=replace(
                        old.limits,
                        max_inline_answer_chars=min(max(0, int(v)), MAX_SAFE_INLINE_ANSWER_CHARS),
                    ),
                ),
            ),
        ),
        Setting(
            key="science_workbench.limits.max_batch_questions",
            label="Max questions per ask_source batch",
            kind="int",
            min=1,
            max=64,
            group=_GROUP,
            help="Maximum number of questions batched into a single ask_source reader call.",
            get=lambda c: workbench_config(c.state).limits.max_batch_questions,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    limits=replace(old.limits, max_batch_questions=max(1, int(v))),
                ),
            ),
        ),
        Setting(
            key="science_workbench.limits.max_span_chars",
            label="Max span citation chars",
            kind="int",
            min=256,
            max=100_000,
            group=_GROUP,
            help="Maximum characters captured by a single regex-anchored span citation.",
            get=lambda c: workbench_config(c.state).limits.max_span_chars,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    limits=replace(old.limits, max_span_chars=max(256, int(v))),
                ),
            ),
        ),
        Setting(
            key="science_workbench.limits.max_concurrent_verifiers",
            label="Max concurrent verifiers",
            kind="int",
            min=0,
            max=64,
            zero_label="Unlimited",
            group=_GROUP,
            help=(
                "Maximum number of science-verifier workers running concurrently within a single "
                "root science session tree (extra submissions queue automatically; 0 = unlimited)."
            ),
            get=lambda c: workbench_config(c.state).limits.max_concurrent_verifiers,
            set=lambda c, v: _set_max_concurrent_verifiers(c, v),
        ),
        Setting(
            key="science_workbench.limits.max_concurrent_scanners",
            label="Max concurrent abstract scanners",
            kind="int",
            min=1,
            max=64,
            group=_GROUP,
            help="Maximum concurrent single-abstract LLM calls executed in parallel by scan_abstracts.",
            get=lambda c: workbench_config(c.state).limits.max_concurrent_scanners,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    limits=replace(old.limits, max_concurrent_scanners=max(1, min(64, int(v)))),
                ),
            ),
        ),
        Setting(
            key="science_workbench.limits.max_scan_sources",
            label="Max sources per scan_abstracts call",
            kind="int",
            min=1,
            max=2000,
            group=_GROUP,
            help="Hard ceiling on how many abstracts can be planned/scanned in a single scan_abstracts call.",
            get=lambda c: workbench_config(c.state).limits.max_scan_sources,
            set=lambda c, v: _apply_config_update(
                c,
                lambda old: replace(
                    old,
                    limits=replace(old.limits, max_scan_sources=max(1, min(2000, int(v)))),
                ),
            ),
        ),
    ]


def science_settings() -> list[SettingProvider]:
    """Return dynamic ``/config`` setting providers owned by Science Workbench."""
    return [SettingProvider("science_workbench", _build_science_settings)]


__all__ = ["science_settings"]

from __future__ import annotations

import asyncio
import copy
import re
import time
from collections.abc import AsyncGenerator, AsyncIterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import chain
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.proxy.guardrails.guardrail_hooks.local_presidio import (
    LocalPresidioGuardrailConfigModel,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs, LLMResponseTypes

from .config import LocalPresidioConfig
from .image_redactor import (
    OcrManager,
    add_ocr_table_person_spans,
    apply_image_redactions,
    enforce_non_text_policy,
    raise_blocked,
)
from .lexicons import (
    BASE_EXCLUDED_WORDS,
    HIGH_RISK_ENTITY_TYPES,
    IRREVERSIBLE_ENTITY_TYPES,
    load_public_persons,
)
from .model_replacer import OpenAICompatibleReplacementProvider, generate_model_replacements
from .models import (
    AnalyzerProtocol,
    GenderDetectorProtocol,
    ImageJob,
    ModelReplacementProviderProtocol,
    OcrBackendProtocol,
    OcrLine,
    ReplacementEdit,
    RestoreMap,
    TextSegment,
)
from .notices import (
    OPENCLAW_IMAGE_RESULT_PREFIX,
    apply_mandatory_request_protection,
    build_replacement_notice,
    clean_request_history,
    collect_text_segments,
    direct_user_notice_ranges,
    is_synthetic_user_message,
    latest_direct_user_index,
    message_text_values,
    notice_turn_key,
    notice_value_fingerprint,
    pick_notice_lang,
    range_is_within_any,
    redact_execution_secrets_in_messages,
    restore_map_preview,
)
from .recognizers import PiiDetector, catalog_metadata_ranges, overlaps_ranges
from .restorer import (
    append_notice_to_response,
    restore_response,
    restore_sensitive_text,
    restore_stream_chunk_with_state,
)
from .state_store import PresidioStateStore
from .surrogates import ConversationAnonymizer

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class _UnsetModelProvider(Enum):
    UNSET = "UNSET"


@dataclass(frozen=True, slots=True)
class LocalPresidioDependencies:
    analyzer: AnalyzerProtocol | None = None
    gender_detector: GenderDetectorProtocol | None = None
    model_replacement_provider: ModelReplacementProviderProtocol | None | _UnsetModelProvider = (
        _UnsetModelProvider.UNSET
    )
    ocr_backend: OcrBackendProtocol | None = None
    dual_cache: DualCache | None = None


def _ensure_bidirectional_hooks(
    event_hook: GuardrailEventHooks | Sequence[GuardrailEventHooks | str] | Mode | str | None,
) -> GuardrailEventHooks | list[GuardrailEventHooks] | Mode:  # mutable-ok: CustomGuardrail expects list
    if event_hook is None:
        return [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call, GuardrailEventHooks.logging_only]
    if isinstance(event_hook, Mode):
        return event_hook
    raw_items: Final = [event_hook] if isinstance(event_hook, (str, GuardrailEventHooks)) else list(event_hook)
    coerced: Final[list[GuardrailEventHooks]] = [  # mutable-ok: normalizes configured hook list
        item if isinstance(item, GuardrailEventHooks) else GuardrailEventHooks(item) for item in raw_items
    ]
    if GuardrailEventHooks.pre_call in coerced and GuardrailEventHooks.post_call not in coerced:
        coerced.append(GuardrailEventHooks.post_call)
    return coerced


def _segment_span_values(seg: TextSegment) -> tuple[str, ...]:
    return tuple(seg.text[start:end] for start, end, _, _ in seg.spans)


def _analyzed_span_values(
    item: tuple[str, str, tuple[tuple[int, int, str, float], ...]],
) -> tuple[str, ...]:
    txt, _, spans = item
    return tuple(txt[s:e] for s, e, _, _ in spans)


def _job_edit_count(job: ImageJob) -> int:
    return sum(len(reps) for _, reps in job.edits)


def _analyze_segments_sync(detector: PiiDetector, segments: Sequence[TextSegment]) -> tuple[int, int]:
    cache_hits = 0  # rebind-ok: counts segment cache hits
    char_len = 0  # rebind-ok: sums analyzed character length
    for seg in segments:
        lang, spans, hit = detector.detect_pii_spans(seg.text)
        seg.lang = lang
        seg.spans = spans
        cache_hits += 1 if hit else 0
        char_len += len(seg.text)
    return cache_hits, char_len


class LocalPresidioGuardrail(CustomGuardrail):
    use_native_lifecycle_hooks: ClassVar[bool] = True

    def __init__(
        self,
        guardrail_name: str = "local_presidio",
        event_hook: GuardrailEventHooks | Sequence[GuardrailEventHooks | str] | Mode | str | None = None,
        default_on: bool = True,
        config: LocalPresidioConfig | None = None,
        dependencies: LocalPresidioDependencies | None = None,
    ) -> None:
        resolved_hooks: Final = _ensure_bidirectional_hooks(event_hook)
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.__init__ accepts untyped **kwargs
            guardrail_name=guardrail_name,
            supported_event_hooks=[
                GuardrailEventHooks.pre_call,
                GuardrailEventHooks.post_call,
                GuardrailEventHooks.logging_only,
            ],
            event_hook=resolved_hooks,
            default_on=default_on,
        )
        deps: Final = dependencies or LocalPresidioDependencies()
        resolved_cfg: Final = config or LocalPresidioConfig.from_env()
        self._config: Final = resolved_cfg
        self._gender_detector: Final = deps.gender_detector
        self._public_persons: Final = load_public_persons(resolved_cfg.public_persons_path)
        self._detector: Final = PiiDetector(
            resolved_cfg,
            analyzer=deps.analyzer,
            gender_detector=deps.gender_detector,
        )
        self._ocr_manager: Final = OcrManager(resolved_cfg, backend=deps.ocr_backend)
        self._state_store: Final = PresidioStateStore(
            resolved_cfg,
            dual_cache=deps.dual_cache,
            gender_detector=deps.gender_detector,
        )
        raw_provider: Final = deps.model_replacement_provider
        self._model_provider: Final[ModelReplacementProviderProtocol | None] = (
            OpenAICompatibleReplacementProvider.from_config(resolved_cfg)
            if isinstance(raw_provider, _UnsetModelProvider)
            else raw_provider
        )

    @staticmethod
    def get_config_model() -> type[LocalPresidioGuardrailConfigModel]:
        return LocalPresidioGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: CustomGuardrail signature
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ]

    def _pii_replace_enabled(self, data: object) -> bool:
        mode: Final = self._config.pii_replace_enable
        if mode == "true":
            return True
        if mode == "false":
            return False
        if not is_str_keyed_dict(data):
            return False
        if not self.default_on:
            requested: Final = self.get_guardrail_from_metadata(  # pyright: ignore[reportUnknownMemberType]  # base method uses bare dict
                data
            )
            if self._guardrail_is_in_requested_guardrails(requested):
                return True
        metadata: Final = as_str_mapping(data.get("metadata"))
        if metadata is None:
            return False
        meta_key: Final = self._config.pii_replace_metadata_key
        if meta_key not in metadata:
            return False
        val: Final = metadata[meta_key]
        if val is True:
            return True
        return isinstance(val, str) and val.strip().lower() in {"true", "1", "yes"}

    def _tool_restore_authorized(self, data: object) -> bool:
        payload: Final = as_str_mapping(data)
        if payload is None:
            return True
        metadata: Final = as_str_mapping(payload.get("metadata"))
        if metadata is None:
            return True
        key: Final = self._config.tool_restore_metadata_key
        if key not in metadata:
            return True
        val: Final = metadata.get(key)
        if val is False:
            return False
        if isinstance(val, str):
            return val.strip().lower() not in {"false", "0", "no"}
        return True

    async def _build_anonymizer_for_request(
        self,
        session_key: str,
        analyze_segments: Sequence[TextSegment],
        blocked_values: frozenset[str],
    ) -> ConversationAnonymizer:
        cfg: Final = self._config
        excluded: Final = BASE_EXCLUDED_WORDS | cfg.extra_excluded_words
        if not session_key:
            ephemeral: Final = ConversationAnonymizer(
                blocked_values,
                hmac_key=cfg.scope_hash_key,
                excluded_words=excluded,
                gender_detector=self._gender_detector,
            )
            for seg in analyze_segments:
                ephemeral.register(seg.text, seg.spans, seg.lang)
            overrides, expected = await generate_model_replacements(
                self._model_provider,
                ephemeral,
                tuple(ephemeral.entity_map),
                cfg,
                self._gender_detector,
            )
            ephemeral.apply_model_replacements(overrides, expected)
            return ephemeral

        session_lock: Final = self._state_store.get_session_lock(session_key)
        async with session_lock:
            stable: Final = await self._state_store.get_or_create_session_anonymizer(session_key, blocked_values)
            prev_originals: Final = frozenset(stable.entity_map)
            for seg in analyze_segments:
                stable.register(seg.text, seg.spans, seg.lang)
            candidate: Final = stable.snapshot()
            new_origs: Final = tuple(orig for orig in candidate.entity_map if orig not in prev_originals)
            retry_origs: Final = tuple(
                orig
                for orig in candidate.entity_map
                if orig in candidate.model_retry_pending and orig not in prev_originals
            )
            s_overrides, s_expected = await generate_model_replacements(
                self._model_provider,
                candidate,
                (*new_origs, *retry_origs),
                cfg,
                self._gender_detector,
            )
            stable.apply_model_replacements(s_overrides, s_expected)
            if self._model_provider is not None:
                stable.record_model_attempt(s_expected, s_overrides, cfg.replace_model_max_attempts)
            await self._state_store.persist_session_anonymizer(session_key, stable)
            return stable.snapshot()

    def _populate_notice(
        self,
        restore_map: RestoreMap,
        anonymizer: ConversationAnonymizer,
        segments: Sequence[TextSegment],
        messages: Sequence[object],
        image_jobs: Sequence[ImageJob],
    ) -> tuple[str, dict[str, str]]:  # mutable-ok: builds shown original->fake mapping
        cfg: Final = self._config
        latest_user_idx: Final = latest_direct_user_index(messages)
        notice_users: Final[frozenset[int]] = frozenset({latest_user_idx}) if latest_user_idx >= 0 else frozenset()
        ocr_seg_ids: Final = frozenset(id(seg) for seg in segments if seg.setter is None)
        notice_ranges: Final = {
            id(seg): direct_user_notice_ranges(seg.text)
            for seg in segments
            if seg.msg_index in notice_users and id(seg) not in ocr_seg_ids
        }
        turn_pieces: Final[list[str]] = []  # mutable-ok: joins direct user turn text
        for seg in segments:
            for r_start, r_end in notice_ranges.get(id(seg), ()):
                turn_pieces.append(seg.text[r_start:r_end])
        turn_text: Final = "\n".join(turn_pieces)

        if cfg.show_replacements_scope == "all":
            return turn_text, dict(anonymizer.entity_map)

        shown: Final[dict[str, str]] = {}  # mutable-ok: preserves first-seen order of user-turn replacements
        for seg in segments:
            if seg.msg_index not in notice_users:
                continue
            seg_ranges = notice_ranges.get(id(seg), ())
            for start, end, fake_val in anonymizer.find_replacements(seg.text, seg.spans if seg.analyze else ()):
                if range_is_within_any(start, end, seg_ranges):
                    shown.setdefault(anonymizer.replacement_key(seg.text[start:end]), fake_val)

        _ = (restore_map, image_jobs)
        return turn_text, shown

    def _attach_tool_notice_entries(
        self,
        restore_map: RestoreMap,
        anonymizer: ConversationAnonymizer,
        segments: Sequence[TextSegment],
        messages: Sequence[object],
        image_jobs: Sequence[ImageJob],
    ) -> tuple[bytes, ...]:
        latest_user_idx: Final = latest_direct_user_index(messages)
        if latest_user_idx < 0:
            return ()
        ocr_seg_ids: Final = frozenset(id(seg) for seg in segments if seg.setter is None)
        tool_vals: Final[set[str]] = set()  # mutable-ok: collects tool-output PII originals
        for seg in segments:
            if seg.msg_index <= latest_user_idx or seg.role not in {"tool", "function"} or id(seg) in ocr_seg_ids:
                continue
            for start, end, fake_val in anonymizer.find_replacements(seg.text, seg.spans if seg.analyze else ()):
                orig = seg.text[start:end]
                if orig != fake_val:
                    tool_vals.add(anonymizer.replacement_key(orig))
        for job in image_jobs:
            if job.msg_index <= latest_user_idx or job.msg_index >= len(messages):
                continue
            msg = as_str_mapping(messages[job.msg_index])
            if msg is None:
                continue
            is_tool_img = msg.get("role") in {"tool", "function"} or (
                is_synthetic_user_message(msg)
                and any(v.lstrip().startswith(OPENCLAW_IMAGE_RESULT_PREFIX) for v in message_text_values(msg))
            )
            if is_tool_img:
                for line, reps in job.edits:
                    for start, end, fake_val in reps:
                        if line.text[start:end] != fake_val:
                            tool_vals.add(anonymizer.replacement_key(line.text[start:end]))
        _ = restore_map
        return tuple(notice_value_fingerprint(val, self._config.scope_hash_key) for val in tool_vals)

    async def _prepare_image_ocr(
        self,
        messages: Sequence[object],
        image_jobs: Sequence[ImageJob],
    ) -> tuple[tuple[tuple[ImageJob, OcrLine, TextSegment], ...], tuple[TextSegment, ...]]:
        if not image_jobs:
            return (), ()
        await self._ocr_manager.prepare_image_jobs(image_jobs)
        failed_images: Final = sum(
            1 for job in image_jobs if job.raw is None or not any(line.text.strip() for line in (job.lines or ()))
        )
        if failed_images:
            raise_blocked("PII safety validation failed: one or more images could not be decoded or inspected")

        image_segments: Final[list[tuple[ImageJob, OcrLine, TextSegment]]] = []  # mutable-ok: links OCR lines
        ocr_only_segments: Final[list[TextSegment]] = []  # mutable-ok: synthetic segments for OCR text lines
        for job in image_jobs:
            msg_map = as_str_mapping(messages[job.msg_index]) if job.msg_index < len(messages) else None
            role_str = str(msg_map.get("role") or "") if msg_map is not None else ""
            for line in job.lines or ():
                ocr_seg = TextSegment(role=role_str, text=line.text, setter=None, analyze=True, msg_index=job.msg_index)
                ocr_only_segments.append(ocr_seg)
                image_segments.append((job, line, ocr_seg))
        return tuple(image_segments), tuple(ocr_only_segments)

    @staticmethod
    def _canonicalize_session_history(base_segments: Sequence[TextSegment], session_rmap: Mapping[str, str]) -> None:
        if not session_rmap:
            return
        for seg in base_segments:
            if seg.role not in {"assistant", "tool", "function"}:
                continue
            canonical = restore_sensitive_text(
                seg.text, session_rmap, protected_ranges=catalog_metadata_ranges(seg.text)
            )
            if canonical != seg.text:
                seg.text = canonical
                if seg.setter is not None:
                    seg.setter(canonical)

    async def _apply_image_and_text_replacements(
        self,
        anonymizer: ConversationAnonymizer,
        all_segments: Sequence[TextSegment],
        image_jobs: Sequence[ImageJob],
        image_segments: Sequence[tuple[ImageJob, OcrLine, TextSegment]],
    ) -> int:
        for job in image_jobs:
            job_edits: list[tuple[OcrLine, tuple[ReplacementEdit, ...]]] = []  # mutable-ok: collects per-line edits
            for img_job, line, seg in image_segments:
                if img_job is not job:
                    continue
                reps = anonymizer.find_replacements(seg.text, seg.spans)
                if reps:
                    job_edits.append((line, reps))
            job.edits = tuple(job_edits)

        expected_img_regions: Final = sum(_job_edit_count(job) for job in image_jobs)
        actual_img_regions: Final = (
            await asyncio.to_thread(apply_image_redactions, image_jobs, self._config.image_font) if image_jobs else 0
        )
        if actual_img_regions != expected_img_regions:
            raise_blocked("PII safety validation failed: image redaction was incomplete")

        changed_segments = 0  # rebind-ok: counts rewritten text segments
        residual_high_risk: Final[list[str]] = []  # mutable-ok: tracks leaked high-risk entity types
        for seg in all_segments:
            if seg.setter is None:
                continue
            new_text = anonymizer.replace(seg.text, seg.spans if seg.analyze else ())
            if new_text != seg.text:
                seg.setter(new_text)
                changed_segments += 1
            meta_ranges: tuple[tuple[int, int], ...] | None = None
            for orig, ent_type in anonymizer.entity_types.items():
                if ent_type not in HIGH_RISK_ENTITY_TYPES or not orig or orig not in new_text:
                    continue
                if ent_type in IRREVERSIBLE_ENTITY_TYPES:
                    residual_high_risk.append(ent_type)
                    continue
                if meta_ranges is None:
                    meta_ranges = catalog_metadata_ranges(new_text)
                if any(
                    not overlaps_ranges(m.start(), m.end(), meta_ranges) for m in re.finditer(re.escape(orig), new_text)
                ):
                    residual_high_risk.append(ent_type)

        if residual_high_risk:
            raise_blocked("PII safety validation failed: high-risk source values remain in the outbound model payload")
        return changed_segments

    def _with_replacement_notice(
        self,
        base_map: RestoreMap,
        anonymizer: ConversationAnonymizer,
        all_segments: Sequence[TextSegment],
        messages: Sequence[object],
        image_jobs: Sequence[ImageJob],
        *,
        session_key: str,
        turn_key: str,
    ) -> RestoreMap:
        cfg: Final = self._config
        turn_text, shown = self._populate_notice(base_map, anonymizer, all_segments, messages, image_jobs)
        merged_fps: Final[frozenset[bytes]] = (
            self._state_store.merge_tool_notice_fingerprints(
                session_key,
                turn_key,
                frozenset(self._attach_tool_notice_entries(base_map, anonymizer, all_segments, messages, image_jobs)),
            )
            if cfg.show_replacements_scope != "all"
            else frozenset()
        )
        if merged_fps:
            for fake, orig in base_map.items():
                if notice_value_fingerprint(orig, cfg.scope_hash_key) in merged_fps:
                    shown.setdefault(orig, fake)
        notice_turn: Final = (session_key, turn_key, merged_fps) if turn_key and merged_fps else None
        notice_text: Final = build_replacement_notice(
            shown,
            pick_notice_lang(turn_text, cfg.notice_lang),
            original_mode=cfg.show_replacements_original,
            max_items=cfg.notice_max_items,
        )
        return RestoreMap(
            base_map,
            notice=notice_text,
            notice_turn=notice_turn,
            allow_tool_restore=base_map.allow_tool_restore,
        )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        cache: DualCache | None = None,
        data: dict[str, object] | None = None,  # mutable-ok: LiteLLM pre_call_hook contract mutates data dict
        call_type: CallTypesLiteral = "completion",
    ) -> Exception | str | dict[str, object] | None:  # mutable-ok: matches CustomLogger return signature
        _ = (cache, call_type)
        if data is None:
            return None
        if not self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base method uses untyped data
            data=data, event_type=GuardrailEventHooks.pre_call
        ):
            return data

        t_total_start: Final = time.perf_counter()
        messages: Final[Sequence[object]] = as_object_list(data.get("messages")) or ()

        if not self._pii_replace_enabled(data):
            redacted_mandatory: Final = apply_mandatory_request_protection(messages, self._config)
            self._state_store.drop_pending_restore_map(data)
            verbose_proxy_logger.info("[LocalPresidio Bypass] mandatory_secret_redactions=%d", redacted_mandatory)
            return data

        if not messages:
            return data

        cfg: Final = self._config
        is_context_summary: Final = clean_request_history(messages)
        redacted_secrets: Final = redact_execution_secrets_in_messages(messages, cfg)

        image_jobs: Final[list[ImageJob]] = []  # mutable-ok: populated by enforce_non_text_policy
        enforce_non_text_policy(messages, cfg, image_jobs)
        image_segments, ocr_only_segments = await self._prepare_image_ocr(messages, image_jobs)

        base_segments: Final = collect_text_segments(messages, cfg)
        session_key: Final = self._state_store.session_key(data, user_api_key_dict)
        self._canonicalize_session_history(base_segments, self._state_store.session_restore_map(session_key))

        show_turn_notice: Final = cfg.show_replacements and not is_context_summary
        latest_user_idx: Final = latest_direct_user_index(messages) if show_turn_notice else -1
        turn_key: Final = (
            notice_turn_key(data, messages, latest_user_idx)
            if show_turn_notice and bool(session_key) and cfg.show_replacements_scope != "all"
            else ""
        )
        pending_tool_notice: Final = self._state_store.check_pending_tool_notice(session_key, turn_key)

        all_segments: Final = (*base_segments, *ocr_only_segments)
        analyze_segments: Final = tuple(seg for seg in all_segments if seg.analyze and seg.text.strip())
        if not analyze_segments and not pending_tool_notice:
            return data

        cache_hits, char_len = await asyncio.to_thread(_analyze_segments_sync, self._detector, analyze_segments)
        for job in image_jobs:
            job_segs = tuple(seg for img_job, _, seg in image_segments if img_job is job)
            add_ocr_table_person_spans(job_segs, self._public_persons, cfg.extra_zh_person_excluded_words)

        blocked_vals: Final = frozenset(chain.from_iterable(_segment_span_values(seg) for seg in analyze_segments))
        if not blocked_vals and not pending_tool_notice:
            return data

        self._state_store.cleanup_stale_restore_maps()
        anonymizer: Final = await self._build_anonymizer_for_request(session_key, analyze_segments, blocked_vals)
        changed_segments: Final = await self._apply_image_and_text_replacements(
            anonymizer, all_segments, image_jobs, image_segments
        )

        base_restore_map: Final = RestoreMap(
            anonymizer.restore_map(),
            allow_tool_restore=self._tool_restore_authorized(data),
        )
        restore_map: Final = (
            self._with_replacement_notice(
                base_restore_map,
                anonymizer,
                all_segments,
                messages,
                image_jobs,
                session_key=session_key,
                turn_key=turn_key,
            )
            if show_turn_notice
            else base_restore_map
        )

        keys, stream_key = self._state_store.save_request_restore_map(
            data, restore_map, requested_stream=(data.get("stream") is True)
        )
        total_ms: Final = (time.perf_counter() - t_total_start) * 1000
        verbose_proxy_logger.info(
            "[LocalPresidio PreCall] keys=%s | stream_key=%s | segments=%d | changed=%d | cache_hits=%d | "
            "chars=%d | secrets=%d | map=%s | cost=%.2fms",
            keys,
            stream_key or "none",
            len(all_segments),
            changed_segments,
            cache_hits,
            char_len,
            redacted_secrets,
            restore_map_preview(restore_map),
            total_ms,
        )
        return data

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],  # mutable-ok: CustomLogger hook signature
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> object:
        _ = user_api_key_dict
        restore_map, _, _ = self._state_store.pop_client_restore_map(data)
        if not restore_map:
            return response
        restored: Final = restore_response(response, restore_map, "async_post_call_success_hook")
        append_notice_to_response(restored, restore_map, self._state_store.finish_tool_notice)
        return restored

    async def async_logging_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger hook signature
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger hook signature
        _ = call_type
        restore_map, _, _ = self._state_store.pop_logging_restore_map(kwargs)
        if restore_map:
            restored: Final = restore_response(result, restore_map, "async_logging_hook")
            return kwargs, restored
        return kwargs, result

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict[str, object],  # mutable-ok: CustomLogger hook signature
    ) -> AsyncGenerator[object, None]:
        _ = user_api_key_dict
        state, request_key = self._state_store.get_or_create_stream_state(request_data)
        if state is None:
            async for chunk in response:
                yield chunk
            return

        completed = False  # rebind-ok: tracks whether finish signal already cleared stream state
        try:
            async for chunk in response:
                restored_chunk, finished = restore_stream_chunk_with_state(
                    chunk, state, self._state_store.finish_tool_notice
                )
                if finished and not completed:
                    self._state_store.complete_stream_state(request_key)
                    completed = True
                yield restored_chunk
        finally:
            if not completed:
                self._state_store.complete_stream_state(request_key)

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],  # mutable-ok: CustomLogger hook signature
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        _ = (original_exception, user_api_key_dict, traceback_str)
        self._state_store.drop_pending_restore_map(request_data)
        return None

    def restore_streaming_model_response(self, response: object, request_data: object = None) -> object:
        state, request_key = self._state_store.get_or_create_stream_state(request_data)
        if state is None:
            return response
        restored_chunk, finished = restore_stream_chunk_with_state(
            response, state, self._state_store.finish_tool_notice
        )
        if finished:
            self._state_store.complete_stream_state(request_key)
        return restored_chunk

    def stream_restore_map_for_request(self, request_data: object) -> Mapping[str, str]:
        return self._state_store.stream_restore_map_for_request(request_data)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail signature
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        _ = logging_obj
        texts: Final = inputs.get("texts") or []
        if not texts:
            return inputs
        if input_type == "response":
            rmap, _, _ = self._state_store.pop_client_restore_map(request_data)
            if not rmap:
                return inputs
            restored_copy: Final = copy.copy(inputs)
            restored_copy["texts"] = [restore_sensitive_text(txt, rmap) for txt in texts]
            return restored_copy

        analyzed: Final[list[tuple[str, str, tuple[tuple[int, int, str, float], ...]]]] = (  # mutable-ok: local batch
            []
        )
        for txt in texts:
            cleaned_txt, _ = await asyncio.to_thread(self._redact_and_detect_single, txt)
            lang, spans, _ = await asyncio.to_thread(self._detector.detect_pii_spans, cleaned_txt)
            analyzed.append((cleaned_txt, lang, spans))

        blocked: Final = frozenset(chain.from_iterable(_analyzed_span_values(entry) for entry in analyzed))
        excluded: Final = BASE_EXCLUDED_WORDS | self._config.extra_excluded_words
        anonymizer: Final = ConversationAnonymizer(
            blocked,
            hmac_key=self._config.scope_hash_key,
            excluded_words=excluded,
            gender_detector=self._gender_detector,
        )
        for txt, lang, spans in analyzed:
            anonymizer.register(txt, spans, lang)
        self._state_store.save_request_restore_map(
            request_data, RestoreMap(anonymizer.restore_map()), requested_stream=False
        )
        rewritten_copy: Final = copy.copy(inputs)
        rewritten_copy["texts"] = [anonymizer.replace(txt, spans) for txt, _, spans in analyzed]
        return rewritten_copy

    def _redact_and_detect_single(self, text: str) -> tuple[str, int]:
        from .recognizers import redact_execution_secrets_text

        return redact_execution_secrets_text(text)

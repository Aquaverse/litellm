from __future__ import annotations

import asyncio
import copy
import re
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain
from operator import add
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
)
from litellm.litellm_core_utils.served_output_texts import (
    keep_provider_text_for_logging,
    keeps_provider_text_for_logging,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.gateway_placeholders import managed_privacy_applied
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.proxy.guardrails.guardrail_hooks.local_presidio import (
    LocalPresidioGuardrailConfigModel,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs, LLMResponseTypes

from . import vision_inputs
from .analysis_cache import AnalysisCache
from .attachment_vision import text_endpoint
from .config import LocalPresidioConfig, TextEndpoint
from .contact_checks import hide_check_results, requested_checks
from .detector_metrics import DetectorMetrics, collect_metrics, is_policy_block
from .dual_check import (
    DualCheckEngine,
    enforce_local_only_boundaries,
    ensure_credentials_isolated,
    verify_internal_context_or_raise,
)
from .errors import (
    AuditWriteFailure,
    L4IsolationFailure,
    PolicyRelaxationFailure,
    RecipientPolicyViolationError,
    RecipientPolicyViolationFailure,
    raise_guardrail_blocked,
)
from .image_comparison import comparison_for
from .image_redactor import (
    OcrManager,
    add_ocr_table_person_spans,
    apply_image_redactions,
    enforce_non_text_policy,
    is_text_part,
    raise_blocked,
)
from .input_sources import session_choices, without_ranges
from .lexicons import (
    BASE_EXCLUDED_WORDS,
    HIGH_RISK_ENTITY_TYPES,
    IRREVERSIBLE_ENTITY_TYPES,
    load_public_persons,
)
from .model_replacer import OpenAICompatibleReplacementProvider, generate_model_replacements
from .models import (
    AnalyzerProtocol,
    AuditSinkProtocol,
    DecisionState,
    GenderDetectorProtocol,
    GuardrailAuditRecord,
    ImageJob,
    ModelReplacementProviderProtocol,
    OcrBackendProtocol,
    OcrLine,
    PdfRendererProtocol,
    PrivacyNotice,
    PrivacyPolicyReceipt,
    ReplacementEdit,
    RestoreMap,
    SemanticClassifierProtocol,
    SpanTuple,
    TextSegment,
)
from .notices import (
    DESKTOP_FILE_RE,
    NoticeEntry,
    apply_mandatory_request_protection,
    clean_request_history,
    direct_user_notice_ranges,
    is_openclaw_request,
    latest_direct_user_index,
    message_input_ranges,
    message_text_values,
    range_is_within_any,
    structured_notice,
    turn_notice,
    user_replacements,
)
from .pdf_processor import enforce_multimodal_admission, finalize_pdf_jobs, prepare_pdf_jobs
from .protocol_adapter import (
    ProtocolPayloadView,
    compute_payload_version,
    extract_protocol_payload,
    redact_and_verify_l4_secrets,
    restore_payload_texts,
    scan_raw_leaves_for_secrets,
    snapshot_payload_texts,
)
from .recipient_policy import (
    DefaultMetadataAuditSink,
    DeploymentRecipientProfile,
    RequestPrivacyConstraints,
    evaluate_recipient_compliance,
    extract_privacy_constraints,
)
from .recognizers import (
    PiiDetector,
    RemotePresidioOnnxAnalyzer,
    catalog_metadata_ranges,
    find_execution_secrets,
    overlaps_ranges,
    remote_analysis_budget,
)
from .rejected_images import recover_expirations
from .reply_fields import ReplyFields, contact_fields, direct_mailbox_role
from .restorer import (
    TextRestorer,
    append_notice_to_response,
    attach_privacy_receipt,
    detach_response,
    plain_reply_chunks,
    restore_response,
    restrict_plain_reply,
)
from .state_store import InflightRequestSnapshot, PresidioStateStore
from .surrogates import ConversationAnonymizer, request_anonymizer
from .tiered_policy import (
    EffectiveRequestPolicy,
    PolicyAction,
    apply_segment_with_policy,
    detect_custom_category_spans,
    evaluate_policy_intersection,
    policy_defines_explicit_action,
    prepare_structured_records_if_aggregated,
    process_structured_records_in_payload,
    resolve_effective_action,
    tool_restore_authorized,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.utils import CallTypes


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
    semantic_classifier: SemanticClassifierProtocol | None = None
    audit_sink: AuditSinkProtocol | None = None
    pdf_renderer: PdfRendererProtocol | None = None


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


def _filter_spans_for_raw_allowlist(
    spans: Sequence[SpanTuple],
    allowed_raw: frozenset[str],
) -> tuple[SpanTuple, ...]:
    if not allowed_raw:
        return tuple(spans)
    return tuple(sp for sp in spans if sp[2] in IRREVERSIBLE_ENTITY_TYPES or sp[2] not in allowed_raw)


def _collect_entity_types(segments: Sequence[TextSegment]) -> frozenset[str]:
    types: Final[set[str]] = set()  # mutable-ok: gathers unique entity types across segments
    for seg in segments:
        for span in seg.spans:
            types.add(span[2])
    return frozenset(types)


def _pseudonymize_spans_for_segment(
    seg: TextSegment,
    policy: EffectiveRequestPolicy | None,
) -> tuple[SpanTuple, ...]:
    if policy is None or not policy.enabled:
        return seg.spans
    return tuple(
        sp
        for sp in seg.spans
        if resolve_effective_action(
            policy,
            category=sp[2],
            field_path=seg.field_path,
            text_context=seg.text,
        )
        == PolicyAction.PSEUDONYMIZE
    )


def _chat_question(data: Mapping[str, object]) -> str:
    """Only a direct user instruction can ask for contact checks, never a pasted file or tool result."""
    messages: Final = as_object_list(data.get("messages"))
    if not messages or data.get("n") not in (None, 1) or data.get("response_format"):
        return ""
    inputs: Final = message_input_ranges(messages, as_str_mapping(data.get("metadata")))
    index: Final = latest_direct_user_index(messages, input_ranges=inputs)
    if index < 0 or index != len(messages) - 1:
        return ""
    text: Final = "".join(message_text_values(messages[index]))
    explicit: Final = inputs.get(index)
    ranges: Final = explicit if explicit is not None else direct_user_notice_ranges(text)
    files: Final = tuple(m.span() for m in DESKTOP_FILE_RE.finditer(text)) if "<file " in text else ()
    return "\n".join(text[start:end] for start, end in without_ranges(ranges, files))


def _contact_aliases(engine: ConversationAnonymizer, hidden: frozenset[str]) -> ConversationAnonymizer:
    # A check must not alter aliases allocated to the session or a concurrent request.
    if not hidden:
        return engine
    return engine.snapshot(hidden_entities=frozenset(_CHECK_TYPES[kind] for kind in hidden))


_CHECK_TYPES: Final = {"PHONE": "PHONE_NUMBER", "EMAIL": "EMAIL_ADDRESS"}


def _check_fields(data: Mapping[str, object], hidden: frozenset[str]) -> ReplyFields | None:
    question: Final = _chat_question(data)
    fields: Final = contact_fields(question, hidden)
    if not fields or fields.quantity or not fields.phone_label:
        return fields
    messages: Final = as_object_list(data.get("messages"))
    if not messages or len(messages) < 3:
        return fields
    previous: Final = as_str_mapping(messages[-3])
    reply: Final = as_str_mapping(messages[-2])
    if not previous or previous.get("role") != "user":
        return fields
    if not reply or reply.get("role") != "assistant" or reply.get("tool_calls"):
        return fields
    facts: Final = previous.get("content")
    return fields.with_prior_count(facts) if isinstance(facts, str) else fields


def _check_reply(data: Mapping[str, object], hidden: frozenset[str]) -> Callable[[str], str] | None:
    fields: Final = _check_fields(data, hidden)
    if not hidden:
        return fields.validate if fields else None

    def apply(text: str) -> str:
        filtered: Final = hide_check_results(text, hidden)
        return fields.validate(filtered) if fields else filtered

    return apply


def _replace_single_segment(
    seg: TextSegment,
    anonymizer: ConversationAnonymizer,
    policy: EffectiveRequestPolicy | None,
    *,
    apply_map_to_other_roles: bool = True,
) -> tuple[str, tuple[str, ...]]:
    if not seg.analyze:
        return (anonymizer.replace(seg.text, ()), ()) if apply_map_to_other_roles else (seg.text, ())
    if policy is not None and policy.enabled:
        return apply_segment_with_policy(seg, anonymizer=anonymizer, policy=policy)
    return anonymizer.replace(seg.text, seg.spans), ()


def _store_receipt_in_metadata(
    data: dict[str, object],  # mutable-ok: sets receipt on request metadata
    receipt: PrivacyPolicyReceipt,
) -> None:
    meta: Final = data.get("metadata")
    if is_str_keyed_dict(meta):
        meta["_privacy_receipt"] = receipt.to_dict()
        return
    if meta is None:
        data["metadata"] = {"_privacy_receipt": receipt.to_dict()}  # rebind-ok: initializes metadata dict


def _populate_image_job_edits(
    anonymizer: ConversationAnonymizer,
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
    return sum(_job_edit_count(job) for job in image_jobs)


def _attachment_edits(
    messages: Sequence[object],
    notice_user: int,
    image_jobs: Sequence[ImageJob],
    pdf_segments: Sequence[TextSegment],
    visual: Sequence[vision_inputs.Job],
    page_edits: Mapping[str, tuple[ReplacementEdit, ...]] | None,
    anonymizer: ConversationAnonymizer,
) -> Iterator[tuple[str, tuple[ReplacementEdit, ...]]]:
    for job in image_jobs:
        if job.msg_index == notice_user:
            yield from ((line.text, edits) for line, edits in job.edits)
    prefix: Final = f"messages[{notice_user}].content["
    for seg in pdf_segments:
        if seg.field_path.startswith(prefix):
            yield seg.text, anonymizer.find_replacements(seg.text, seg.spans)
    if page_edits:
        content: Final = (as_str_mapping(messages[notice_user]) or {}).get("content")
        for visual_job in visual:
            if visual_job.carrier.parts is content:
                yield from ((seg.text, page_edits[seg.field_path]) for seg in visual_job.segments)


def _collect_high_risk_residuals(new_text: str, anonymizer: ConversationAnonymizer) -> tuple[str, ...]:
    residual_high_risk: Final[list[str]] = []  # mutable-ok: tracks leaked high-risk entity types
    meta_ranges: tuple[tuple[int, int], ...] | None = None  # rebind-ok: lazily computed on first candidate match
    for orig, ent_type in anonymizer.entity_types.items():
        if ent_type not in HIGH_RISK_ENTITY_TYPES or not orig or orig not in new_text:
            continue
        if ent_type in IRREVERSIBLE_ENTITY_TYPES:
            residual_high_risk.append(ent_type)
            continue
        if meta_ranges is None:
            meta_ranges = catalog_metadata_ranges(new_text)
        if any(not overlaps_ranges(m.start(), m.end(), meta_ranges) for m in re.finditer(re.escape(orig), new_text)):
            residual_high_risk.append(ent_type)
    return tuple(residual_high_risk)


def _text_message(item: object) -> bool:
    message: Final = as_str_mapping(item)
    if message is None or message.keys() - {"role", "content", "type"} or message.get("type") not in (None, "message"):
        return False
    content: Final = message.get("content")
    if isinstance(content, str):
        return True
    parts: Final = as_object_list(content)
    return bool(parts) and all(
        is_text_part(part) and (as_str_mapping(part) or {}).keys() <= {"type", "text"} for part in parts or ()
    )


def _can_log_protected_text(data: Mapping[str, object], view: ProtocolPayloadView) -> bool:
    from litellm.proxy.spend_tracking.spend_tracking_utils import should_store_prompts_and_responses_in_spend_logs

    metadata: Final = as_str_mapping(data.get(get_metadata_variable_name_from_kwargs(data))) or {}
    if not should_store_prompts_and_responses_in_spend_logs(metadata):
        return False
    if view.protocol not in {"chat", "anthropic_messages", "responses"} or not view.segments:
        return False
    if data.keys() & {"prompt", "instructions", "system", "extra_body", "requests", "input_file_jsonl", "jsonl"}:
        return False
    if not all(
        seg.analyze and seg.setter is not None and not DESKTOP_FILE_RE.search(seg.text) for seg in view.segments
    ):
        return False
    if snapshot_payload_texts(view.segments) != snapshot_payload_texts(view.all_segments):
        return False
    if "messages" in data and "input" in data:
        return False
    if view.protocol == "responses" and isinstance(data.get("input"), str):
        return True
    items: Final = as_object_list(data.get("input" if view.protocol == "responses" else "messages"))
    return bool(items) and all(_text_message(item) for item in items or ())


def _ensure_no_payload_logging_controls(data: dict[str, object]) -> None:  # mutable-ok: sets turn_off_message_logging
    data.pop("standard_callback_dynamic_params", None)
    data.pop("turn_off_message_logging", None)
    meta_key: Final = get_metadata_variable_name_from_kwargs(data)
    if meta_key == "litellm_metadata":
        user_meta: Final = data.get("metadata")
        if is_str_keyed_dict(user_meta):
            user_meta.pop("turn_off_message_logging", None)
    meta: Final = data.get(meta_key)
    if is_str_keyed_dict(meta):
        meta["turn_off_message_logging"] = True
    else:
        data[meta_key] = {"turn_off_message_logging": True}  # rebind-ok: initializes metadata dict with logging flag
    logging_obj: Final = data.get("litellm_logging_obj")
    dynamic_params: Final = getattr(logging_obj, "standard_callback_dynamic_params", None)
    if is_str_keyed_dict(dynamic_params):
        dynamic_params["turn_off_message_logging"] = True


def _ensure_no_retention_cache_controls(data: dict[str, object]) -> None:  # mutable-ok: sets cache no-store controls
    existing: Final = data.get("cache")
    if is_str_keyed_dict(existing):
        existing["no-cache"] = True
        existing["no-store"] = True
        return
    data["cache"] = {"no-cache": True, "no-store": True}  # rebind-ok: disables response caching


def _scrub_business_payload_dict(target: object) -> None:
    if not is_str_keyed_dict(target):
        return
    target.pop("served_output_texts", None)
    for field_name in ("messages", "input", "instructions", "prompt", "response"):
        if field_name in target:
            target[field_name] = "[REDACTED_BY_LOCAL_PRESIDIO]"  # rebind-ok: scrubs business text from log object


def _scrub_logging_payload(kwargs: dict[str, object]) -> None:  # mutable-ok: removes retained PII payloads from logs
    kwargs.pop("served_output_texts", None)
    _scrub_business_payload_dict(kwargs.get("model_call_details"))
    _scrub_business_payload_dict(kwargs.get("standard_logging_object"))
    litellm_params: Final = kwargs.get("litellm_params")
    if is_str_keyed_dict(litellm_params):
        _scrub_business_payload_dict(litellm_params.get("model_call_details"))
        litellm_params.pop("served_output_texts", None)


def scrub_rejection(data: object) -> None:
    if not is_str_keyed_dict(data):
        return
    _ensure_no_payload_logging_controls(data)
    logger: Final = data.get("litellm_logging_obj")
    details: Final = as_str_mapping(getattr(logger, "model_call_details", None)) or {}
    for bucket in (
        data,
        data.get("litellm_params"),
        getattr(logger, "litellm_params", None),
        details,
        details.get("litellm_params"),
    ):
        if not is_str_keyed_dict(bucket):
            continue
        request = bucket.get("proxy_server_request")
        if is_str_keyed_dict(request):
            request.pop("body", None)
        for key in (
            "messages",
            "input",
            "instructions",
            "prompt",
            "system",
            "tools",
            "files",
            "input_image",
            "input_file",
        ):
            bucket.pop(key, None)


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
        if resolved_cfg.attachment_vision:
            recover_expirations()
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
        self._local_analysis_cache: Final = DualCache(
            in_memory_cache=InMemoryCache(max_size_in_memory=resolved_cfg.analysis_cache_size)
        )
        self._shared_analysis_cache: Final = deps.dual_cache
        self._dual_check: Final = DualCheckEngine(resolved_cfg, self._detector, deps.semantic_classifier)
        local_cfg: Final = replace(resolved_cfg, remote_analyzer_url="", semantic_classifier_mode="local")
        system_detector: Final = (
            PiiDetector(local_cfg, gender_detector=deps.gender_detector)
            if resolved_cfg.remote_analyzer_url or isinstance(deps.analyzer, RemotePresidioOnnxAnalyzer)
            else self._detector
        )
        self._system_check: Final = DualCheckEngine(local_cfg, system_detector)
        self._audit_sink: Final[AuditSinkProtocol] = deps.audit_sink or DefaultMetadataAuditSink()
        self._pdf_renderer: Final[PdfRendererProtocol | None] = deps.pdf_renderer

    @property
    def managed_detector(self) -> PiiDetector:
        return self._detector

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

    async def _build_anonymizer_for_request(
        self,
        session_key: str,
        analyze_segments: Sequence[TextSegment],
        blocked_values: frozenset[str],
        *,
        no_retention: bool = False,
        policy: EffectiveRequestPolicy | None = None,
    ) -> ConversationAnonymizer:
        cfg: Final = self._config
        if no_retention or not session_key:
            ephemeral: Final = request_anonymizer(
                cfg,
                blocked_values,
                ((seg.text, _pseudonymize_spans_for_segment(seg, policy), seg.lang) for seg in analyze_segments),
                gender_detector=self._gender_detector,
            )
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
                stable.register(seg.text, _pseudonymize_spans_for_segment(seg, policy), seg.lang)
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

    @asynccontextmanager
    async def _request_aliases(
        self,
        raw_session_key: str,
        blocked_vals: frozenset[str],
        analyze_segments: Sequence[TextSegment],
        policy: EffectiveRequestPolicy,
        constraints: RequestPrivacyConstraints,
        *,
        visual: bool,
    ) -> AsyncGenerator[ConversationAnonymizer, None]:
        # A visual request must not publish any new aliases until its last page passes readback.
        cfg: Final = self._config
        staged: Final = bool(visual and raw_session_key)
        lock: Final = self._state_store.get_session_lock(raw_session_key) if staged else nullcontext()
        async with lock:
            if visual:
                base: Final = (
                    await self._state_store.get_or_create_session_anonymizer(raw_session_key, blocked_vals)
                    if staged
                    else ConversationAnonymizer(
                        blocked_vals, hmac_key=cfg.scope_hash_key, gender_detector=self._gender_detector
                    )
                )
                anonymizer = base.snapshot(visual=True)  # rebind-ok: independent candidate until all pages pass
                for segment in analyze_segments:
                    anonymizer.register(segment.text, _pseudonymize_spans_for_segment(segment, policy), segment.lang)
            else:
                anonymizer = await self._build_anonymizer_for_request(  # rebind-ok: existing text session flow
                    raw_session_key,
                    analyze_segments,
                    blocked_vals,
                    no_retention=constraints.no_retention,
                    policy=policy,
                )
            yield anonymizer
            if staged:
                await self._state_store.persist_session_anonymizer(raw_session_key, anonymizer)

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
        restorer: Final = TextRestorer(session_rmap)
        for seg in base_segments:
            if seg.role not in {"assistant", "tool", "function"}:
                continue
            canonical = restorer.restore(seg.text, protected_ranges=catalog_metadata_ranges(seg.text))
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
        *,
        policy: EffectiveRequestPolicy | None = None,
    ) -> tuple[int, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        written: Final[list[str]] = []  # mutable-ok: only keep references to rewritten values
        expected_img_regions: Final = _populate_image_job_edits(anonymizer, image_jobs, image_segments)
        actual_img_regions: Final = (
            await asyncio.to_thread(apply_image_redactions, image_jobs, self._config.image_font) if image_jobs else 0
        )
        if actual_img_regions != expected_img_regions:
            raise_blocked("PII safety validation failed: image redaction was incomplete")

        changed_segments = 0  # rebind-ok: counts rewritten text segments
        seg_actions: Final[list[str]] = []  # mutable-ok: tracks policy actions across segments
        seg_paths: Final[list[str]] = []  # mutable-ok: tracks modified field paths across segments
        residual_high_risk: Final[list[str]] = []  # mutable-ok: tracks leaked high-risk entity types
        for seg in all_segments:
            if seg.setter is None and not (policy is not None and policy.enabled):
                continue
            new_text, used_actions = _replace_single_segment(
                seg,
                anonymizer,
                policy,
                apply_map_to_other_roles=self._config.apply_map_to_other_roles,
            )
            if used_actions:
                seg_actions.extend(used_actions)
                seg_paths.append(seg.field_path or seg.role)
            if seg.setter is not None and new_text != seg.text:
                seg.setter(new_text)
                written.append(new_text)
                changed_segments += 1
            residual_high_risk.extend(_collect_high_risk_residuals(new_text, anonymizer))

        if residual_high_risk:
            raise_blocked("PII safety validation failed: high-risk source values remain in the outbound model payload")
        return changed_segments, tuple(dict.fromkeys(seg_actions)), tuple(dict.fromkeys(seg_paths)), tuple(written)

    def _replacement_notice(
        self,
        anonymizer: ConversationAnonymizer,
        segments: Sequence[TextSegment],
        attachments: Iterator[tuple[str, tuple[ReplacementEdit, ...]]],
        user_index: int,
        requested: bool,
        restore: Mapping[str, str],
    ) -> tuple[str, PrivacyNotice | None]:
        if user_index < 0:
            return "", None

        def body_segments() -> Iterator[tuple[str, tuple[ReplacementEdit, ...]]]:
            for seg in segments:
                if seg.role != "user" or seg.msg_index != user_index or seg.setter is None:
                    continue
                if seg.analyze or self._config.apply_map_to_other_roles:
                    yield seg.text, anonymizer.find_replacements(seg.text, seg.spans if seg.analyze else ())

        if not requested:
            turn_text, shown = user_replacements(body_segments(), anonymizer)
            return turn_notice(self._config, turn_text, shown), None

        def entries() -> Iterator[NoticeEntry]:
            for text, edits in body_segments():
                ranges = direct_user_notice_ranges(text)
                files = tuple(block.span() for block in DESKTOP_FILE_RE.finditer(text))
                for start, end, alias in edits:
                    if alias not in restore or not range_is_within_any(start, end, ranges):
                        continue
                    raw = anonymizer.replacement_key(text[start:end])
                    yield NoticeEntry(
                        "attachment" if range_is_within_any(start, end, files) else "body",
                        raw,
                        alias,
                        anonymizer.entity_types.get(raw, "PII"),
                    )
            for text, changes in attachments:
                for start, end, alias in changes:
                    if alias in restore:
                        raw = anonymizer.replacement_key(text[start:end])
                        yield NoticeEntry("attachment", raw, alias, anonymizer.entity_types.get(raw, "PII"))

        return "", structured_notice(self._config, entries())

    async def _write_audit_or_fail(self, record: GuardrailAuditRecord, data: object) -> None:
        try:
            await self._audit_sink.write_pre_call_audit(record)
        except (OSError, RuntimeError, ValueError, TypeError, TimeoutError) as exc:
            if self._config.audit_fail_closed:
                self._state_store.drop_pending_restore_map(data)
                raise_guardrail_blocked(AuditWriteFailure(str(exc)))
            verbose_proxy_logger.warning("[LocalPresidio Audit Warning] failed=%s", exc)

    def _merge_profile_with_cache(self, source: Mapping[str, object]) -> DeploymentRecipientProfile:
        profile: Final = DeploymentRecipientProfile.from_deployment_or_kwargs(source)
        cached: Final = self._state_store.lookup_deployment_profile(profile.deployment_id)
        if cached is None:
            return profile
        return DeploymentRecipientProfile(
            deployment_id=profile.deployment_id,
            recipient_id=cached.recipient_id or profile.recipient_id,
            region=cached.region or profile.region,
            privacy_authorized=(
                cached.privacy_authorized if cached.privacy_authorized is not None else profile.privacy_authorized
            ),
            no_retention=cached.no_retention or profile.no_retention,
            is_local=cached.is_local or profile.is_local,
            allowed_raw_entities=cached.allowed_raw_entities,
            disallowed_entity_types=cached.disallowed_entity_types | profile.disallowed_entity_types,
        )

    def filters_deployments_for(self, request_kwargs: Mapping[str, object]) -> bool:
        if self._pii_replace_enabled(request_kwargs):
            return True
        return extract_privacy_constraints(request_kwargs, self._config).has_recipient_constraints()

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],  # mutable-ok: Router deployment filter callback contract
        messages: object,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: Router deployment filter callback contract
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:  # mutable-ok: Router deployment filter return signature
        _ = (model, messages, parent_otel_span)
        req_map: Final[Mapping[str, object]] = request_kwargs or {}
        if not self.filters_deployments_for(req_map):
            return healthy_deployments

        snap: Final = self._state_store.get_inflight_snapshot(req_map)
        constraints: Final = (
            snap.constraints if snap is not None else extract_privacy_constraints(req_map, self._config)
        )
        detected_types: Final[frozenset[str]] = snap.detected_entity_types if snap is not None else frozenset()

        compliant: Final[list[dict[str, object]]] = []  # mutable-ok: filtered Router deployments
        reasons: Final[list[str]] = []  # mutable-ok: tracks rejection reasons for fail-closed error
        for dep in healthy_deployments:
            profile = DeploymentRecipientProfile.from_deployment_or_kwargs(dep)
            self._state_store.cache_deployment_profile(profile)
            reason = evaluate_recipient_compliance(profile, constraints, detected_types)
            if reason is None:
                compliant.append(dep)
            else:
                reasons.append(reason)

        if not compliant:
            summary: Final = "; ".join(reasons[:3]) or "No deployment satisfies request privacy constraints"
            raise RecipientPolicyViolationError(summary)
        return compliant

    async def _retransform_for_deployment(
        self,
        kwargs: dict[str, object],  # mutable-ok: re-transforms outbound deployment kwargs from post-L4 snapshot
        snap: InflightRequestSnapshot,
        profile: DeploymentRecipientProfile,
        call_type: str | None,
    ) -> None:
        raw_intersection: Final = (
            (snap.constraints.allowed_raw_entities & profile.allowed_raw_entities)
            if snap.constraints.allowed_raw_entities
            else profile.allowed_raw_entities
        )
        effective_raw: Final = (
            frozenset(ent for ent in raw_intersection if not policy_defines_explicit_action(snap.effective_policy, ent))
            if snap.effective_policy is not None and snap.effective_policy.enabled
            else raw_intersection
        )
        effective_no_retention: Final = snap.constraints.no_retention or profile.no_retention
        if effective_raw == snap.applied_allowed_raw_entities and effective_no_retention == snap.applied_no_retention:
            return

        if snap.verified_pages:
            raise HTTPException(403, "attachment_policy_changed")
        for payload_key in (
            "messages",
            "input",
            "instructions",
            "system",
            "prompt",
            "suffix",
            "requests",
            "extra_body",
        ):
            if payload_key in kwargs and kwargs[payload_key] is not None:
                kwargs[payload_key] = copy.deepcopy(kwargs[payload_key])  # rebind-ok: isolates deployment copy

        view: Final = extract_protocol_payload(kwargs, self._config, call_type=call_type)
        restore_payload_texts(view.segments, snap.post_l4_texts)
        raw: Final = effective_raw.difference(_CHECK_TYPES[kind] for kind in snap.hidden_checks)
        for seg, orig_spans in zip(view.segments, snap.detected_spans_per_segment, strict=False):
            seg.spans = _filter_spans_for_raw_allowlist(orig_spans, raw)

        blocked_vals: Final = frozenset(chain.from_iterable(_segment_span_values(seg) for seg in view.segments))
        engine: Final = await self._build_anonymizer_for_request(
            "" if effective_no_retention else snap.session_key,
            tuple(seg for seg in view.segments if seg.analyze),
            blocked_vals,
            no_retention=effective_no_retention,
            policy=snap.effective_policy,
        )
        anonymizer: Final = _contact_aliases(engine, snap.hidden_checks)
        for seg in view.segments:
            if seg.setter is None:
                continue
            new_text, _ = _replace_single_segment(
                seg,
                anonymizer,
                snap.effective_policy,
                apply_map_to_other_roles=self._config.apply_map_to_other_roles,
            )
            if new_text != seg.text:
                seg.setter(new_text)

        if scan_raw_leaves_for_secrets(kwargs):
            raise_guardrail_blocked(RecipientPolicyViolationFailure("Execution secret leaked during re-transformation"))

        allow_ui: Final = snap.effective_policy.allow_ui_restore if snap.effective_policy is not None else True
        updated_map: Final = RestoreMap(
            anonymizer.restore_map(),
            reply_filter=_check_reply(kwargs, snap.hidden_checks) if snap.hidden_checks else None,
            allow_tool_restore=snap.allow_tool_restore,
            allow_ui_restore=allow_ui,
            receipt=snap.policy_receipt,
        )
        self._state_store.save_request_restore_map(kwargs, updated_map, requested_stream=(kwargs.get("stream") is True))
        updated_snap: Final = InflightRequestSnapshot(
            protocol=snap.protocol,
            post_l4_texts=snap.post_l4_texts,
            detected_spans_per_segment=snap.detected_spans_per_segment,
            detected_entity_types=snap.detected_entity_types,
            applied_allowed_raw_entities=effective_raw,
            applied_no_retention=effective_no_retention,
            session_key=snap.session_key,
            rule_span_count=snap.rule_span_count,
            semantic_span_count=snap.semantic_span_count,
            payload_version=snap.payload_version,
            constraints=snap.constraints,
            blocked_values=blocked_vals,
            allow_tool_restore=snap.allow_tool_restore,
            created_at=snap.created_at,
            effective_policy=snap.effective_policy,
            policy_receipt=snap.policy_receipt,
            hidden_checks=snap.hidden_checks,
        )
        self._state_store.save_inflight_snapshot(kwargs, updated_snap)

    async def async_pre_call_deployment_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger pre-deployment hook mutates outbound kwargs
        call_type: CallTypes | None,
    ) -> dict[str, object] | None:  # mutable-ok: CustomLogger pre-deployment hook return signature
        if not self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base method uses untyped data
            data=kwargs, event_type=GuardrailEventHooks.pre_call
        ):
            return None

        cfg: Final = self._config
        verify_internal_context_or_raise(kwargs, cfg)
        snap: Final = self._state_store.get_inflight_snapshot(kwargs)
        constraints: Final = snap.constraints if snap is not None else extract_privacy_constraints(kwargs, cfg)
        enforce_local_only_boundaries(
            kwargs,
            cfg,
            local_only=constraints.local_only,
            has_external_model_provider=(self._model_provider is not None),
        )
        profile: Final = self._merge_profile_with_cache(kwargs)
        if profile.no_retention or profile.allowed_raw_entities:
            _ensure_no_payload_logging_controls(kwargs)
        evaluate_policy_intersection(kwargs, cfg, recipient_id=profile.recipient_id)
        if snap is not None and snap.effective_policy is not None:
            norm_recipient: Final = profile.recipient_id.strip().lower()
            if norm_recipient and norm_recipient in snap.effective_policy.tenant.forbidden_recipients:
                raise_guardrail_blocked(
                    PolicyRelaxationFailure(
                        f"Recipient '{profile.recipient_id}' is forbidden by tenant baseline",
                        policy_version=snap.effective_policy.policy_version,
                    )
                )
        detected_types: Final[frozenset[str]] = snap.detected_entity_types if snap is not None else frozenset()
        if snap is not None or constraints.has_recipient_constraints() or profile.privacy_authorized is False:
            violation: Final = evaluate_recipient_compliance(profile, constraints, detected_types)
            if violation is not None:
                raise_guardrail_blocked(RecipientPolicyViolationFailure(violation))

        if snap is None:
            return kwargs

        call_str: Final = str(call_type) if call_type is not None else None
        await self._retransform_for_deployment(kwargs, snap, profile, call_str)
        refreshed_snap: Final = self._state_store.get_inflight_snapshot(kwargs) or snap
        req_id: Final = self._state_store.stream_request_key(
            kwargs, create=False
        ) or self._state_store.metadata_restore_key(kwargs, create=False)
        audit_rec: Final = GuardrailAuditRecord(
            request_id=req_id,
            protocol=refreshed_snap.protocol,
            payload_version=refreshed_snap.payload_version,
            session_scope_hash="" if refreshed_snap.applied_no_retention else refreshed_snap.session_key,
            recipient_id=profile.recipient_id,
            region=profile.region,
            no_retention=refreshed_snap.applied_no_retention,
            local_only=constraints.local_only,
            rule_span_count=refreshed_snap.rule_span_count,
            semantic_span_count=refreshed_snap.semantic_span_count,
            decision="allow_deployment",
            created_at=time.time(),
        )
        await self._write_audit_or_fail(audit_rec, kwargs)
        return kwargs

    def _merge_policy_constraints(
        self,
        data: Mapping[str, object],
        policy: EffectiveRequestPolicy,
    ) -> RequestPrivacyConstraints:
        base: Final = extract_privacy_constraints(data, self._config)
        return replace(
            base,
            local_only=base.local_only or policy.local_only,
            no_retention=base.no_retention or policy.no_retention,
        )

    def _analysis_history(
        self,
        data: Mapping[str, object],
        auth: UserAPIKeyAuth | None,
        cache: DualCache | None,
        constraints: RequestPrivacyConstraints,
        join_scope: str,
    ) -> AnalysisCache | None:
        cfg: Final = self._config
        if constraints.no_retention or cfg.session_map_ttl_seconds <= 0:
            return None
        scope: Final = self._state_store.session_key(data, auth, for_analysis=True)
        if not scope and auth is not None:
            return None
        shared: Final = (cache or self._shared_analysis_cache) if scope and not constraints.local_only else None
        return AnalysisCache(shared or self._local_analysis_cache, cfg, scope, join_scope=join_scope if auth else "")

    async def _inspect_inputs(
        self,
        pending: vision_inputs.PreparedInputs | None,
        dialogue: tuple[TextSegment, ...],
        payload_version: str,
        is_internal_call: bool,
        history: AnalysisCache | None,
        endpoint: TextEndpoint | None,
    ) -> tuple[tuple[vision_inputs.Job, ...], tuple[int, int, int, int]]:
        async def inspect_dialogue() -> tuple[int, int, int, int]:
            if not dialogue:
                return (0, 0, 0, 0)
            return await self._dual_check.inspect_segments(
                segments=dialogue,
                payload_version=payload_version,
                is_internal_call=is_internal_call,
                history=history,
                endpoint=endpoint,
            )

        overlap: Final = bool(dialogue and endpoint)
        if pending and pending.batch.cfg.concurrency > 1 and overlap:
            # Join both before propagating failures. Neither branch publishes aliases.
            jobs, counts = await asyncio.gather(
                asyncio.to_thread(pending.jobs), inspect_dialogue(), return_exceptions=True
            )
            if isinstance(jobs, BaseException):
                raise jobs
            if isinstance(counts, BaseException):
                raise counts
            return jobs, counts
        visual: Final = await asyncio.to_thread(pending.jobs) if pending else ()
        return visual, await inspect_dialogue()

    async def _collect_image_segments(
        self,
        messages: Sequence[object],
        skip_part_ids: AbstractSet[int],
        *,
        scan_images: bool,
    ) -> tuple[tuple[ImageJob, ...], Sequence[tuple[ImageJob, OcrLine, TextSegment]], tuple[TextSegment, ...]]:
        image_jobs: Final[list[ImageJob]] = []  # mutable-ok: populated by enforce_non_text_policy
        if messages:
            enforce_non_text_policy(
                messages, self._config, image_jobs, skip_part_ids=skip_part_ids, scan_images=scan_images
            )
        image_segments, ocr_only_segments = await self._prepare_image_ocr(messages, image_jobs)
        return tuple(image_jobs), image_segments, ocr_only_segments

    def _merge_custom_and_check_disallowed(
        self,
        all_segments: Sequence[TextSegment],
        view_segments: Sequence[TextSegment],
        policy: EffectiveRequestPolicy,
        constraints: RequestPrivacyConstraints,
        pages: Sequence[TextSegment] = (),
    ) -> tuple[tuple[tuple[SpanTuple, ...], ...], frozenset[str], frozenset[str]]:
        if policy.enabled:
            for seg in all_segments:
                if seg.analyze and seg.text.strip():
                    extra = detect_custom_category_spans(seg.text, policy)
                    seg.spans = (*seg.spans, *extra)
        detected_spans_per_seg: Final = tuple(seg.spans for seg in view_segments)
        detected_entity_types: Final = _collect_entity_types(all_segments)
        disallowed_hits: Final = detected_entity_types & constraints.disallowed_entity_types
        if disallowed_hits:
            joined_disallowed: Final = ",".join(sorted(disallowed_hits))
            raise_guardrail_blocked(
                RecipientPolicyViolationFailure(f"Detected disallowed PII entities: {joined_disallowed}")
            )
        effective_allowed_raw: Final = (
            frozenset(
                ent for ent in constraints.allowed_raw_entities if not policy_defines_explicit_action(policy, ent)
            )
            if policy.enabled
            else constraints.allowed_raw_entities
        )
        if effective_allowed_raw:
            for seg in chain(view_segments, pages):
                seg.spans = _filter_spans_for_raw_allowlist(seg.spans, effective_allowed_raw)
        return detected_spans_per_seg, detected_entity_types, effective_allowed_raw

    def _build_policy_receipt(
        self,
        *,
        policy: EffectiveRequestPolicy,
        actions_groups: Sequence[tuple[str, ...]],
        paths_groups: Sequence[tuple[str, ...]],
        changed_segments: int,
        redacted_secrets: int,
        agg_changed: bool,
        pdf_paths: tuple[str, ...],
        has_redacted_images: bool,
        allow_tool_restore: bool,
    ) -> PrivacyPolicyReceipt | None:
        if not (policy.enabled or pdf_paths or agg_changed):
            return None
        all_actions: Final = tuple(dict.fromkeys(chain.from_iterable(actions_groups)))
        all_paths: Final = tuple(dict.fromkeys(chain.from_iterable(paths_groups)))
        transformed: Final = (
            changed_segments > 0
            or redacted_secrets > 0
            or agg_changed
            or bool(pdf_paths)
            or has_redacted_images
            or any(not act.startswith("allow_raw:") for act in all_actions)
        )
        decision_state: Final[DecisionState] = "allow_transformed" if transformed else "allow_raw"
        return PrivacyPolicyReceipt(
            decision_state=decision_state,
            policy_version=policy.policy_version,
            applied_actions=all_actions,
            triggered_field_paths=all_paths,
            reason_code="ok",
            ui_restore_authorized=policy.allow_ui_restore,
            tool_restore_authorized=allow_tool_restore,
            recipient_id=policy.recipient_id,
        )

    def handles_pre_call(self, data: Mapping[str, object]) -> bool:
        return self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base method uses untyped data
            data=data, event_type=GuardrailEventHooks.pre_call
        )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        cache: DualCache | None = None,
        data: dict[str, object] | None = None,  # mutable-ok: LiteLLM pre_call_hook contract mutates data dict
        call_type: CallTypesLiteral = "completion",
    ) -> Exception | str | dict[str, object] | None:  # mutable-ok: matches CustomLogger return signature
        if data is None:
            return None
        if not self.handles_pre_call(data):
            return data

        try:
            with collect_metrics(self, data) as metrics:
                metrics.images = comparison_for(self._config, data, user_api_key_dict)
                try:
                    result: Final = await self._protect_request(data, user_api_key_dict, cache, call_type, metrics)
                except HTTPException as exc:
                    if is_policy_block(exc):
                        await metrics.save_text(data, blocked=True)
                    await metrics.save_images(rejected=True)
                    raise
                await metrics.save_text(data, blocked=False)
                await metrics.save_images()
                return result
        except (Exception, asyncio.CancelledError):
            scrub_rejection(data)
            raise

    async def _protect_request(
        self,
        data: dict[str, object],  # mutable-ok: masks the outbound request in place
        user_api_key_dict: UserAPIKeyAuth | None,
        cache: DualCache | None,
        call_type: CallTypesLiteral,
        metrics: DetectorMetrics,
    ) -> dict[str, object]:  # mutable-ok: returns the request to the proxy hook
        t_total_start: Final = time.perf_counter()
        cfg: Final = self._config
        is_internal_call: Final = verify_internal_context_or_raise(data, cfg)
        policy: Final = evaluate_policy_intersection(data, cfg)
        constraints: Final = self._merge_policy_constraints(data, policy)
        enforce_local_only_boundaries(
            data,
            cfg,
            local_only=constraints.local_only,
            has_external_model_provider=(self._model_provider is not None),
        )
        managed: Final = managed_privacy_applied(data.get("litellm_call_id"))
        if constraints.no_retention:
            _ensure_no_payload_logging_controls(data)
            _ensure_no_retention_cache_controls(data)

        call_str: Final = str(call_type) if call_type else None
        choices: Final = (
            session_choices(as_str_mapping(data.get("metadata")))
            if not policy.enabled
            and cfg.pii_replace_enable in ("", "metadata")
            and cfg.pii_replace_metadata_key == "pii_replace"
            else None
        )
        opted_out: Final = choices == (False, False) or not self._pii_replace_enabled(data)
        bypass: Final = not policy.enabled and (managed or opted_out)
        if not (managed or is_internal_call or bypass or constraints.no_retention or constraints.local_only):
            metrics.capture_text(data, cfg, user_api_key_dict)
        redacted_secrets: Final = redact_and_verify_l4_secrets(data, cfg, call_type=call_str)
        protected_only: Final = not managed and (
            not cfg.retain_business_payload_in_logs or cfg.attachment_vision is not None or cfg.text_llm is not None
        )
        if not managed and bypass:
            # A bypass has no protected provider copy, even when business payload logging is enabled.
            if not (is_internal_call or constraints.no_retention or constraints.allowed_raw_entities):
                from .spend_masking import configure_spend_masking

                configure_spend_masking(data, self._detector)
            _ensure_no_payload_logging_controls(data)
        if (managed and cfg.attachment_vision) or bypass:
            raw_msgs_bypass: Final[Sequence[object]] = as_object_list(data.get("messages")) or ()
            extra_redacted: Final = apply_mandatory_request_protection(raw_msgs_bypass, cfg) if raw_msgs_bypass else 0
            self._state_store.drop_pending_restore_map(data)
            verbose_proxy_logger.info(
                "[LocalPresidio Bypass] mandatory_secret_redactions=%d",
                redacted_secrets + extra_redacted,
            )
            return data

        enforce_multimodal_admission(data, cfg, policy_version=policy.policy_version)
        messages: Final[Sequence[object]] = as_object_list(data.get("messages")) or ()
        is_context_summary: Final = clean_request_history(messages) if messages else False
        scan_visual: Final = policy.enabled or choices is None or choices[1]
        raw_session_key: Final = (
            "" if constraints.no_retention else self._state_store.session_key(data, user_api_key_dict)
        )
        page_history: Final = (
            AnalysisCache(
                cache or self._shared_analysis_cache or self._local_analysis_cache,
                cfg,
                f"vision:{raw_session_key}:{policy.policy_version}",
            )
            if cfg.attachment_vision
            and scan_visual
            and raw_session_key
            and cfg.session_map_ttl_seconds > 0
            and not (cfg.default_no_retention or constraints.local_only or cfg.local_only)
            else None
        )
        pending: Final = (
            await asyncio.to_thread(vision_inputs.prepare, data, cfg, policy, constraints, page_history)
            if cfg.attachment_vision and scan_visual
            else None
        )
        pdf_jobs, pdf_segments = (
            ((), ())
            if pending
            else await prepare_pdf_jobs(
                data,
                cfg,
                self._ocr_manager,
                policy_version=policy.policy_version,
                renderer=self._pdf_renderer,
            )
        )
        agg_changed, agg_actions, agg_paths = prepare_structured_records_if_aggregated(data, policy=policy)
        skip_pdf_ids: Final = frozenset(id(job.carrier_dict) for job in pdf_jobs) | frozenset(
            id(carrier.part) for carrier in (pending.carriers if pending else ())
        )
        image_jobs, image_segments, ocr_only_segments = await self._collect_image_segments(
            messages, skip_pdf_ids, scan_images=choices is None or choices[1]
        )
        if any(find_execution_secrets(seg.text) for seg in chain(ocr_only_segments, pdf_segments)):
            raise_guardrail_blocked(L4IsolationFailure("Credential detected in extracted attachment"))

        view: Final = extract_protocol_payload(data, cfg, call_type=call_str)
        if protected_only and not constraints.no_retention:
            details: Final = getattr(data.get("litellm_logging_obj"), "model_call_details", None)
            body_enabled: Final = choices is None or choices[0]
            ordinary: Final = not (is_internal_call or policy.enabled or constraints.allowed_raw_entities)
            eligible: Final = ordinary and body_enabled and _can_log_protected_text(data, view)
            if eligible and is_str_keyed_dict(details):
                keep_provider_text_for_logging(details)
            else:
                _ensure_no_payload_logging_controls(data)
        if raw_session_key:
            self._canonicalize_session_history(view.segments, self._state_store.session_restore_map(raw_session_key))
        post_l4_texts: Final = snapshot_payload_texts(view.segments)
        payload_version: Final = compute_payload_version(view.protocol, view.segments)

        metadata: Final = as_str_mapping(data.get("metadata")) or {}
        requested: Final = metadata.get("pii_show_replacements") is True
        legacy: Final = (
            cfg.show_replacements
            and not any(
                k in metadata
                for k in (
                    "pii_replace",
                    "pii_replace_body",
                    "pii_replace_attachment",
                    "pii_show_replacements",
                    "openclaw_input",
                )
            )
            and not is_openclaw_request(data)
        )
        notice_user: Final = (
            latest_direct_user_index(messages, input_ranges=message_input_ranges(messages, metadata))
            if policy.allow_ui_restore and not is_context_summary and (requested or legacy)
            else -1
        )

        regular: Final = (*view.segments, *ocr_only_segments, *pdf_segments)
        text_segments: Final = tuple(seg for seg in regular if seg.analyze and seg.text.strip())
        has_policy_work: Final = bool(pending or pdf_jobs or agg_changed or policy.enabled)
        if not text_segments and not has_policy_work:
            return data

        instructions: Final = tuple(seg for seg in text_segments if seg.role == "system")
        dialogue: Final = tuple(seg for seg in text_segments if seg.role != "system") if instructions else text_segments
        history: Final = (
            self._analysis_history(data, user_api_key_dict, cache, constraints, raw_session_key)
            if dialogue and (cfg.remote_analyzer_url or cfg.text_llm)
            else None
        )
        endpoint: Final = None if is_internal_call or managed else text_endpoint(cfg, constraints, policy)

        visual, dialogue_counts = await self._inspect_inputs(
            pending, dialogue, payload_version, is_internal_call, history, endpoint
        )
        pages: Final = tuple(chain.from_iterable(job.segments for job in visual))
        all_segments: Final = (*regular, *pages)
        analyze_segments: Final = (*text_segments, *pages)
        system_counts: Final = (
            await self._system_check.inspect_segments(
                segments=instructions, payload_version=payload_version, is_internal_call=is_internal_call
            )
            if instructions
            else (0, 0, 0, 0)
        )
        rule_cnt, sem_cnt, cache_hits, char_len = map(add, dialogue_counts, system_counts)
        for job in image_jobs:
            job_segs = tuple(seg for img_job, _, seg in image_segments if img_job is job)
            add_ocr_table_person_spans(job_segs, self._public_persons, cfg.extra_zh_person_excluded_words)

        detected_spans_per_seg, detected_entity_types, effective_allowed_raw = self._merge_custom_and_check_disallowed(
            all_segments, view.segments, policy, constraints, pages
        )

        blocked_vals: Final = frozenset(chain.from_iterable(_segment_span_values(seg) for seg in analyze_segments))
        direct_chat: Final = view.protocol == "chat" and not (
            managed or policy.enabled or is_internal_call or is_context_summary
        )
        question: Final = _chat_question(data) if direct_chat and not (image_jobs or pdf_jobs or visual) else ""
        checks: Final = requested_checks(question)
        hidden: Final = frozenset(
            kind for kind in checks if _CHECK_TYPES[kind] in detected_entity_types - effective_allowed_raw
        )
        absent: Final = bool(checks) and not hidden and contact_fields(question, hidden) is not None
        if not blocked_vals and not has_policy_work and not absent:
            return data

        self._state_store.cleanup_stale_restore_maps()
        async with self._request_aliases(
            raw_session_key, blocked_vals, analyze_segments, policy, constraints, visual=bool(visual)
        ) as engine:
            anonymizer: Final = _contact_aliases(engine, hidden)
            struct_actions, struct_paths = process_structured_records_in_payload(
                data,
                policy=policy,
                anonymizer=anonymizer,
                skip_aggregate=agg_changed,
            )
            changed_segments, seg_actions, seg_paths, written = await self._apply_image_and_text_replacements(
                anonymizer,
                all_segments,
                image_jobs,
                image_segments,
                policy=policy,
            )
            page_edits: Final = (
                await asyncio.to_thread(vision_inputs.finalize, visual, anonymizer, policy, cfg.image_font)
                if visual
                else None
            )
            pdf_paths: Final[tuple[str, ...]] = (
                (
                    await finalize_pdf_jobs(
                        pdf_jobs,
                        anonymizer,
                        cfg,
                        self._ocr_manager,
                        policy_version=policy.policy_version,
                    )
                )[1]
                if pdf_jobs
                else ()
            )
            if scan_raw_leaves_for_secrets(data):
                raise_guardrail_blocked(RecipientPolicyViolationFailure("Unredacted secret found in outbound payload"))

        allow_tool_restore: Final = tool_restore_authorized(as_str_mapping(data.get("metadata")), cfg, policy)
        pdf_actions: Final[tuple[str, ...]] = ("pdf_sanitize",) if pdf_paths else ()
        receipt: Final = self._build_policy_receipt(
            policy=policy,
            actions_groups=(agg_actions, struct_actions, seg_actions, pdf_actions),
            paths_groups=(agg_paths, struct_paths, seg_paths, pdf_paths),
            changed_segments=changed_segments,
            redacted_secrets=redacted_secrets,
            agg_changed=agg_changed,
            pdf_paths=pdf_paths,
            has_redacted_images=bool(visual) or any(bool(job.edits) for job in image_jobs),
            allow_tool_restore=allow_tool_restore,
        )
        if receipt is not None:
            _store_receipt_in_metadata(data, receipt)

        restoration: Final = vision_inputs.restoration(anonymizer, page_edits, written)
        attachment_edits: Final = _attachment_edits(
            messages, notice_user, image_jobs, pdf_segments, visual, page_edits, anonymizer
        )
        notice, privacy_notice = self._replacement_notice(
            anonymizer, view.segments, attachment_edits, -1 if hidden else notice_user, requested, restoration
        )
        mailbox_role: Final = direct_mailbox_role(data, restoration) if direct_chat else ""
        reply_filter: Final = _check_reply(data, hidden) if hidden or absent else None
        restore_map: Final = RestoreMap(
            restoration,
            reply_filter=(lambda _: mailbox_role) if mailbox_role else reply_filter,
            notice="" if mailbox_role else notice,
            privacy_notice=privacy_notice,
            allow_tool_restore=allow_tool_restore,
            allow_ui_restore=policy.allow_ui_restore,
            receipt=receipt,
        )

        keys, stream_key = self._state_store.save_request_restore_map(
            data, restore_map, requested_stream=(data.get("stream") is True)
        )
        inflight_snap: Final = InflightRequestSnapshot(
            protocol=view.protocol,
            post_l4_texts=post_l4_texts,
            detected_spans_per_segment=detected_spans_per_seg,
            detected_entity_types=detected_entity_types,
            applied_allowed_raw_entities=effective_allowed_raw,
            applied_no_retention=constraints.no_retention,
            session_key=raw_session_key,
            rule_span_count=rule_cnt,
            semantic_span_count=sem_cnt,
            payload_version=payload_version,
            constraints=constraints,
            blocked_values=blocked_vals,
            allow_tool_restore=allow_tool_restore,
            created_at=time.time(),
            effective_policy=policy,
            policy_receipt=receipt,
            verified_pages=bool(visual),
            hidden_checks=hidden,
        )
        self._state_store.save_inflight_snapshot(data, inflight_snap)
        audit_id: Final = stream_key or (keys[0] if keys else "")
        await self._write_audit_or_fail(
            GuardrailAuditRecord(
                request_id=audit_id,
                protocol=view.protocol,
                payload_version=payload_version,
                session_scope_hash=raw_session_key,
                recipient_id=str(data.get("model") or ""),
                region="",
                no_retention=constraints.no_retention,
                local_only=constraints.local_only,
                rule_span_count=rule_cnt,
                semantic_span_count=sem_cnt,
                decision="allow",
                created_at=time.time(),
            ),
            data,
        )

        total_ms: Final = (time.perf_counter() - t_total_start) * 1000
        verbose_proxy_logger.info(
            "[LocalPresidio PreCall] protocol=%s | keys=%s | stream_key=%s | segments=%d | changed=%d | "
            "cache_hits=%d | chars=%d | secrets=%d | map_count=%d | cost=%.2fms",
            view.protocol,
            keys,
            stream_key or "none",
            len(all_segments),
            changed_segments,
            cache_hits,
            char_len,
            redacted_secrets,
            len(restore_map),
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
        self._state_store.clear_inflight_snapshot(data)
        if restore_map is None or not (restore_map or restore_map.reply_filter or restore_map.receipt):
            return response
        detached: Final = detach_response(response)
        if restore_map.reply_filter:
            restrict_plain_reply(detached, restore_map.reply_filter)
        restored: Final = (
            restore_response(detached, restore_map, "async_post_call_success_hook")
            if restore_map and (restore_map.allow_ui_restore or restore_map.allow_tool_restore)
            else detached
        )
        if restore_map and restore_map.allow_ui_restore:
            append_notice_to_response(restored, restore_map)
        if restore_map.receipt is not None:
            attach_privacy_receipt(restored, restore_map.receipt)
        return restored

    async def async_logging_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger hook signature
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger hook signature
        _ = call_type
        self._state_store.clear_inflight_snapshot(kwargs)
        if not self._config.retain_business_payload_in_logs and not keeps_provider_text_for_logging(kwargs):
            _scrub_logging_payload(kwargs)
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
            self._state_store.clear_inflight_snapshot(request_data)
            return

        completed = False  # rebind-ok: tracks whether finish signal already cleared stream state
        try:
            async for chunk in plain_reply_chunks(response, state.restore_map.reply_filter):
                restored_chunk, finished = state.process_chunk(chunk)
                if finished and not completed:
                    for tail_chunk in state.flush_remaining(eof=False):
                        yield tail_chunk
                    self._state_store.complete_stream_state(request_key)
                    completed = True
                if not isinstance(restored_chunk, (bytes, str)) or restored_chunk:
                    yield restored_chunk
            for tail_chunk in state.flush_remaining():
                yield tail_chunk
        finally:
            if not completed:
                self._state_store.complete_stream_state(request_key)
            self._state_store.clear_inflight_snapshot(request_data)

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
        restored_chunk, finished = state.process_chunk(detach_response(response))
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
            restorer: Final = TextRestorer(rmap)
            restored_copy["texts"] = [restorer.restore(txt) for txt in texts]
            return restored_copy

        analyzed: Final[list[tuple[str, str, tuple[tuple[int, int, str, float], ...]]]] = (  # mutable-ok: local batch
            []
        )
        cfg: Final = self._config
        internal: Final = verify_internal_context_or_raise(request_data, cfg)
        policy: Final = evaluate_policy_intersection(request_data, cfg)
        constraints: Final = self._merge_policy_constraints(request_data, policy)
        enforce_local_only_boundaries(
            request_data, cfg, local_only=constraints.local_only, has_external_model_provider=False
        )
        with (
            collect_metrics(self, request_data),
            remote_analysis_budget(cfg, endpoint=None if internal else text_endpoint(cfg, constraints, policy)),
        ):
            for txt in texts:
                cleaned_txt, _ = await asyncio.to_thread(self._redact_and_detect_single, txt)
                lang, spans, _ = await asyncio.to_thread(
                    self._detector.detect_pii_spans,
                    cleaned_txt,
                    use_local_cache=not (cfg.text_llm or cfg.qwen_text_enabled or constraints.no_retention),
                )
                ensure_credentials_isolated(cleaned_txt, spans)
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

"""Response inspection and runtime hook helpers for four-layer cost attribution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.proxy.spend_tracking.budget_quarantine.fixed_point import usd_to_nanos_exact
from litellm.proxy.spend_tracking.budget_quarantine.models import DeploymentBillingEdition
from litellm.proxy.spend_tracking.cost_attribution.ledger import (
    CostAttributionCoordinator,
    get_cost_attribution_coordinator,
)
from litellm.proxy.spend_tracking.cost_attribution.models import (
    AttemptRecordCreateRequest,
    AttemptTerminationKind,
    CredentialFundingSource,
    GenerationOutcomeStatus,
    GenerationOutcomeUpdateRequest,
    InternalInspectionCostRecord,
    InternalInspectionRecordRequest,
    LogicalGenerationCreateRequest,
    LogicalGenerationRecord,
    PreAdmissionRejectionCreateRequest,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_TUPLE_OF_OBJECTS: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_MAPPING_OF_OBJECTS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])

_SCOPE_METADATA_KEYS: Final[tuple[str, ...]] = (
    "cost_attribution_scope_id",
    "billing_scope_id",
    "governance_workspace_id",
    "workspace_id",
)
_REFUSAL_STOP_REASONS: Final[frozenset[str]] = frozenset({"content_filter", "refusal", "safety"})
_NAMED_TOOL_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {"tool_use", "function_call", "custom_tool_call", "mcp_call"}
)
_BUILTIN_TOOL_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {"web_search_call", "file_search_call", "computer_call", "code_interpreter_call", "local_shell_call"}
)
_MEDIA_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {"image_url", "input_image", "output_image", "output_audio", "image", "audio"}
)


class ResponseAttributionSignals(BaseModel):
    """Normalized usage and completion signals extracted from Chat, Responses, or Anthropic payloads."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    is_refusal: bool = False
    is_truncated: bool = False
    has_usable_tool_call: bool = False
    has_usable_media_output: bool = False
    has_visible_text: bool = False
    termination_kind: AttemptTerminationKind = AttemptTerminationKind.EMPTY_COMPLETION


def _read_attr_or_key(obj: object, key: str) -> object:
    if is_str_keyed_dict(obj):
        return obj.get(key)
    return getattr(obj, key, None)


def _first_non_none(primary: object, secondary: object) -> object:
    return primary if primary is not None else secondary


def _as_non_negative_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return 0 if not math.isfinite(value) else max(0, int(value))
    return 0


def _is_non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sequence_items(obj: object) -> tuple[object, ...]:
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        try:
            return _TUPLE_OF_OBJECTS.validate_python(obj)
        except ValidationError:
            return ()
    return ()


def _mapping_or_empty(obj: object) -> Mapping[str, object]:
    if isinstance(obj, Mapping):
        try:
            return _MAPPING_OF_OBJECTS.validate_python(obj)
        except ValidationError:
            return {}
    return {}


def _extract_token_counts(usage: object) -> tuple[int, int, int, int]:
    if usage is None:
        return (0, 0, 0, 0)
    prompt_tokens: Final[int] = _as_non_negative_int(
        _first_non_none(_read_attr_or_key(usage, "prompt_tokens"), _read_attr_or_key(usage, "input_tokens"))
    )
    completion_tokens: Final[int] = _as_non_negative_int(
        _first_non_none(_read_attr_or_key(usage, "completion_tokens"), _read_attr_or_key(usage, "output_tokens"))
    )
    comp_details: Final[object] = _first_non_none(
        _read_attr_or_key(usage, "completion_tokens_details"),
        _read_attr_or_key(usage, "output_tokens_details"),
    )
    reasoning_tokens: Final[int] = _as_non_negative_int(
        _first_non_none(
            _read_attr_or_key(usage, "reasoning_tokens"),
            _read_attr_or_key(comp_details, "reasoning_tokens"),
        )
    )
    prompt_details: Final[object] = _first_non_none(
        _read_attr_or_key(usage, "prompt_tokens_details"),
        _read_attr_or_key(usage, "input_tokens_details"),
    )
    cached_prompt_tokens: Final[int] = _as_non_negative_int(
        _first_non_none(
            _read_attr_or_key(usage, "cache_read_input_tokens"),
            _read_attr_or_key(prompt_details, "cached_tokens"),
        )
    )
    return (prompt_tokens, completion_tokens, reasoning_tokens, cached_prompt_tokens)


def _is_usable_chat_tool_call(item: object) -> bool:
    if item is None:
        return False
    if _is_non_empty_str(_read_attr_or_key(item, "name")):
        return True
    fn: Final[object] = _read_attr_or_key(item, "function")
    return _is_non_empty_str(_read_attr_or_key(fn, "name"))


def _is_usable_function_call(function_call: object) -> bool:
    return function_call is not None and _is_non_empty_str(_read_attr_or_key(function_call, "name"))


def _contains_usable_media(blocks: tuple[object, ...]) -> bool:
    for block in blocks:
        block_type: object = _read_attr_or_key(block, "type")
        if block_type in _MEDIA_BLOCK_TYPES:
            return True
    return False


def _has_non_empty_text_content(content_obj: object) -> bool:
    if _is_non_empty_str(content_obj):
        return True
    for block in _sequence_items(content_obj):
        block_type: object = _read_attr_or_key(block, "type")
        if block_type in {"text", "output_text"} and _is_non_empty_str(_read_attr_or_key(block, "text")):
            return True
    return False


def _inspect_choice_signals(choice: object) -> tuple[bool, bool, bool, bool, bool]:
    finish_reason: Final[object] = _read_attr_or_key(choice, "finish_reason")
    message: Final[object] = _read_attr_or_key(choice, "message")
    refusal_val: Final[object] = _read_attr_or_key(message, "refusal")
    tool_calls: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(message, "tool_calls"))
    function_call: Final[object] = _read_attr_or_key(message, "function_call")
    is_refusal: Final[bool] = _is_non_empty_str(refusal_val) or (
        isinstance(finish_reason, str) and finish_reason in _REFUSAL_STOP_REASONS
    )
    is_truncated: Final[bool] = finish_reason in {"length", "max_tokens"}
    has_tool_call: Final[bool] = any(_is_usable_chat_tool_call(tc) for tc in tool_calls) or _is_usable_function_call(
        function_call
    )
    content_obj: Final[object] = _read_attr_or_key(message, "content")
    has_media: Final[bool] = _contains_usable_media(_sequence_items(content_obj))
    has_text: Final[bool] = _has_non_empty_text_content(content_obj)
    return (is_refusal, is_truncated, has_tool_call, has_media, has_text)


def _is_usable_responses_or_anthropic_tool(block: object) -> bool:
    block_type: Final[object] = _read_attr_or_key(block, "type")
    if isinstance(block_type, str) and block_type in _NAMED_TOOL_BLOCK_TYPES:
        return _is_non_empty_str(_read_attr_or_key(block, "name")) or _is_non_empty_str(_read_attr_or_key(block, "id"))
    if isinstance(block_type, str) and block_type in _BUILTIN_TOOL_BLOCK_TYPES:
        return _read_attr_or_key(block, "status") != "failed"
    return False


def _inspect_anthropic_and_responses_signals(response: object) -> tuple[bool, bool, bool, bool, bool]:
    stop_reason: Final[object] = _first_non_none(
        _read_attr_or_key(response, "stop_reason"),
        _read_attr_or_key(response, "status"),
    )
    incomplete_reason: Final[object] = _read_attr_or_key(
        _read_attr_or_key(response, "incomplete_details"),
        "reason",
    )
    content_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "content"))
    output_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "output"))
    data_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "data"))
    nested_output_content: Final[tuple[object, ...]] = tuple(
        chain.from_iterable(_sequence_items(_read_attr_or_key(item, "content")) for item in output_blocks)
    )
    all_blocks: Final[tuple[object, ...]] = (*content_blocks, *output_blocks, *nested_output_content)

    has_refusal_block: Final[bool] = any(
        _read_attr_or_key(item, "type") == "refusal" or _is_non_empty_str(_read_attr_or_key(item, "refusal"))
        for item in all_blocks
    )
    is_refusal: Final[bool] = (
        has_refusal_block
        or (isinstance(stop_reason, str) and stop_reason in _REFUSAL_STOP_REASONS)
        or (isinstance(incomplete_reason, str) and incomplete_reason in _REFUSAL_STOP_REASONS)
    )
    is_truncated: Final[bool] = stop_reason == "max_tokens" or (
        stop_reason == "incomplete"
        and not (isinstance(incomplete_reason, str) and incomplete_reason in _REFUSAL_STOP_REASONS)
    )
    has_tool: Final[bool] = any(_is_usable_responses_or_anthropic_tool(item) for item in all_blocks)
    has_image_gen: Final[bool] = any(
        _read_attr_or_key(item, "type") == "image_generation_call" and _read_attr_or_key(item, "result") is not None
        for item in all_blocks
    )
    has_media: Final[bool] = (
        _contains_usable_media(all_blocks)
        or has_image_gen
        or any(
            _is_non_empty_str(_read_attr_or_key(item, "b64_json")) or _is_non_empty_str(_read_attr_or_key(item, "url"))
            for item in data_blocks
        )
    )
    has_text: Final[bool] = _is_non_empty_str(
        _read_attr_or_key(response, "output_text")
    ) or _has_non_empty_text_content((*content_blocks, *nested_output_content))
    return (is_refusal, is_truncated, has_tool, has_media, has_text)


def _derive_termination_kind(
    *,
    is_refusal: bool,
    is_truncated: bool,
    completion_tokens: int,
    reasoning_tokens: int,
    has_usable_tool_call: bool,
    has_usable_media_output: bool,
    has_visible_text: bool = False,
) -> AttemptTerminationKind:
    if is_refusal:
        return AttemptTerminationKind.REFUSAL_COMPLETION
    if is_truncated:
        return AttemptTerminationKind.TRUNCATED_COMPLETION
    has_tokens: Final[bool] = completion_tokens > 0 or reasoning_tokens > 0
    has_artifacts: Final[bool] = has_usable_tool_call or has_usable_media_output or has_visible_text
    if has_tokens or has_artifacts:
        return AttemptTerminationKind.NORMAL_COMPLETION
    return AttemptTerminationKind.EMPTY_COMPLETION


def inspect_response_for_attribution(response: object) -> ResponseAttributionSignals:
    """Extract normalized token, refusal, tool-call, media, and termination signals from a model response."""
    usage: Final[object] = _read_attr_or_key(response, "usage")
    prompt_tokens, completion_tokens, reasoning_tokens, cached_prompt_tokens = _extract_token_counts(usage)

    choices: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "choices"))
    choice_signals: Final[tuple[tuple[bool, bool, bool, bool, bool], ...]] = tuple(
        _inspect_choice_signals(choice) for choice in choices
    )
    alt_flags: Final[tuple[bool, bool, bool, bool, bool]] = _inspect_anthropic_and_responses_signals(response)

    is_refusal: Final[bool] = any(sig[0] for sig in choice_signals) or alt_flags[0]
    is_truncated: Final[bool] = any(sig[1] for sig in choice_signals) or alt_flags[1]
    has_tool_call: Final[bool] = any(sig[2] for sig in choice_signals) or alt_flags[2]
    has_media: Final[bool] = any(sig[3] for sig in choice_signals) or alt_flags[3]
    has_visible_text: Final[bool] = any(sig[4] for sig in choice_signals) or alt_flags[4]

    return ResponseAttributionSignals(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        is_refusal=is_refusal,
        is_truncated=is_truncated,
        has_usable_tool_call=has_tool_call,
        has_usable_media_output=has_media,
        has_visible_text=has_visible_text,
        termination_kind=_derive_termination_kind(
            is_refusal=is_refusal,
            is_truncated=is_truncated,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            has_usable_tool_call=has_tool_call,
            has_usable_media_output=has_media,
            has_visible_text=has_visible_text,
        ),
    )


def enforce_pre_call_internal_inspection(
    *,
    inspection_id: str,
    scope_id: str,
    correlation_id: str,
    classifier_model: str,
    tokens_used: int,
    platform_cost_nanos: int,
    succeeded: bool = True,
    failure_reason: str | None = None,
    coordinator: CostAttributionCoordinator | None = None,
) -> InternalInspectionCostRecord:
    """Enforce platform internal inspection capacity and fail closed prior to cache/model access."""
    coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
    return coord.execute_or_record_internal_inspection(
        InternalInspectionRecordRequest(
            inspection_id=inspection_id,
            scope_id=scope_id,
            correlation_id=correlation_id,
            stage="pre_call_dual_check",
            classifier_model=classifier_model,
            tokens_used=tokens_used,
            platform_cost_nanos=platform_cost_nanos,
            succeeded=succeeded,
            failure_reason=failure_reason,
        )
    )


def _finite_non_neg_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    as_float: Final[float] = float(value)
    if not math.isfinite(as_float) or as_float <= 0.0:
        return 0.0
    return as_float


def _split_cost_nanos(
    *,
    total_cost_usd: float,
    cost_breakdown: Mapping[str, object] | None,
    prompt_tokens: int,
    output_and_reasoning_tokens: int,
) -> tuple[int, int, int]:
    total_nanos: Final[int] = usd_to_nanos_exact(max(0.0, total_cost_usd)) if math.isfinite(total_cost_usd) else 0
    if total_nanos <= 0:
        return (0, 0, 0)

    if cost_breakdown is not None:
        input_usd: Final[float] = (
            _finite_non_neg_float(cost_breakdown.get("input_cost"))
            + _finite_non_neg_float(cost_breakdown.get("cache_read_cost"))
            + _finite_non_neg_float(cost_breakdown.get("cache_creation_cost"))
        )
        output_usd: Final[float] = _finite_non_neg_float(cost_breakdown.get("output_cost"))
        additional_map: Final[Mapping[str, object]] = _mapping_or_empty(cost_breakdown.get("additional_costs"))
        additional_usd: Final[float] = sum(_finite_non_neg_float(val) for val in additional_map.values())
        aux_usd: Final[float] = (
            _finite_non_neg_float(cost_breakdown.get("tool_usage_cost"))
            + _finite_non_neg_float(cost_breakdown.get("guardrail_cost"))
            + additional_usd
        )
        raw_input_nanos: Final[int] = usd_to_nanos_exact(input_usd)
        raw_output_nanos: Final[int] = usd_to_nanos_exact(output_usd)
        raw_aux_nanos: Final[int] = usd_to_nanos_exact(aux_usd)
        raw_sum: Final[int] = raw_input_nanos + raw_output_nanos + raw_aux_nanos
        if raw_sum > 0:
            if raw_sum == total_nanos:
                return (raw_input_nanos, raw_output_nanos, raw_aux_nanos)
            aux_nanos: Final[int] = (
                min(total_nanos, (raw_aux_nanos * total_nanos) // raw_sum) if raw_aux_nanos > 0 else 0
            )
            remaining_model: Final[int] = total_nanos - aux_nanos
            raw_model_sum: Final[int] = raw_input_nanos + raw_output_nanos
            if raw_model_sum > 0:
                input_nanos: Final[int] = (remaining_model * raw_input_nanos) // raw_model_sum
                return (input_nanos, remaining_model - input_nanos, aux_nanos)
            return (0, 0, total_nanos)

    total_tokens: Final[int] = prompt_tokens + output_and_reasoning_tokens
    if total_tokens <= 0 or output_and_reasoning_tokens <= 0:
        return (total_nanos, 0, 0)
    if prompt_tokens <= 0:
        return (0, total_nanos, 0)
    split_input: Final[int] = (total_nanos * prompt_tokens) // total_tokens
    return (split_input, total_nanos - split_input, 0)


def _outcome_from_signals(
    *,
    signals: ResponseAttributionSignals,
    strict_schema_requested: bool,
    schema_validated: bool | None,
    cache_hit: bool,
) -> GenerationOutcomeStatus:
    if cache_hit:
        return GenerationOutcomeStatus.COMPLETED_CACHE_HIT
    if signals.termination_kind == AttemptTerminationKind.REFUSAL_COMPLETION:
        return GenerationOutcomeStatus.COMPLETED_REFUSAL
    if signals.termination_kind == AttemptTerminationKind.TRUNCATED_COMPLETION:
        return GenerationOutcomeStatus.COMPLETED_TRUNCATED
    if signals.termination_kind in {
        AttemptTerminationKind.EMPTY_COMPLETION,
        AttemptTerminationKind.UPSTREAM_ERROR,
    }:
        return GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR
    if signals.termination_kind == AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT:
        return GenerationOutcomeStatus.IN_FLIGHT_PENDING
    if strict_schema_requested and schema_validated is False:
        return GenerationOutcomeStatus.COMPLETED_SCHEMA_INVALID
    return GenerationOutcomeStatus.COMPLETED_VALID


def _resolve_scope_id_from_inputs(
    *,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None = None,
) -> str | None:
    body_meta: Final[Mapping[str, object]] = _mapping_or_empty(request_body.get("metadata"))
    token_meta: Final[Mapping[str, object]] = (
        _mapping_or_empty(
            valid_token.metadata  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # UserAPIKeyAuth.metadata is an untyped legacy dict
        )
        if valid_token is not None
        else {}
    )
    for key in _SCOPE_METADATA_KEYS:
        body_val: object = request_body.get(key)
        if _is_non_empty_str(body_val):
            return str(body_val).strip()
        meta_val: object = body_meta.get(key)
        if _is_non_empty_str(meta_val):
            return str(meta_val).strip()
        token_val: object = token_meta.get(key)
        if _is_non_empty_str(token_val):
            return str(token_val).strip()
    return None


def _is_strict_schema_request(request_body: Mapping[str, object], metadata: Mapping[str, object]) -> bool:
    if metadata.get("strict_schema_requested") is True:
        return True
    response_format: Final[Mapping[str, object]] = _mapping_or_empty(request_body.get("response_format"))
    json_schema: Final[Mapping[str, object]] = _mapping_or_empty(response_format.get("json_schema"))
    return json_schema.get("strict") is True


def _resolve_credential_source(
    *,
    metadata: Mapping[str, object],
    scope_id: str,
    coord: CostAttributionCoordinator,
) -> CredentialFundingSource:
    raw_source: Final[object] = metadata.get("cost_attribution_credential_source")
    if isinstance(raw_source, str):
        try:
            return CredentialFundingSource(raw_source.strip())
        except ValueError:
            pass
    if coord.quarantine_coordinator.has_scope(scope_id):
        q_cfg: Final = coord.quarantine_coordinator.get_config(scope_id)
        if q_cfg.edition == DeploymentBillingEdition.ON_PREM_LICENSE:
            return CredentialFundingSource.ON_PREM_CUSTOMER
    return CredentialFundingSource.PLATFORM_MANAGED


def _resolve_generation_id(metadata: Mapping[str, object], call_id: str | None) -> str | None:
    raw_gen_id: Final[object] = metadata.get("cost_attribution_generation_id")
    if isinstance(raw_gen_id, str) and raw_gen_id.strip():
        return raw_gen_id.strip()
    if isinstance(call_id, str) and call_id.strip():
        return f"gen_{call_id.strip()}"
    return None


def maybe_run_pre_call_attribution_checks(
    *,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
    call_id: str,
    requested_model: str | None,
    coordinator: CostAttributionCoordinator | None = None,
) -> LogicalGenerationRecord | None:
    """Run pre-cache internal dual-check inspection and register admitted logical generation when scoped."""
    coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
    metadata: Final[Mapping[str, object]] = _mapping_or_empty(request_body.get("metadata"))
    scope_id: Final[str | None] = _resolve_scope_id_from_inputs(request_body=request_body, valid_token=valid_token)
    raw_gen_id: Final[object] = metadata.get("cost_attribution_generation_id") or request_body.get(
        "cost_attribution_generation_id"
    )
    explicit_gen_id: Final[str | None] = (
        raw_gen_id.strip() if isinstance(raw_gen_id, str) and raw_gen_id.strip() else None
    )
    has_scope_activation: Final[bool] = scope_id is not None and (
        coord.is_scope_configured(scope_id)
        or _is_non_empty_str(request_body.get("cost_attribution_scope_id"))
        or _is_non_empty_str(metadata.get("cost_attribution_scope_id"))
    )

    raw_inspection: Final[Mapping[str, object]] = _mapping_or_empty(
        _first_non_none(
            metadata.get("cost_attribution_internal_inspection"),
            request_body.get("cost_attribution_internal_inspection"),
        )
    )
    if raw_inspection:
        insp_scope: Final[str] = str(raw_inspection.get("scope_id") or scope_id or "default")
        insp_corr: Final[str] = str(
            raw_inspection.get("correlation_id") or metadata.get("correlation_id") or call_id or "corr_auto"
        )
        insp_id: Final[str] = str(raw_inspection.get("inspection_id") or f"insp_{call_id or 'auto'}")
        insp_model: Final[str] = str(raw_inspection.get("classifier_model") or "internal-dual-check")
        _ = coord.execute_or_record_internal_inspection(
            InternalInspectionRecordRequest(
                inspection_id=insp_id,
                scope_id=insp_scope,
                correlation_id=insp_corr,
                stage=str(raw_inspection.get("stage") or "pre_call_dual_check"),
                classifier_model=insp_model,
                tokens_used=_as_non_negative_int(raw_inspection.get("tokens_used")),
                platform_cost_nanos=_as_non_negative_int(raw_inspection.get("platform_cost_nanos")),
                succeeded=bool(raw_inspection.get("succeeded", True)),
                failure_reason=(
                    str(raw_inspection["failure_reason"]).strip()
                    if _is_non_empty_str(raw_inspection.get("failure_reason"))
                    else None
                ),
            )
        )

    if explicit_gen_id is None and not has_scope_activation:
        return None
    gen_id: Final[str] = explicit_gen_id or f"gen_{call_id.strip() if call_id.strip() else 'auto'}"
    if coord.has_generation(gen_id):
        return None
    effective_scope: Final[str] = scope_id or "default"
    corr_raw: Final[object] = metadata.get("correlation_id")
    correlation_id: Final[str] = (
        corr_raw.strip() if isinstance(corr_raw, str) and corr_raw.strip() else (call_id.strip() or gen_id)
    )
    return coord.create_logical_generation(
        LogicalGenerationCreateRequest(
            generation_id=gen_id,
            correlation_id=correlation_id,
            scope_id=effective_scope,
            requested_model=(requested_model or str(request_body.get("model") or "unknown")).strip() or "unknown",
            strict_schema_requested=_is_strict_schema_request(request_body, metadata),
            metadata=metadata,
        )
    )


def maybe_record_pre_admission_rejection(
    *,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
    call_id: str,
    exc: BaseException,
    coordinator: CostAttributionCoordinator | None = None,
) -> None:
    """Record a pre-admission refusal outside denominator N when the scope participates in cost attribution."""
    try:
        coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
        metadata: Final[Mapping[str, object]] = _mapping_or_empty(request_body.get("metadata"))
        scope_id: Final[str | None] = _resolve_scope_id_from_inputs(request_body=request_body, valid_token=valid_token)
        if scope_id is None:
            return
        if not (
            coord.is_scope_configured(scope_id)
            or _is_non_empty_str(request_body.get("cost_attribution_scope_id"))
            or _is_non_empty_str(metadata.get("cost_attribution_scope_id"))
        ):
            return
        gen_id: Final[str | None] = _resolve_generation_id(metadata, call_id)
        if gen_id is not None and coord.has_generation(gen_id):
            return
        rej_id: Final[str] = f"rej_{call_id.strip()}" if call_id.strip() else f"rej_{id(exc)}"
        corr_raw: Final[object] = metadata.get("correlation_id")
        corr_id: Final[str] = corr_raw.strip() if isinstance(corr_raw, str) and corr_raw.strip() else rej_id
        reason_code: Final[str] = type(exc).__name__
        _ = coord.record_pre_admission_rejection(
            PreAdmissionRejectionCreateRequest(
                rejection_id=rej_id,
                scope_id=scope_id,
                correlation_id=corr_id,
                reason_code=reason_code,
                stage="pre_admission",
            )
        )
    except (HTTPException, ValidationError, ValueError):
        return


def maybe_record_upstream_failure_attribution(
    *,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
    call_id: str,
    actual_model: str | None,
    exc: BaseException,
    coordinator: CostAttributionCoordinator | None = None,
) -> None:
    """Record an upstream attempt failure or unconfirmed timeout for an already-admitted logical generation."""
    try:
        coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
        metadata: Final[Mapping[str, object]] = _mapping_or_empty(request_body.get("metadata"))
        gen_id: Final[str | None] = _resolve_generation_id(metadata, call_id)
        if gen_id is None or not coord.has_generation(gen_id):
            return
        scope_id: Final[str] = coord.get_generation_scope_id(gen_id) or "default"
        is_timeout: Final[bool] = "timeout" in type(exc).__name__.lower() or isinstance(exc, TimeoutError)
        attempt_idx: Final[int] = coord.next_attempt_index(gen_id)
        attempt_id: Final[str] = f"att_{gen_id}_{attempt_idx}"
        budget_res: Final[Mapping[str, object]] = (
            _mapping_or_empty(getattr(valid_token, "budget_reservation", None)) if valid_token is not None else {}
        )
        raw_q_id: Final[object] = _first_non_none(
            metadata.get("quarantine_attempt_id"),
            budget_res.get("quarantine_attempt_id"),
        )
        q_attempt_id: Final[str | None] = (
            raw_q_id.strip()
            if isinstance(raw_q_id, str)
            and raw_q_id.strip()
            and coord.quarantine_coordinator.has_attempt(raw_q_id.strip())
            else None
        )
        _ = coord.record_attempt(
            AttemptRecordCreateRequest(
                attempt_id=attempt_id,
                generation_id=gen_id,
                quarantine_attempt_id=q_attempt_id,
                actual_model=(actual_model or str(request_body.get("model") or "unknown")).strip() or "unknown",
                actual_provider=str(metadata.get("custom_llm_provider") or "unknown"),
                credential_source=_resolve_credential_source(metadata=metadata, scope_id=scope_id, coord=coord),
                usage_confirmed=not is_timeout,
                termination_kind=(
                    AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT
                    if is_timeout
                    else AttemptTerminationKind.UPSTREAM_ERROR
                ),
                input_model_cost_nanos=None if is_timeout else 0,
                output_model_cost_nanos=None if is_timeout else 0,
            )
        )
        _ = coord.update_generation_outcome(
            gen_id,
            GenerationOutcomeUpdateRequest(
                outcome_status=(
                    GenerationOutcomeStatus.IN_FLIGHT_PENDING
                    if is_timeout
                    else GenerationOutcomeStatus.UPSTREAM_FILTER_OR_ERROR
                )
            ),
        )
    except (HTTPException, ValidationError, ValueError):
        return


def maybe_record_disconnect_attribution(
    *,
    call_id: str | None,
    budget_reservation: Mapping[str, object] | None,
    coordinator: CostAttributionCoordinator | None = None,
) -> None:
    """Record a stream-disconnect outcome and unconfirmed attempt when a generation exists."""
    try:
        coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
        res_map: Final[Mapping[str, object]] = budget_reservation if budget_reservation is not None else {}
        effective_call_id: Final[object] = _first_non_none(
            call_id,
            _first_non_none(res_map.get("call_id"), res_map.get("request_id")),
        )
        gen_id: Final[str | None] = _resolve_generation_id(
            res_map,
            str(effective_call_id) if isinstance(effective_call_id, str) else None,
        )
        if gen_id is None or not coord.has_generation(gen_id):
            return
        if coord.next_attempt_index(gen_id) == 1:
            raw_q_id: Final[object] = res_map.get("quarantine_attempt_id")
            q_attempt_id: Final[str | None] = (
                raw_q_id.strip()
                if isinstance(raw_q_id, str)
                and raw_q_id.strip()
                and coord.quarantine_coordinator.has_attempt(raw_q_id.strip())
                else None
            )
            _ = coord.record_attempt(
                AttemptRecordCreateRequest(
                    attempt_id=f"att_{gen_id}_disconnect",
                    generation_id=gen_id,
                    quarantine_attempt_id=q_attempt_id,
                    actual_model="unknown",
                    actual_provider="unknown",
                    usage_confirmed=False,
                    termination_kind=AttemptTerminationKind.UNCONFIRMED_TIMEOUT_OR_DISCONNECT,
                )
            )
        _ = coord.update_generation_outcome(
            gen_id,
            GenerationOutcomeUpdateRequest(outcome_status=GenerationOutcomeStatus.STREAM_DISCONNECT),
        )
    except (HTTPException, ValidationError, ValueError):
        return


def record_finalized_response_attribution(
    *,
    metadata: Mapping[str, object],
    response: object,
    actual_model: str,
    actual_provider: str,
    total_cost_usd: float,
    cost_breakdown: Mapping[str, object] | None = None,
    call_id: str | None = None,
    requested_model: str | None = None,
    cache_hit: bool = False,
    price_known: bool = True,
    coordinator: CostAttributionCoordinator | None = None,
) -> None:
    """Bridge finalized response cost into CostAttributionCoordinator for scoped or tagged requests."""
    coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
    raw_gen_id: Final[object] = metadata.get("cost_attribution_generation_id")
    explicit_gen_id: Final[str | None] = (
        raw_gen_id.strip() if isinstance(raw_gen_id, str) and raw_gen_id.strip() else None
    )
    scope_id: Final[str | None] = _resolve_scope_id_from_inputs(request_body=metadata, valid_token=None)
    scope_active: Final[bool] = scope_id is not None and (
        coord.is_scope_configured(scope_id) or _is_non_empty_str(metadata.get("cost_attribution_scope_id"))
    )
    if explicit_gen_id is None and not scope_active:
        return

    gen_id: Final[str] = (
        explicit_gen_id or f"gen_{call_id.strip() if isinstance(call_id, str) and call_id.strip() else 'auto'}"
    )
    effective_scope: Final[str] = scope_id or coord.get_generation_scope_id(gen_id) or "default"
    strict_schema: Final[bool] = metadata.get("strict_schema_requested") is True
    raw_schema_valid: Final[object] = metadata.get("schema_validated")
    schema_validated: Final[bool | None] = raw_schema_valid if isinstance(raw_schema_valid, bool) else None

    if not coord.has_generation(gen_id):
        corr_raw: Final[object] = metadata.get("correlation_id")
        corr_id: Final[str] = (
            corr_raw.strip()
            if isinstance(corr_raw, str) and corr_raw.strip()
            else (call_id.strip() if isinstance(call_id, str) and call_id.strip() else gen_id)
        )
        _ = coord.create_logical_generation(
            LogicalGenerationCreateRequest(
                generation_id=gen_id,
                correlation_id=corr_id,
                scope_id=effective_scope,
                requested_model=(requested_model or actual_model or "unknown").strip() or "unknown",
                strict_schema_requested=strict_schema,
                cache_hit=cache_hit,
                schema_validated=schema_validated,
                metadata=metadata,
            )
        )

    if cache_hit:
        _ = coord.update_generation_outcome(
            gen_id,
            GenerationOutcomeUpdateRequest(
                outcome_status=GenerationOutcomeStatus.COMPLETED_CACHE_HIT,
                schema_validated=schema_validated,
            ),
        )
        return

    signals: Final[ResponseAttributionSignals] = inspect_response_for_attribution(response)
    attempt_idx: Final[int] = coord.next_attempt_index(gen_id)
    attempt_id_raw: Final[object] = metadata.get("cost_attribution_attempt_id")
    attempt_id: Final[str] = (
        attempt_id_raw.strip()
        if isinstance(attempt_id_raw, str) and attempt_id_raw.strip()
        else (
            f"att_{call_id.strip()}"
            if isinstance(call_id, str) and call_id.strip() and attempt_idx == 1
            else f"att_{gen_id}_{attempt_idx}"
        )
    )

    input_cost, output_cost, aux_cost = _split_cost_nanos(
        total_cost_usd=total_cost_usd,
        cost_breakdown=cost_breakdown,
        prompt_tokens=signals.prompt_tokens,
        output_and_reasoning_tokens=signals.completion_tokens + signals.reasoning_tokens,
    )
    raw_q_id: Final[object] = metadata.get("quarantine_attempt_id")
    q_attempt_id: Final[str | None] = (
        raw_q_id.strip()
        if isinstance(raw_q_id, str) and raw_q_id.strip() and coord.quarantine_coordinator.has_attempt(raw_q_id.strip())
        else None
    )
    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id=attempt_id,
            generation_id=gen_id,
            quarantine_attempt_id=q_attempt_id,
            actual_model=actual_model.strip() or "unknown",
            actual_provider=actual_provider.strip() or "unknown",
            credential_source=_resolve_credential_source(metadata=metadata, scope_id=effective_scope, coord=coord),
            usage_confirmed=price_known,
            prompt_tokens=signals.prompt_tokens,
            completion_tokens=signals.completion_tokens,
            reasoning_tokens=signals.reasoning_tokens,
            cached_prompt_tokens=signals.cached_prompt_tokens,
            has_usable_tool_call=signals.has_usable_tool_call,
            has_usable_media_output=signals.has_usable_media_output,
            is_refusal=signals.is_refusal,
            termination_kind=signals.termination_kind,
            input_model_cost_nanos=input_cost if price_known else None,
            output_model_cost_nanos=output_cost if price_known else None,
            auxiliary_service_cost_nanos=aux_cost,
        )
    )
    _ = coord.update_generation_outcome(
        gen_id,
        GenerationOutcomeUpdateRequest(
            outcome_status=_outcome_from_signals(
                signals=signals,
                strict_schema_requested=strict_schema,
                schema_validated=schema_validated,
                cache_hit=False,
            ),
            schema_validated=schema_validated,
        ),
    )

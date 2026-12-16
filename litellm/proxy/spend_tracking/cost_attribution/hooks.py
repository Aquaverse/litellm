"""Response inspection and runtime hook helpers for four-layer cost attribution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.proxy.spend_tracking.budget_quarantine.fixed_point import usd_to_nanos_exact
from litellm.proxy.spend_tracking.cost_attribution.ledger import (
    CostAttributionCoordinator,
    get_cost_attribution_coordinator,
)
from litellm.proxy.spend_tracking.cost_attribution.models import (
    AttemptRecordCreateRequest,
    AttemptTerminationKind,
    InternalInspectionCostRecord,
    InternalInspectionRecordRequest,
)

_TUPLE_OF_OBJECTS: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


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
    termination_kind: AttemptTerminationKind = AttemptTerminationKind.EMPTY_COMPLETION


def _read_attr_or_key(obj: object, key: str) -> object:
    if is_str_keyed_dict(obj):
        return obj.get(key)
    return getattr(obj, key, None)


def _as_non_negative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _sequence_items(obj: object) -> tuple[object, ...]:
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return _TUPLE_OF_OBJECTS.validate_python(obj)
    return ()


def _extract_token_counts(usage: object) -> tuple[int, int, int, int]:
    if usage is None:
        return (0, 0, 0, 0)
    prompt_tokens: Final[int] = _as_non_negative_int(
        _read_attr_or_key(usage, "prompt_tokens") or _read_attr_or_key(usage, "input_tokens")
    )
    completion_tokens: Final[int] = _as_non_negative_int(
        _read_attr_or_key(usage, "completion_tokens") or _read_attr_or_key(usage, "output_tokens")
    )
    comp_details: Final[object] = _read_attr_or_key(usage, "completion_tokens_details") or _read_attr_or_key(
        usage, "output_tokens_details"
    )
    reasoning_tokens: Final[int] = _as_non_negative_int(
        _read_attr_or_key(usage, "reasoning_tokens") or _read_attr_or_key(comp_details, "reasoning_tokens")
    )
    prompt_details: Final[object] = _read_attr_or_key(usage, "prompt_tokens_details") or _read_attr_or_key(
        usage, "input_tokens_details"
    )
    cached_prompt_tokens: Final[int] = _as_non_negative_int(
        _read_attr_or_key(usage, "cache_read_input_tokens") or _read_attr_or_key(prompt_details, "cached_tokens")
    )
    return (prompt_tokens, completion_tokens, reasoning_tokens, cached_prompt_tokens)


def _inspect_choice_signals(choice: object) -> tuple[bool, bool, bool, bool]:
    finish_reason: Final[object] = _read_attr_or_key(choice, "finish_reason")
    message: Final[object] = _read_attr_or_key(choice, "message")
    refusal_val: Final[object] = _read_attr_or_key(message, "refusal")
    tool_calls: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(message, "tool_calls"))
    function_call: Final[object] = _read_attr_or_key(message, "function_call")
    is_refusal: Final[bool] = bool(
        (isinstance(refusal_val, str) and refusal_val.strip())
        or finish_reason in {"content_filter", "refusal", "safety"}
    )
    is_truncated: Final[bool] = finish_reason in {"length", "max_tokens"}
    has_tool_call: Final[bool] = bool(tool_calls) or function_call is not None
    content_obj: Final[object] = _read_attr_or_key(message, "content")
    has_media: Final[bool] = _contains_usable_media(_sequence_items(content_obj))
    return (is_refusal, is_truncated, has_tool_call, has_media)


def _contains_usable_media(blocks: tuple[object, ...]) -> bool:
    for block in blocks:
        block_type: object = _read_attr_or_key(block, "type")
        if block_type in {"image_url", "input_image", "output_image", "output_audio", "image", "audio"}:
            return True
    return False


def _inspect_anthropic_and_responses_signals(response: object) -> tuple[bool, bool, bool, bool]:
    stop_reason: Final[object] = _read_attr_or_key(response, "stop_reason") or _read_attr_or_key(response, "status")
    is_refusal: Final[bool] = stop_reason == "refusal"
    is_truncated: Final[bool] = stop_reason in {"max_tokens", "incomplete"}
    content_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "content"))
    output_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "output"))
    data_blocks: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "data"))
    all_blocks: Final[tuple[object, ...]] = (*content_blocks, *output_blocks)
    has_tool: Final[bool] = any(
        _read_attr_or_key(item, "type") in {"tool_use", "function_call", "custom_tool_call"} for item in all_blocks
    )
    has_media: Final[bool] = _contains_usable_media(all_blocks) or any(
        _read_attr_or_key(item, "b64_json") is not None or _read_attr_or_key(item, "url") is not None
        for item in data_blocks
    )
    return (is_refusal, is_truncated, has_tool, has_media)


def _derive_termination_kind(
    *,
    is_refusal: bool,
    is_truncated: bool,
    completion_tokens: int,
    reasoning_tokens: int,
    has_usable_tool_call: bool,
    has_usable_media_output: bool,
) -> AttemptTerminationKind:
    if is_refusal:
        return AttemptTerminationKind.REFUSAL_COMPLETION
    if is_truncated:
        return AttemptTerminationKind.TRUNCATED_COMPLETION
    has_tokens: Final[bool] = completion_tokens > 0 or reasoning_tokens > 0
    has_artifacts: Final[bool] = has_usable_tool_call or has_usable_media_output
    if has_tokens or has_artifacts:
        return AttemptTerminationKind.NORMAL_COMPLETION
    return AttemptTerminationKind.EMPTY_COMPLETION


def inspect_response_for_attribution(response: object) -> ResponseAttributionSignals:
    """Extract normalized token, refusal, tool-call, media, and termination signals from a model response."""
    usage: Final[object] = _read_attr_or_key(response, "usage")
    prompt_tokens, completion_tokens, reasoning_tokens, cached_prompt_tokens = _extract_token_counts(usage)

    choices: Final[tuple[object, ...]] = _sequence_items(_read_attr_or_key(response, "choices"))
    choice_flags: Final[tuple[bool, bool, bool, bool]] = (
        _inspect_choice_signals(choices[0]) if choices else (False, False, False, False)
    )
    alt_flags: Final[tuple[bool, bool, bool, bool]] = _inspect_anthropic_and_responses_signals(response)

    is_refusal: Final[bool] = choice_flags[0] or alt_flags[0]
    is_truncated: Final[bool] = choice_flags[1] or alt_flags[1]
    has_tool_call: Final[bool] = choice_flags[2] or alt_flags[2]
    has_media: Final[bool] = choice_flags[3] or alt_flags[3]

    return ResponseAttributionSignals(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_prompt_tokens=cached_prompt_tokens,
        is_refusal=is_refusal,
        is_truncated=is_truncated,
        has_usable_tool_call=has_tool_call,
        has_usable_media_output=has_media,
        termination_kind=_derive_termination_kind(
            is_refusal=is_refusal,
            is_truncated=is_truncated,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            has_usable_tool_call=has_tool_call,
            has_usable_media_output=has_media,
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


def record_finalized_response_attribution(
    *,
    metadata: Mapping[str, object],
    response: object,
    actual_model: str,
    actual_provider: str,
    total_cost_usd: float,
    coordinator: CostAttributionCoordinator | None = None,
) -> None:
    """Optionally bridge finalized response cost into CostAttributionCoordinator when generation id is present."""
    raw_gen_id: Final[object] = metadata.get("cost_attribution_generation_id")
    if not isinstance(raw_gen_id, str) or not raw_gen_id.strip():
        return
    coord: Final[CostAttributionCoordinator] = coordinator or get_cost_attribution_coordinator()
    signals: Final[ResponseAttributionSignals] = inspect_response_for_attribution(response)
    attempt_id_raw: Final[object] = metadata.get("cost_attribution_attempt_id")
    attempt_id: Final[str] = (
        attempt_id_raw.strip() if isinstance(attempt_id_raw, str) and attempt_id_raw.strip() else f"att_{raw_gen_id}"
    )
    total_nanos: Final[int] = usd_to_nanos_exact(max(0.0, total_cost_usd))
    input_cost: Final[int] = total_nanos if signals.completion_tokens == 0 and signals.reasoning_tokens == 0 else 0
    output_cost: Final[int] = total_nanos - input_cost
    _ = coord.record_attempt(
        AttemptRecordCreateRequest(
            attempt_id=attempt_id,
            generation_id=raw_gen_id.strip(),
            actual_model=actual_model,
            actual_provider=actual_provider,
            usage_confirmed=True,
            prompt_tokens=signals.prompt_tokens,
            completion_tokens=signals.completion_tokens,
            reasoning_tokens=signals.reasoning_tokens,
            cached_prompt_tokens=signals.cached_prompt_tokens,
            has_usable_tool_call=signals.has_usable_tool_call,
            has_usable_media_output=signals.has_usable_media_output,
            is_refusal=signals.is_refusal,
            termination_kind=signals.termination_kind,
            input_model_cost_nanos=input_cost,
            output_model_cost_nanos=output_cost,
        )
    )

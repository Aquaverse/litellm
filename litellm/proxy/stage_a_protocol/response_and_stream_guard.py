from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import jsonschema

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded

from .reasoning_guard import (
    attach_reasoning_provenance_to_response,
    reasoning_hmac_key,
    resolve_target_provider_and_boundary,
)
from .support_matrix import StageASchemaSpec, raise_stage_a_http_error

GenerationOutcome: TypeAlias = Literal[
    "valid",
    "refusal",
    "incomplete_length",
    "schema_invalid",
    "upstream_error",
    "stream_interrupted",
    "cached_valid",
    "pending",
]

_STAGE_A_ROUTES: Final[frozenset[str]] = frozenset({"acompletion", "aresponses"})
_RESPONSES_TERMINAL_EVENTS: Final[frozenset[str]] = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)
_COMPLETION_OUTCOMES: Final[frozenset[str]] = frozenset({"valid", "refusal", "cached_valid"})
_BUSINESS_VALID_OUTCOMES: Final[frozenset[str]] = frozenset({"valid", "cached_valid"})


@dataclass(frozen=True, slots=True)
class StageAGenerationRecord:
    admitted: bool = True
    outcome: GenerationOutcome = "valid"
    strict_schema_requested: bool = False
    schema_validated: bool = False
    attempts: int = 1
    rejection_code: str = ""


@dataclass(frozen=True, slots=True)
class _ChunkObservation:
    origin_id: str
    has_fallback_meta: bool
    has_output_delta: bool
    text_delta: str
    has_refusal_delta: bool
    is_terminal: bool


def compute_stage_a_generation_metrics(records: Sequence[StageAGenerationRecord]) -> Mapping[str, object]:
    admitted: Final = tuple(r for r in records if r.admitted)
    rejected: Final = tuple(r for r in records if not r.admitted)
    n_total: Final = len(admitted)
    rej_by_code: Final[dict[str, int]] = {}  # mutable-ok: counts pre-admission rejections by error code
    for rec in rejected:
        key = rec.rejection_code or "unspecified"
        rej_by_code[key] = rej_by_code.get(key, 0) + 1

    strict_records: Final = tuple(r for r in admitted if r.strict_schema_requested)
    strict_total: Final = len(strict_records)
    strict_usable: Final = sum(
        1 for r in strict_records if r.schema_validated and r.outcome in _BUSINESS_VALID_OUTCOMES
    )
    if n_total == 0:
        return MappingProxyType(
            {
                "logical_generations": 0,
                "pre_admission_rejections": len(rejected),
                "pre_admission_rejections_by_code": MappingProxyType(rej_by_code),
                "technical_completion_rate": "N/A",
                "business_valid_answer_rate": "N/A",
                "refusal_rate": "N/A",
                "structured_usability_rate": "N/A",
                "pending_count": 0,
                "total_attempts": 0,
            }
        )

    tech_completed: Final = sum(1 for r in admitted if r.outcome in _COMPLETION_OUTCOMES)
    business_valid: Final = sum(1 for r in admitted if r.outcome in _BUSINESS_VALID_OUTCOMES)
    refusals: Final = sum(1 for r in admitted if r.outcome == "refusal")
    pending: Final = sum(1 for r in admitted if r.outcome == "pending")
    return MappingProxyType(
        {
            "logical_generations": n_total,
            "pre_admission_rejections": len(rejected),
            "pre_admission_rejections_by_code": MappingProxyType(rej_by_code),
            "technical_completion_rate": tech_completed / n_total,
            "business_valid_answer_rate": business_valid / n_total,
            "refusal_rate": refusals / n_total,
            "structured_usability_rate": (strict_usable / strict_total) if strict_total > 0 else "N/A",
            "pending_count": pending,
            "total_attempts": sum(max(r.attempts, 1) for r in admitted),
        }
    )


def _field_of(obj: object, name: str) -> object:
    mapped: Final = as_str_mapping(obj)
    if mapped is not None:
        return mapped.get(name)
    return getattr(obj, name, None)


def _record_outcome_on_logging_obj(logging_obj: object, details: Mapping[str, object]) -> None:
    if logging_obj is None:
        return
    call_details: Final = getattr(logging_obj, "model_call_details", None)
    if is_str_keyed_dict(call_details):
        call_details["stage_a_outcome"] = dict(details)


def _is_native_refusal(route_type: str, response: object) -> bool:
    if route_type == "acompletion":
        for choice in as_object_list(_field_of(response, "choices")) or ():
            msg = _field_of(choice, "message")
            refusal = _field_of(msg, "refusal")
            if isinstance(refusal, str) and refusal.strip():
                return True
        return False

    for item in as_object_list(_field_of(response, "output")) or ():
        for blk in as_object_list(_field_of(item, "content")) or ():
            if _field_of(blk, "type") == "refusal":
                ref_val = _field_of(blk, "refusal")
                if isinstance(ref_val, str) and ref_val.strip():
                    return True
    return False


def _extract_visible_text(route_type: str, response: object) -> str:
    if route_type == "acompletion":
        choices: Final = as_object_list(_field_of(response, "choices")) or ()
        if not choices:
            return ""
        content: Final = _field_of(_field_of(choices[0], "message"), "content")
        return content if isinstance(content, str) else ""

    parts: Final[list[str]] = []  # mutable-ok: collects Responses visible output text fragments
    for item in as_object_list(_field_of(response, "output")) or ():
        if _field_of(item, "type") != "message":
            continue
        for blk in as_object_list(_field_of(item, "content")) or ():
            if _field_of(blk, "type") in {"output_text", "text", None}:
                txt = _field_of(blk, "text")
                if isinstance(txt, str):
                    parts.append(txt)
    if not parts:
        direct_ot: Final = _field_of(response, "output_text")
        if isinstance(direct_ot, str):
            return direct_ot
    return "".join(parts)


def _has_caller_tool_calls(route_type: str, response: object) -> bool:
    if route_type == "acompletion":
        for choice in as_object_list(_field_of(response, "choices")) or ():
            if _field_of(choice, "finish_reason") == "tool_calls":
                return True
            msg = _field_of(choice, "message")
            if as_object_list(_field_of(msg, "tool_calls")) or _field_of(msg, "function_call") is not None:
                return True
        return False
    return any(
        _field_of(item, "type") in {"function_call", "custom_tool_call"}
        for item in as_object_list(_field_of(response, "output")) or ()
    )


def _is_incomplete_length_exhausted(route_type: str, response: object, visible_text: str) -> bool:
    if visible_text.strip():
        return False
    if route_type == "acompletion":
        choices: Final = as_object_list(_field_of(response, "choices")) or ()
        return bool(choices) and _field_of(choices[0], "finish_reason") == "length"
    if _field_of(response, "status") == "incomplete":
        return True
    details: Final = _field_of(response, "incomplete_details")
    return _field_of(details, "reason") == "max_output_tokens"


def _format_safe_schema_error(exc: jsonschema.ValidationError) -> str:
    path_text: Final = "/".join(str(part) for part in exc.absolute_path) or "<root>"
    validator_name: Final = str(exc.validator or "schema")
    return f"field '{path_text}' failed '{validator_name}' constraint"


def _validate_strict_schema_text(text: str, schema_spec: StageASchemaSpec) -> None:
    try:
        parsed: Final[object] = json_loaded(text)
    except ValueError:
        raise_stage_a_http_error(
            code="schema_post_restore_validation_failed",
            message="Structured output is not valid JSON after restoration",
            param=schema_spec.source_param,
            status_code=422,
        )
    try:
        jsonschema.validate(instance=parsed, schema=dict(schema_spec.schema))
    except jsonschema.ValidationError as exc:
        raise_stage_a_http_error(
            code="schema_post_restore_validation_failed",
            message=f"Structured output violated JSON Schema '{schema_spec.name}' after restoration ({_format_safe_schema_error(exc)})",
            param=schema_spec.source_param,
            status_code=422,
        )


def finalize_stage_a_non_streaming_response(
    *,
    route_type: str,
    data: object,
    response: object,
    logging_obj: object = None,
    general_settings: object = None,
    llm_router: object = None,
) -> object:
    data_map: Final = as_str_mapping(data)
    if route_type not in _STAGE_A_ROUTES or data_map is None or data_map.get("_stage_a_protocol_active") is not True:
        return response

    gs_map: Final = as_str_mapping(general_settings)
    route_ctx: Final = resolve_target_provider_and_boundary(data_map, llm_router)
    meta: Final = as_str_mapping(data_map.get("metadata")) or {}
    scope: Final = str(meta.get("tenant_id") or meta.get("user_api_key_team_id") or "global")
    attach_reasoning_provenance_to_response(
        response,
        provider=route_ctx.provider,
        boundary=route_ctx.boundary,
        scope=scope,
        secret_key=reasoning_hmac_key(gs_map),
    )

    if _is_native_refusal(route_type, response):
        _record_outcome_on_logging_obj(
            logging_obj,
            {
                "technical_status": "completed",
                "outcome": "refusal",
                "counts_as_technical_completion": True,
                "counts_as_business_valid": False,
            },
        )
        return response

    visible_text: Final = _extract_visible_text(route_type, response)
    if _is_incomplete_length_exhausted(route_type, response, visible_text):
        _record_outcome_on_logging_obj(
            logging_obj,
            {
                "technical_status": "incomplete",
                "outcome": "incomplete_length",
                "counts_as_technical_completion": False,
                "counts_as_business_valid": False,
            },
        )
        return response

    if _has_caller_tool_calls(route_type, response):
        _record_outcome_on_logging_obj(
            logging_obj,
            {
                "technical_status": "completed",
                "outcome": "valid",
                "tool_execution": "caller_executed_only",
                "counts_as_technical_completion": True,
                "counts_as_business_valid": True,
            },
        )
        return response

    raw_spec: Final = data_map.get("_stage_a_schema_spec")
    if isinstance(raw_spec, StageASchemaSpec) and raw_spec.strict:
        _validate_strict_schema_text(visible_text, raw_spec)
        _record_outcome_on_logging_obj(
            logging_obj,
            {
                "technical_status": "completed",
                "outcome": "valid",
                "schema_validated": True,
                "counts_as_technical_completion": True,
                "counts_as_business_valid": True,
            },
        )
    return response


def _chunk_payload_from_raw(chunk: object) -> object:
    text: Final[str | None] = (
        chunk.decode("utf-8", errors="replace")
        if isinstance(chunk, bytes)
        else (chunk if isinstance(chunk, str) else None)
    )
    if text is None:
        return chunk
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload = stripped[5:].lstrip()
        if payload == "[DONE]":
            return {"_stage_a_done": True}
        if not payload:
            continue
        try:
            return json_loaded(payload)
        except ValueError:
            continue
    return chunk


def _observe_responses_payload(payload: object) -> _ChunkObservation:
    ev_type: Final = str(_field_of(payload, "type") or "")
    resp_obj: Final = _field_of(payload, "response")
    origin_id: Final = str(_field_of(resp_obj, "id") or _field_of(payload, "item_id") or "")
    is_term: Final = ev_type in _RESPONSES_TERMINAL_EVENTS
    if ev_type == "response.output_text.delta":
        delta: Final = _field_of(payload, "delta")
        txt: Final = delta if isinstance(delta, str) else ""
        return _ChunkObservation(origin_id, False, bool(txt), txt, False, is_term)
    if ev_type == "response.refusal.delta":
        return _ChunkObservation(origin_id, False, True, "", True, is_term)
    has_delta: Final = ev_type in {
        "response.function_call_arguments.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    }
    return _ChunkObservation(origin_id, False, has_delta, "", False, is_term)


def _observe_chat_payload(payload: object) -> _ChunkObservation:
    if _field_of(payload, "_stage_a_done") is True:
        return _ChunkObservation("", False, False, "", False, True)
    hp: Final = as_str_mapping(_field_of(payload, "_hidden_params")) or {}
    headers: Final = as_str_mapping(hp.get("additional_headers")) or {}
    fallbacks: Final = str(headers.get("x-litellm-attempted-fallbacks") or "").strip()
    has_fb: Final = fallbacks.isdigit() and int(fallbacks) > 0
    origin_id: Final = str(_field_of(payload, "id") or "")
    choices: Final = as_object_list(_field_of(payload, "choices")) or ()
    text_parts: Final[list[str]] = []  # mutable-ok: accumulates delta content across choices
    has_refusal = False  # rebind-ok: tracks refusal delta across choices
    has_other_output = False  # rebind-ok: tracks tool/reasoning delta across choices
    is_term = False  # rebind-ok: tracks finish_reason signal across choices
    for choice in choices:
        if _field_of(choice, "finish_reason") is not None:
            is_term = True
        delta = _field_of(choice, "delta")
        content = _field_of(delta, "content")
        if isinstance(content, str) and content:
            text_parts.append(content)
        refusal = _field_of(delta, "refusal")
        if isinstance(refusal, str) and refusal:
            has_refusal = True
        if (
            as_object_list(_field_of(delta, "tool_calls"))
            or _field_of(delta, "function_call") is not None
            or _field_of(delta, "reasoning_content") is not None
        ):
            has_other_output = True
    combined: Final = "".join(text_parts)
    has_out: Final = bool(combined) or has_refusal or has_other_output
    return _ChunkObservation(origin_id, has_fb, has_out, combined, has_refusal, is_term)


def _observe_stream_chunk(chunk: object, *, responses_stream: bool) -> _ChunkObservation:
    payload: Final = _chunk_payload_from_raw(chunk)
    return _observe_responses_payload(payload) if responses_stream else _observe_chat_payload(payload)


def _build_stream_failure_frame(*, responses_stream: bool, code: str, message: str) -> bytes:
    if responses_stream:
        event: Final[Mapping[str, object]] = {
            "type": "response.failed",
            "response": {
                "id": f"resp_{uuid.uuid4().hex}",
                "object": "response",
                "created_at": int(time.time()),
                "status": "failed",
                "output": [],
                "error": {"code": code, "message": message},
            },
        }
        return f"event: response.failed\ndata: {json.dumps(event, separators=(',', ':'))}\n\n".encode()
    chat_err: Final = {
        "error": {
            "message": message,
            "type": "upstream_stream_error",
            "param": None,
            "code": code,
        }
    }
    return f"event: error\ndata: {json.dumps(chat_err, separators=(',', ':'))}\n\n".encode()


def _is_spliced_fallback(output_locked: bool, locked_origin: str, obs: _ChunkObservation) -> bool:
    if not output_locked:
        return False
    if obs.has_fallback_meta:
        return True
    return bool(locked_origin) and bool(obs.origin_id) and obs.origin_id != locked_origin


def _mark_skip_openai_done(request_data: dict[str, object]) -> None:  # mutable-ok: marks failed stream flag
    request_data["_litellm_skip_openai_stream_done"] = True  # rebind-ok: suppresses [DONE] after mid-stream failure


async def _run_buffered_schema_stream(
    *,
    stream: AsyncIterable[object],
    request_data: dict[str, object],  # mutable-ok: marks skip_openai_stream_done on failure
    responses_stream: bool,
    schema_spec: StageASchemaSpec,
) -> AsyncGenerator[object, None]:
    buffered: Final[list[object]] = []  # mutable-ok: buffers chunks until post-restore schema validates
    text_parts: Final[list[str]] = []  # mutable-ok: accumulates restored JSON string deltas
    output_locked = False  # rebind-ok: latched after first assistant/tool delta
    locked_origin = ""  # rebind-ok: latched attempt id
    saw_terminal = False  # rebind-ok: latched on completion signal
    saw_refusal = False  # rebind-ok: latched on refusal delta

    try:
        async for chunk in stream:
            obs = _observe_stream_chunk(chunk, responses_stream=responses_stream)
            if _is_spliced_fallback(output_locked, locked_origin, obs):
                _mark_skip_openai_done(request_data)
                yield _build_stream_failure_frame(
                    responses_stream=responses_stream,
                    code="stream_splicing_blocked",
                    message="Mid-stream fallback splicing after partial output delivery is prohibited",
                )
                return
            if not locked_origin and obs.origin_id:
                locked_origin = obs.origin_id
            if obs.has_output_delta:
                output_locked = True
            if obs.text_delta:
                text_parts.append(obs.text_delta)
            if obs.has_refusal_delta:
                saw_refusal = True
            if obs.is_terminal:
                saw_terminal = True
            buffered.append(chunk)
    except Exception as exc:  # noqa: BLE001  # stream guard converts upstream interruption into protocol event
        _mark_skip_openai_done(request_data)
        yield _build_stream_failure_frame(
            responses_stream=responses_stream,
            code="stream_interrupted",
            message=str(exc) or "Upstream stream failed mid-response",
        )
        return

    if not saw_terminal:
        _mark_skip_openai_done(request_data)
        yield _build_stream_failure_frame(
            responses_stream=responses_stream,
            code="stream_interrupted",
            message="Upstream stream closed before emitting a completion signal",
        )
        return

    if not (saw_refusal and not text_parts):
        full_text: Final = "".join(text_parts)
        try:
            parsed: Final[object] = json_loaded(full_text)
            jsonschema.validate(instance=parsed, schema=dict(schema_spec.schema))
        except (ValueError, jsonschema.ValidationError) as exc:
            _mark_skip_openai_done(request_data)
            err_detail: Final = (
                _format_safe_schema_error(exc)
                if isinstance(exc, jsonschema.ValidationError)
                else "invalid JSON syntax after restoration"
            )
            yield _build_stream_failure_frame(
                responses_stream=responses_stream,
                code="schema_post_restore_validation_failed",
                message=f"Buffered stream output violated strict JSON Schema ({err_detail})",
            )
            return

    for out_chunk in buffered:
        yield out_chunk


async def _run_passthrough_guarded_stream(
    *,
    stream: AsyncIterable[object],
    request_data: dict[str, object],  # mutable-ok: marks skip_openai_stream_done on failure
    responses_stream: bool,
) -> AsyncGenerator[object, None]:
    output_locked = False  # rebind-ok: latched after first assistant/tool delta
    locked_origin = ""  # rebind-ok: latched attempt id
    saw_terminal = False  # rebind-ok: latched on completion signal

    try:
        async for chunk in stream:
            obs = _observe_stream_chunk(chunk, responses_stream=responses_stream)
            if _is_spliced_fallback(output_locked, locked_origin, obs):
                _mark_skip_openai_done(request_data)
                yield _build_stream_failure_frame(
                    responses_stream=responses_stream,
                    code="stream_splicing_blocked",
                    message="Mid-stream fallback splicing after partial output delivery is prohibited",
                )
                return
            if not locked_origin and obs.origin_id:
                locked_origin = obs.origin_id
            if obs.has_output_delta:
                output_locked = True
            if obs.is_terminal:
                saw_terminal = True
            yield chunk
    except Exception as exc:  # noqa: BLE001  # stream guard converts upstream interruption into protocol event
        _mark_skip_openai_done(request_data)
        yield _build_stream_failure_frame(
            responses_stream=responses_stream,
            code="stream_interrupted",
            message=str(exc) or "Upstream stream failed mid-response",
        )
        return

    if not saw_terminal:
        _mark_skip_openai_done(request_data)
        yield _build_stream_failure_frame(
            responses_stream=responses_stream,
            code="stream_interrupted",
            message="Upstream stream closed before emitting a completion signal",
        )


def wrap_stage_a_streaming_iterator(
    *,
    stream: AsyncIterable[object],
    request_data: dict[str, object],  # mutable-ok: marks skip_openai_stream_done on failure
    responses_stream: bool,
) -> AsyncGenerator[object, None]:
    raw_spec: Final = request_data.get("_stage_a_schema_spec")
    buffered_mode: Final = request_data.get("_stage_a_buffered_schema") is True and isinstance(
        raw_spec, StageASchemaSpec
    )
    if buffered_mode and isinstance(raw_spec, StageASchemaSpec):
        return _run_buffered_schema_stream(
            stream=stream,
            request_data=request_data,
            responses_stream=responses_stream,
            schema_spec=raw_spec,
        )
    return _run_passthrough_guarded_stream(
        stream=stream,
        request_data=request_data,
        responses_stream=responses_stream,
    )

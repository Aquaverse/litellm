from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RecognizerResultProtocol
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
from litellm.proxy.stage_a_protocol import (
    StageAGenerationRecord,
    compute_stage_a_generation_metrics,
    enforce_stage_a_raw_body_precheck,
    enforce_stage_a_resolved_pre_call,
    finalize_stage_a_non_streaming_response,
    get_stage_a_support_matrix,
    reasoning_ciphertext_sha256,
    reasoning_hmac_key,
    sign_reasoning_token,
    wrap_stage_a_streaming_iterator,
)
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import (
    MidStreamFallbackError,
    StreamAttempt,
    _mid_stream_continuation_eligible,
)


@dataclass(frozen=True, slots=True)
class _StubResult:
    start: int
    end: int
    entity_type: str
    score: float


class _StubAnalyzer:
    def __init__(self, ner_phrases: Mapping[str, str] | None = None) -> None:
        self._regex: Final = RegexFallbackAnalyzer()
        self._ner_phrases: Final[Mapping[str, str]] = ner_phrases or {}

    def analyze(
        self,
        *,
        text: str,
        language: str,
        score_threshold: float,
        entities: list[str],
    ) -> Sequence[RecognizerResultProtocol]:
        found: Final[list[RecognizerResultProtocol]] = list(  # mutable-ok: builds synthetic recognizer hits
            self._regex.analyze(
                text=text,
                language=language,
                score_threshold=score_threshold,
                entities=entities,
            )
        )
        allowed: Final = frozenset(entities)
        for phrase, entity_type in self._ner_phrases.items():
            if entity_type not in allowed:
                continue
            cursor = 0  # rebind-ok: searches next match offset
            while (pos := text.find(phrase, cursor)) >= 0:
                found.append(_StubResult(pos, pos + len(phrase), entity_type, 0.95))
                cursor = pos + len(phrase)
        return tuple(found)


class _StubLoggingObj:
    def __init__(self) -> None:
        self.model_call_details: Final[dict[str, object]] = {}  # mutable-ok: captures Stage A telemetry


class _StubRouter:
    def __init__(self, deployments: Sequence[Mapping[str, object]]) -> None:
        self._deployments: Final = tuple(deployments)

    def get_model_list(self) -> tuple[Mapping[str, object], ...]:
        return self._deployments


def _stage_a_headers() -> Mapping[str, str]:
    return {"x-litellm-stage-a-protocol": "true"}


def test_support_matrix_and_parameter_allowlist_enforcement() -> None:
    matrix: Final = get_stage_a_support_matrix()
    assert matrix["stage"] == "A"
    assert matrix["stateless_responses"] is True
    assert "store" in matrix["responses"]["supported_params"]
    assert "previous_response_id" in matrix["responses"]["supported_params"]
    assert "unsupported_parameter" in matrix["errors"]
    assert "stateful_responses_unsupported" in matrix["errors"]

    valid_chat: dict[str, object] = {  # mutable-ok: Stage A precheck mutates normalized flags
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Call tool"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        "tool_choice": "auto",
    }
    enforce_stage_a_raw_body_precheck(route_type="acompletion", data=valid_chat, headers=_stage_a_headers())
    assert valid_chat["drop_params"] is False
    assert valid_chat["_stage_a_protocol_active"] is True

    valid_responses: dict[str, object] = {  # mutable-ok: Stage A precheck pins store=False
        "model": "gpt-4o",
        "input": "Hello",
        "include": ["reasoning.encrypted_content"],
        "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
    }
    enforce_stage_a_raw_body_precheck(route_type="aresponses", data=valid_responses, headers=_stage_a_headers())
    assert valid_responses["store"] is False

    stateful_cases: Final = (
        {"model": "gpt-4o", "input": "Hi", "store": True},
        {"model": "gpt-4o", "input": "Hi", "previous_response_id": "resp_123"},
        {"model": "gpt-4o", "input": "Hi", "previous_response_id": ""},
        {"model": "gpt-4o", "input": "Hi", "background": True},
        {"model": "gpt-4o", "input": "Hi", "conversation": "conv_1"},
    )
    for bad_req in stateful_cases:
        data_copy = dict(bad_req)
        with pytest.raises(HTTPException) as exc_info:
            enforce_stage_a_raw_body_precheck(route_type="aresponses", data=data_copy, headers=_stage_a_headers())
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["error"]["code"] == "stateful_responses_unsupported"

    invalid_cases: Final = (
        ("acompletion", {"model": "gpt-4o", "messages": [], "unknown_field": 1}, "unsupported_parameter"),
        (
            "acompletion",
            {"model": "gpt-4o", "messages": [], "extra_body": {"unexpected": 1}},
            "unsupported_parameter",
        ),
        ("aresponses", {"model": "gpt-4o", "input": "Hi", "extra_top": True}, "unsupported_parameter"),
        ("acompletion", {"model": "gpt-4o", "messages": [], "drop_params": True}, "silent_drop_params_prohibited"),
        (
            "aresponses",
            {"model": "gpt-4o", "input": "Hi", "tools": [{"type": "web_search_preview"}]},
            "hosted_server_tool_unsupported_in_stage_a",
        ),
        (
            "acompletion",
            {"model": "gpt-4o", "messages": [], "tools": [{"type": "mcp"}]},
            "hosted_server_tool_unsupported_in_stage_a",
        ),
    )
    for rtype, bad_body, expected_code in invalid_cases:
        mutable_body = dict(bad_body)
        with pytest.raises(HTTPException) as bad_exc:
            enforce_stage_a_raw_body_precheck(route_type=rtype, data=mutable_body, headers=_stage_a_headers())
        assert bad_exc.value.status_code == 400
        assert bad_exc.value.detail["error"]["code"] == expected_code

    tool_resp: Final = {
        "id": "chatcmpl-tool-1",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "tc_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                    ],
                },
            }
        ],
    }
    log_obj: Final = _StubLoggingObj()
    returned_tool: Final = finalize_stage_a_non_streaming_response(
        route_type="acompletion",
        data=valid_chat,
        response=tool_resp,
        logging_obj=log_obj,
    )
    assert returned_tool == tool_resp
    assert log_obj.model_call_details["stage_a_outcome"]["tool_execution"] == "caller_executed_only"


@pytest.mark.asyncio
async def test_streaming_anti_splicing_truncation_and_error_events() -> None:
    req_data: dict[str, object] = {"model": "gpt-4o", "_stage_a_protocol_active": True}  # mutable-ok: stream flag sink

    async def broken_chat_stream() -> AsyncGenerator[object, None]:
        yield {"id": "att_1", "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}
        raise RuntimeError("upstream socket dropped")

    emitted_err: Final = [
        chunk
        async for chunk in wrap_stage_a_streaming_iterator(
            stream=broken_chat_stream(),
            request_data=req_data,
            responses_stream=False,
        )
    ]
    assert len(emitted_err) == 2
    assert isinstance(emitted_err[1], bytes)
    assert b'"code":"stream_interrupted"' in emitted_err[1]
    assert req_data["_litellm_skip_openai_stream_done"] is True

    trunc_req: dict[str, object] = {"model": "gpt-4o", "_stage_a_protocol_active": True}  # mutable-ok: stream state

    async def truncated_responses_stream() -> AsyncGenerator[object, None]:
        yield {"type": "response.created", "response": {"id": "resp_a"}}
        yield {"type": "response.output_text.delta", "item_id": "resp_a", "delta": "Partial"}

    trunc_out: Final = [
        chunk
        async for chunk in wrap_stage_a_streaming_iterator(
            stream=truncated_responses_stream(),
            request_data=trunc_req,
            responses_stream=True,
        )
    ]
    assert len(trunc_out) == 3
    assert isinstance(trunc_out[2], bytes)
    assert b"event: response.failed" in trunc_out[2]
    assert b'"code":"stream_interrupted"' in trunc_out[2]

    splice_req: dict[str, object] = {"model": "gpt-4o", "_stage_a_protocol_active": True}  # mutable-ok: stream state

    async def spliced_chat_stream() -> AsyncGenerator[object, None]:
        yield {"id": "att_1", "choices": [{"index": 0, "delta": {"content": "First attempt "}, "finish_reason": None}]}
        yield {"id": "att_2", "choices": [{"index": 0, "delta": {"content": "Spliced!"}, "finish_reason": "stop"}]}

    splice_out: Final = [
        chunk
        async for chunk in wrap_stage_a_streaming_iterator(
            stream=spliced_chat_stream(),
            request_data=splice_req,
            responses_stream=False,
        )
    ]
    assert len(splice_out) == 2
    assert isinstance(splice_out[1], bytes)
    assert b'"code":"stream_splicing_blocked"' in splice_out[1]
    assert b"Spliced!" not in b"".join(x if isinstance(x, bytes) else str(x).encode() for x in splice_out)

    class _FakeCore:
        enable_mid_stream_fallback_continuation = True

    attempt: Final = StreamAttempt(
        core=cast(RustCore, _FakeCore()),  # cast-ok: test stub exposing continuation flag
        op="acompletion",
        request={"model": "gpt-4o", "_stage_a_protocol_active": True},
        kwargs={},
        group="gpt-4o",
        order=0,
        depth=0,
        level=0,
        deployment_id="dep-1",
        attempted_retries=0,
    )
    mid_err: Final = MidStreamFallbackError(
        generated_content="partial",
        message="cut",
        llm_provider="openai",
        original_exception=RuntimeError("cut"),
        model="gpt-4o",
    )
    assert _mid_stream_continuation_eligible(attempt, mid_err, "dep-1") is False


@pytest.mark.asyncio
async def test_strict_schema_capability_post_restore_validation_and_buffered_streaming() -> None:
    incapable_router: Final = _StubRouter(
        [
            {
                "model_name": "no-schema-model",
                "litellm_params": {"model": "openai/legacy"},
                "model_info": {"supports_response_schema": False},
            }
        ]
    )
    incapable_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "no-schema-model",
        "messages": [{"role": "user", "content": "Return json"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "client_card",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "maxLength": 6}},
                    "required": ["name"],
                },
            },
        },
    }
    with pytest.raises(HTTPException) as cap_exc:
        enforce_stage_a_resolved_pre_call(
            route_type="acompletion",
            data=incapable_req,
            llm_router=incapable_router,
            headers=_stage_a_headers(),
        )
    assert cap_exc.value.status_code == 400
    assert cap_exc.value.detail["error"]["code"] == "structured_output_capability_unsupported"

    capable_router: Final = _StubRouter(
        [
            {
                "model_name": "schema-model",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"supports_response_schema": True},
            }
        ]
    )
    unbuffered_stream_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "schema-model",
        "stream": True,
        "messages": [{"role": "user", "content": "Return json for Alice"}],
        "metadata": {"stage_a_pii_restore_active": True},
        "response_format": incapable_req["response_format"],
    }
    with pytest.raises(HTTPException) as buf_exc:
        enforce_stage_a_resolved_pre_call(
            route_type="acompletion",
            data=unbuffered_stream_req,
            llm_router=capable_router,
            headers=_stage_a_headers(),
        )
    assert buf_exc.value.status_code == 400
    assert buf_exc.value.detail["error"]["code"] == "schema_restore_buffering_required"

    cfg: Final = LocalPresidioConfig.from_env(
        {"pii_replace_enable": "true", "show_replacements": False, "audit_fail_closed": False}
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice Vance": "PERSON"})),
    )
    user: Final = UserAPIKeyAuth(api_key="test-key")

    schema_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "schema-model",
        "messages": [{"role": "user", "content": "Format record for Alice Vance"}],
        "metadata": {"session_id": "sess-schema-1", "stage_a_pii_restore_active": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "short_name_schema",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "maxLength": 6}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        },
    }
    enforce_stage_a_resolved_pre_call(
        route_type="acompletion",
        data=schema_req,
        llm_router=capable_router,
        headers=_stage_a_headers(),
    )
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=schema_req)
    cand_keys: Final = guardrail._state_store.candidate_restore_keys(schema_req, create=False)
    for k in cand_keys:
        if k in guardrail._state_store._restore_maps:
            guardrail._state_store._restore_maps[k]["Eva"] = "Alice Vance"
    rmap_only_short = {"Eva": "Alice Vance"}
    schema_req2: dict[str, object] = {  # mutable-ok: validates non-streaming schema post-restore failure
        "model": "schema-model",
        "response_format": schema_req["response_format"],
    }
    enforce_stage_a_resolved_pre_call(
        route_type="acompletion",
        data=schema_req2,
        llm_router=capable_router,
        headers=_stage_a_headers(),
    )
    broken_after_restore: Final = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps({"name": rmap_only_short["Eva"]})},
            }
        ]
    }
    with pytest.raises(HTTPException) as post_exc:
        finalize_stage_a_non_streaming_response(
            route_type="acompletion",
            data=schema_req2,
            response=broken_after_restore,
        )
    assert post_exc.value.status_code == 422
    assert post_exc.value.detail["error"]["code"] == "schema_post_restore_validation_failed"

    buffered_req: dict[str, object] = {  # mutable-ok: tests explicitly buffered streaming schema validation
        "model": "schema-model",
        "stream": True,
        "messages": [{"role": "user", "content": "Format name"}],
        "metadata": {"stage_a_pii_restore_active": True, "stage_a_buffered_schema_validation": True},
        "response_format": schema_req["response_format"],
    }
    enforce_stage_a_resolved_pre_call(
        route_type="acompletion",
        data=buffered_req,
        llm_router=capable_router,
        headers=_stage_a_headers(),
    )
    assert buffered_req["_stage_a_buffered_schema"] is True

    async def bad_stream() -> AsyncGenerator[object, None]:
        yield {
            "id": "s1",
            "choices": [{"index": 0, "delta": {"content": '{"name":"TooLongNameForMaxLen"}'}, "finish_reason": None}],
        }
        yield {"id": "s1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

    buf_bad_out: Final = [
        chunk
        async for chunk in wrap_stage_a_streaming_iterator(
            stream=bad_stream(),
            request_data=buffered_req,
            responses_stream=False,
        )
    ]
    assert len(buf_bad_out) == 1
    assert isinstance(buf_bad_out[0], bytes)
    assert b"TooLongNameForMaxLen" not in buf_bad_out[0]
    assert b'"code":"schema_post_restore_validation_failed"' in buf_bad_out[0]

    async def good_stream() -> AsyncGenerator[object, None]:
        yield {"id": "s2", "choices": [{"index": 0, "delta": {"content": '{"name":"Eva"}'}, "finish_reason": None}]}
        yield {"id": "s2", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

    buf_good_out: Final = [
        chunk
        async for chunk in wrap_stage_a_streaming_iterator(
            stream=good_stream(),
            request_data=dict(buffered_req),
            responses_stream=False,
        )
    ]
    assert len(buf_good_out) == 2


def test_refusal_separation_and_d07_generation_metrics() -> None:
    req_data: dict[str, object] = {  # mutable-ok: strict schema request receiving native refusal
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Sensitive task"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "strict_out", "strict": True, "schema": {"type": "object", "required": ["answer"]}},
        },
    }
    enforce_stage_a_resolved_pre_call(route_type="acompletion", data=req_data, headers=_stage_a_headers())
    native_refusal: Final = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": None, "refusal": "I cannot assist with that request."},
            }
        ]
    }
    log_obj: Final = _StubLoggingObj()
    out: Final = finalize_stage_a_non_streaming_response(
        route_type="acompletion",
        data=req_data,
        response=native_refusal,
        logging_obj=log_obj,
    )
    assert out == native_refusal
    assert log_obj.model_call_details["stage_a_outcome"] == {
        "technical_status": "completed",
        "outcome": "refusal",
        "counts_as_technical_completion": True,
        "counts_as_business_valid": False,
    }

    records: Final = (
        StageAGenerationRecord(
            admitted=True, outcome="valid", strict_schema_requested=True, schema_validated=True, attempts=2
        ),
        StageAGenerationRecord(admitted=True, outcome="refusal", strict_schema_requested=True, schema_validated=False),
        StageAGenerationRecord(admitted=True, outcome="incomplete_length"),
        StageAGenerationRecord(admitted=True, outcome="stream_interrupted"),
        StageAGenerationRecord(admitted=False, rejection_code="stateful_responses_unsupported"),
    )
    metrics: Final = compute_stage_a_generation_metrics(records)
    assert metrics["logical_generations"] == 4
    assert metrics["pre_admission_rejections"] == 1
    assert metrics["technical_completion_rate"] == pytest.approx(0.5)
    assert metrics["business_valid_answer_rate"] == pytest.approx(0.25)
    assert metrics["refusal_rate"] == pytest.approx(0.25)
    assert metrics["structured_usability_rate"] == pytest.approx(0.5)
    empty_metrics: Final = compute_stage_a_generation_metrics(())
    assert empty_metrics["technical_completion_rate"] == "N/A"


@pytest.mark.asyncio
async def test_reasoning_provenance_tamper_cross_provider_and_exhaustion() -> None:
    key: Final = reasoning_hmac_key({"reasoning_hmac_key": "stage-a-test-hmac-key"})
    settings: Final = {"reasoning_hmac_key": "stage-a-test-hmac-key", "stage_a_protocol_convergence": True}
    router: Final = _StubRouter(
        [
            {
                "model_name": "openai-reasoner",
                "litellm_params": {
                    "model": "openai/o3",
                    "custom_llm_provider": "openai",
                    "encrypted_content_boundary": "org-a",
                },
            },
            {
                "model_name": "anthropic-reasoner",
                "litellm_params": {
                    "model": "anthropic/claude-3-7-sonnet",
                    "custom_llm_provider": "anthropic",
                    "encrypted_content_boundary": "org-b",
                },
            },
        ]
    )

    cipher: Final = "enc_v1_Alice_Vance_" + "opaque_cipher_blob"
    outbound_resp: dict[str, object] = {  # mutable-ok: simulated Responses response carrying encrypted_content
        "id": "resp_r1",
        "output": [{"type": "reasoning", "id": "rs_1", "encrypted_content": cipher}],
    }
    init_req: dict[str, object] = {  # mutable-ok: initial Responses request context
        "model": "openai-reasoner",
        "input": "Reason step by step",
        "reasoning": {"effort": "medium"},
        "metadata": {"tenant_id": "tenant-1", "encrypted_content_boundary": "org-a"},
        "_stage_a_protocol_active": True,
    }
    finalize_stage_a_non_streaming_response(
        route_type="aresponses",
        data=init_req,
        response=outbound_resp,
        general_settings=settings,
        llm_router=router,
    )
    prov: Final = outbound_resp["reasoning_provenance"]
    assert isinstance(prov, dict)
    sha: Final = reasoning_ciphertext_sha256(cipher)
    assert sha in prov

    cfg: Final = LocalPresidioConfig.from_env({"pii_replace_enable": "true", "audit_fail_closed": False})
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice Vance": "PERSON"})),
    )
    user: Final = UserAPIKeyAuth(api_key="test-key")
    same_provider_req: dict[str, object] = {  # mutable-ok: multi-turn Responses replay
        "model": "openai-reasoner",
        "input": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": cipher},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Continue for Alice Vance"}],
            },
        ],
        "metadata": {
            "tenant_id": "tenant-1",
            "encrypted_content_boundary": "org-a",
            "reasoning_provenance": dict(prov),
        },
    }
    enforce_stage_a_resolved_pre_call(
        route_type="aresponses",
        data=same_provider_req,
        llm_router=router,
        general_settings=settings,
    )
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=same_provider_req, call_type="aresponses")
    assert same_provider_req["input"][0]["encrypted_content"] == cipher
    assert "Alice Vance" not in same_provider_req["input"][1]["content"][0]["text"]
    assert same_provider_req["metadata"]["_stage_a_forbid_silent_reasoning_strip"] is True

    tampered_req: dict[str, object] = {  # mutable-ok: tampered encrypted_content replay
        "model": "openai-reasoner",
        "input": [{"type": "reasoning", "id": "rs_1", "encrypted_content": f"{cipher}_edited"}],
        "metadata": {
            "tenant_id": "tenant-1",
            "encrypted_content_boundary": "org-a",
            "reasoning_provenance": dict(prov),
        },
    }
    with pytest.raises(HTTPException) as tamp_exc:
        enforce_stage_a_resolved_pre_call(
            route_type="aresponses",
            data=tampered_req,
            llm_router=router,
            general_settings=settings,
        )
    assert tamp_exc.value.status_code == 400
    assert tamp_exc.value.detail["error"]["code"] == "reasoning_signature_tampered"

    cross_prov_req: dict[str, object] = {  # mutable-ok: cross-provider replay attempt
        "model": "anthropic-reasoner",
        "input": [{"type": "reasoning", "id": "rs_1", "encrypted_content": cipher}],
        "metadata": {
            "tenant_id": "tenant-1",
            "reasoning_provenance": {
                sha: sign_reasoning_token(
                    ciphertext=cipher, provider="openai", boundary="org-a", scope="tenant-1", secret_key=key
                )
            },
        },
    }
    with pytest.raises(HTTPException) as cross_exc:
        enforce_stage_a_resolved_pre_call(
            route_type="aresponses",
            data=cross_prov_req,
            llm_router=router,
            general_settings=settings,
        )
    assert cross_exc.value.status_code == 400
    assert cross_exc.value.detail["error"]["code"] == "reasoning_provider_incompatible"

    unprovenanced_req: dict[str, object] = {  # mutable-ok: opaque redacted_thinking without provenance
        "model": "anthropic-reasoner",
        "messages": [
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque_blob_123"}]},
            {"role": "user", "content": "Next"},
        ],
    }
    with pytest.raises(HTTPException) as unp_exc:
        enforce_stage_a_resolved_pre_call(
            route_type="acompletion",
            data=unprovenanced_req,
            llm_router=router,
            general_settings=settings,
        )
    assert unp_exc.value.status_code == 400
    assert unp_exc.value.detail["error"]["code"] == "reasoning_ciphertext_unverifiable"

    exhausted_resp: Final = {
        "id": "resp_exhaust",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning", "id": "rs_ex", "summary": []}],
        "usage": {"output_tokens": 512, "output_tokens_details": {"reasoning_tokens": 512}},
    }
    exhaust_log: Final = _StubLoggingObj()
    exhaust_out: Final = finalize_stage_a_non_streaming_response(
        route_type="aresponses",
        data=init_req,
        response=exhausted_resp,
        logging_obj=exhaust_log,
        general_settings=settings,
    )
    assert exhaust_out["status"] == "incomplete"
    assert exhaust_out["usage"]["output_tokens_details"]["reasoning_tokens"] == 512
    assert exhaust_log.model_call_details["stage_a_outcome"]["outcome"] == "incomplete_length"

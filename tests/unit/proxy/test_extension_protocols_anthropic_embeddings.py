from __future__ import annotations

import asyncio
import datetime
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Final

import pytest
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import anthropic_response
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    _sync_post_hook_logged_inputs,
)
from litellm.proxy.extension_protocols import (
    enforce_extension_protocol_raw_precheck,
    enforce_extension_protocol_resolved_pre_call,
    get_extension_protocol_support_matrix,
    is_extension_protocol_enabled,
    maybe_wrap_anthropic_sse_stream,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    DetectedEntity,
    RecognizerResultProtocol,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
from litellm.proxy.spend_tracking.input_tokens import count_input_tokens, count_input_tokens_for_model
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router


class _StubPiiAnalyzer:
    """Deterministic analyzer combining regex rules with named synthetic test phrases."""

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
        found: Final[list[RecognizerResultProtocol]] = list(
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
            cursor = 0
            while (pos := text.find(phrase, cursor)) >= 0:
                found.append(DetectedEntity(pos, pos + len(phrase), entity_type, 0.92))
                cursor = pos + len(phrase)
        return tuple(found)


def _synthetic_l4_secret() -> str:
    prefix: Final = "s" + "k"
    return f"{prefix}-proj-9z8y7x6w5v4u3t2s1r0q"


def _make_request(body: Mapping[str, object], headers: Mapping[str, str] | None = None) -> Request:
    raw_body: Final = json.dumps(body).encode("utf-8")
    raw_headers: Final = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {"x-litellm-extension-protocol": "true"}).items()
    ]

    async def _receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw_body, "more_body": False}

    req: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "headers": raw_headers,
            "query_string": b"",
        },
        receive=_receive,
    )
    return req


def test_support_matrix_exposes_messages_and_embeddings_contracts() -> None:
    matrix: Final = get_extension_protocol_support_matrix()
    messages_spec: Final = as_str_mapping(matrix.get("anthropic_messages"))
    embeddings_spec: Final = as_str_mapping(matrix.get("embeddings"))
    errors_spec: Final = as_str_mapping(matrix.get("errors"))

    assert messages_spec is not None
    assert messages_spec["route"] == "/v1/messages"
    assert "system" in str(messages_spec["supported_params"])
    assert "tool_use" in str(messages_spec["content_block_types"])
    assert "tool_result" in str(messages_spec["content_block_types"])
    assert messages_spec["native_sse_error_event"] is True
    assert messages_spec["cross_attempt_splicing_allowed"] is False

    assert embeddings_spec is not None
    assert embeddings_spec["route"] == "/v1/embeddings"
    assert "dimensions" in str(embeddings_spec["supported_params"])
    assert embeddings_spec["capability_precheck"] is True

    assert errors_spec is not None
    assert "unsupported_content_block" in errors_spec
    assert "stream_splicing_blocked" in errors_spec
    assert "unsupported_embedding_dimensions" in errors_spec


def test_anthropic_messages_admits_native_blocks_without_openai_conversion() -> None:
    payload: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 2048,
        "system": [{"type": "text", "text": "Respond accurately."}],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [
            {
                "name": "lookup_user",
                "description": "Look up customer contact details",
                "input_schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "lookup_user"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this brief and inspect the screenshot."},
                    {
                        "type": "document",
                        "title": "brief.txt",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Quarterly summary"},
                    },
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking tool input", "signature": "sig_abc123"},
                    {"type": "tool_use", "id": "toolu_01", "name": "lookup_user", "input": {"name": "Taylor"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "text", "text": "Verified user record"}],
                    }
                ],
            },
        ],
    }

    enforce_extension_protocol_raw_precheck(
        route_type="anthropic_messages",
        data=payload,
        general_settings={"extension_protocol_convergence": True},
    )
    enforce_extension_protocol_resolved_pre_call(
        route_type="anthropic_messages",
        data=payload,
        general_settings={"extension_protocol_convergence": True},
    )
    assert is_extension_protocol_enabled(payload) is True


@pytest.mark.parametrize(
    ("bad_updates", "expected_code"),
    [
        ({"response_format": {"type": "json_object"}}, "unsupported_parameter"),
        ({"stream_options": {"include_usage": True}}, "unsupported_parameter"),
        ({"drop_params": True}, "silent_drop_params_prohibited"),
        ({"system": [{"type": "image", "text": "nope"}]}, "invalid_anthropic_system"),
        (
            {"messages": [{"role": "system", "content": "OpenAI style system"}]},
            "invalid_anthropic_message",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "input_audio", "data": "abc"}]}]},
            "unsupported_content_block",
        ),
        (
            {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
            "hosted_server_tool_unsupported",
        ),
        (
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": '{"name": "raw"}'}
                        ],
                    }
                ]
            },
            "invalid_tool_definition",
        ),
        (
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"k": "v"}}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_unknown", "content": "ok"}],
                    },
                ]
            },
            "invalid_tool_result_block",
        ),
    ],
)
def test_anthropic_messages_rejects_unsupported_params_and_blocks_with_4xx(
    bad_updates: Mapping[str, object],
    expected_code: str,
) -> None:
    payload: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    payload.update(bad_updates)

    with pytest.raises(ProxyException) as exc_info:
        enforce_extension_protocol_raw_precheck(
            route_type="anthropic_messages",
            data=payload,
            general_settings={"extension_protocol_convergence": True},
        )
    assert exc_info.value.code == "400"
    assert exc_info.value.provider_specific_fields is not None
    assert exc_info.value.provider_specific_fields["error_code"] == expected_code


@pytest.mark.asyncio
async def test_anthropic_endpoint_returns_native_400_envelope_before_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_called = False

    async def _unexpected_process(*args: object, **kwargs: object) -> object:
        nonlocal upstream_called
        upstream_called = True
        return {}

    monkeypatch.setattr(ProxyBaseLLMRequestProcessing, "base_process_llm_request", _unexpected_process)
    req: Final = _make_request(
        {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 128,
            "unknown_vendor_flag": True,
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )
    resp: Final = Response()
    auth: Final = UserAPIKeyAuth(api_key="test-key")

    result: Final = await anthropic_response(fastapi_response=resp, request=req, user_api_key_dict=auth)
    assert upstream_called is False
    assert isinstance(result, JSONResponse)
    assert result.status_code == 400
    body: Final = json.loads(bytes(result.body).decode("utf-8"))
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["provider_specific_fields"]["error_code"] == "unsupported_parameter"


@pytest.mark.asyncio
async def test_anthropic_sse_stream_blocks_splicing_and_emits_native_error_event() -> None:
    async def _spliced_upstream() -> AsyncGenerator[dict[str, object], None]:
        yield {
            "type": "message_start",
            "message": {"id": "msg_1", "role": "assistant", "model": "claude-sonnet-4-20250514"},
        }
        yield {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Partial attempt 1 "},
        }
        yield {
            "type": "message_start",
            "message": {"id": "msg_2", "role": "assistant", "model": "claude-sonnet-4-20250514"},
        }
        yield {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Spliced attempt 2"},
        }

    req_data: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "_extension_protocol_active": True,
    }
    wrapped: Final = maybe_wrap_anthropic_sse_stream(response=_spliced_upstream(), request_data=req_data)
    gen: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=wrapped,
        user_api_key_dict=UserAPIKeyAuth(api_key="k1"),
        request_data=req_data,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
    )
    frames: Final = [frame async for frame in gen]
    joined: Final = "".join(frames)
    assert "Partial attempt 1 " in joined
    assert "Spliced attempt 2" not in joined
    assert "event: error\n" in joined
    assert '"type": "error"' in joined
    assert "stream_splicing_blocked" in joined


@pytest.mark.asyncio
async def test_anthropic_sse_stream_interrupted_and_http_exception_emit_native_error_events() -> None:
    async def _truncated_stream() -> AsyncGenerator[dict[str, object], None]:
        yield {"type": "message_start", "message": {"id": "msg_trunc", "role": "assistant"}}
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}

    req_data: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "_extension_protocol_active": True,
    }
    wrapped: Final = maybe_wrap_anthropic_sse_stream(response=_truncated_stream(), request_data=req_data)
    frames: Final = [
        frame
        async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=wrapped,
            user_api_key_dict=UserAPIKeyAuth(api_key="k2"),
            request_data=req_data,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
        )
    ]
    joined: Final = "".join(frames)
    assert "event: error\n" in joined
    assert "stream_interrupted" in joined

    async def _midstream_http_exc() -> AsyncGenerator[dict[str, object], None]:
        yield {"type": "message_start", "message": {"id": "msg_http", "role": "assistant"}}
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Before fail"}}
        raise HTTPException(
            status_code=502,
            detail={"error": {"message": "Upstream transport broken", "code": "upstream_error"}},
        )

    wrapped_http: Final = maybe_wrap_anthropic_sse_stream(response=_midstream_http_exc(), request_data=req_data)
    http_frames: Final = [
        frame
        async for frame in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=wrapped_http,
            user_api_key_dict=UserAPIKeyAuth(api_key="k3"),
            request_data=req_data,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
        )
    ]
    http_joined: Final = "".join(http_frames)
    assert "Before fail" in http_joined
    assert "event: error\n" in http_joined
    assert "Upstream transport broken" in http_joined


def test_embeddings_rejects_token_arrays_unknown_params_and_unsupported_capabilities() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "ada-fixed",
                "litellm_params": {"model": "openai/text-embedding-ada-002", "api_key": "fake"},
                "model_info": {"output_vector_size": 1536, "mode": "embedding"},
            },
            {
                "model_name": "embed-3-small",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "fake"},
                "model_info": {
                    "mode": "embedding",
                    "supports_dimensions": True,
                    "max_dimensions": 1536,
                    "supported_encoding_formats": ["float"],
                    "max_batch_size": 2,
                },
            },
            {
                "model_name": "chat-only",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                "model_info": {"mode": "chat"},
            },
        ]
    )
    settings: Final[dict[str, object]] = {"extension_protocol_convergence": True}

    with pytest.raises(HTTPException) as token_exc:
        enforce_extension_protocol_raw_precheck(
            route_type="aembedding",
            data={"model": "embed-3-small", "input": [[15496, 11, 995]]},
            general_settings=settings,
        )
    assert token_exc.value.status_code == 400
    assert token_exc.value.detail["error"]["code"] == "unverified_embedding_input_structure"

    with pytest.raises(HTTPException) as ada_exc:
        enforce_extension_protocol_resolved_pre_call(
            route_type="aembedding",
            data={"model": "ada-fixed", "input": "hello", "dimensions": 512},
            llm_router=router,
            general_settings=settings,
        )
    assert ada_exc.value.status_code == 400
    assert ada_exc.value.detail["error"]["code"] == "unsupported_embedding_dimensions"

    with pytest.raises(HTTPException) as max_dim_exc:
        enforce_extension_protocol_resolved_pre_call(
            route_type="aembedding",
            data={"model": "embed-3-small", "input": "hello", "dimensions": 4096},
            llm_router=router,
            general_settings=settings,
        )
    assert max_dim_exc.value.status_code == 400
    assert max_dim_exc.value.detail["error"]["code"] == "unsupported_embedding_dimensions"

    with pytest.raises(HTTPException) as chat_mode_exc:
        enforce_extension_protocol_resolved_pre_call(
            route_type="aembedding",
            data={"model": "chat-only", "input": "hello"},
            llm_router=router,
            general_settings=settings,
        )
    assert chat_mode_exc.value.status_code == 400
    assert chat_mode_exc.value.detail["error"]["code"] == "embedding_capability_unsupported"

    with pytest.raises(HTTPException) as fmt_exc:
        enforce_extension_protocol_resolved_pre_call(
            route_type="aembedding",
            data={"model": "embed-3-small", "input": "hello", "encoding_format": "base64"},
            llm_router=router,
            general_settings=settings,
        )
    assert fmt_exc.value.status_code == 400
    assert fmt_exc.value.detail["error"]["code"] == "unsupported_parameter"

    ok_single: dict[str, object] = {
        "model": "embed-3-small",
        "input": "Quarterly risk report for internal workspace",
        "dimensions": 512,
        "encoding_format": "float",
    }
    enforce_extension_protocol_resolved_pre_call(
        route_type="aembedding",
        data=ok_single,
        llm_router=router,
        general_settings=settings,
    )

    ok_batch: dict[str, object] = {
        "model": "embed-3-small",
        "input": ["Doc A", "Doc B"],
        "dimensions": 512,
    }
    enforce_extension_protocol_resolved_pre_call(
        route_type="aembedding",
        data=ok_batch,
        llm_router=router,
        general_settings=settings,
    )


@pytest.mark.asyncio
async def test_anthropic_cross_protocol_pii_l4_redaction_restoration_and_zero_log_residue() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        guardrail_name="local_presidio",
        config=LocalPresidioConfig(pii_replace_enable="true", show_replacements=False),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubPiiAnalyzer({"Alice Zhang": "PERSON", "David Miller": "PERSON"})
        ),
    )
    l4_secret: Final = _synthetic_l4_secret()
    user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="u1", team_id="t1")

    payload: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "system": [
            {"type": "text", "text": f"System owner Alice Zhang mobile 13812345678 token {l4_secret}"},
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_contacts",
                        "name": "save_contact",
                        "input": {
                            "name": "David Miller",
                            "phone": "13900001111",
                            "api_token": l4_secret,
                        },
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_contacts",
                        "content": {
                            "status": "ok",
                            "name": "Alice Zhang",
                            "email": "alice@example.com",
                            "credential": l4_secret,
                        },
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_contacts",
                        "content": "Plain summary for David Miller (13900001111)",
                    },
                ],
            },
        ],
        "metadata": {"session_id": "sess-anthropic-1", "extension_protocol": True},
    }

    enforce_extension_protocol_raw_precheck(route_type="anthropic_messages", data=payload)
    logging_obj, setup_data = litellm.utils.function_setup(
        original_function="anthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime.now(),
        litellm_call_id="call-ant-1",
        **payload,
    )
    setup_data["litellm_logging_obj"] = logging_obj
    messages_before: Final = list(setup_data["messages"])

    protected: Final = await guardrail.async_pre_call_hook(
        user_api_key_dict=user_auth,
        cache=None,  # pyright: ignore[reportArgumentType]  # DualCache is optional in unit test
        data=setup_data,
        call_type="anthropic_messages",
    )
    assert protected is not None
    _sync_post_hook_logged_inputs(logging_obj, protected, "anthropic_messages", messages_before)

    outbound_wire: Final = json.dumps(
        {"system": protected["system"], "messages": protected["messages"]},
        ensure_ascii=False,
    )
    for sensitive in ("Alice Zhang", "David Miller", "13812345678", "13900001111", "alice@example.com", l4_secret):
        assert sensitive not in outbound_wire
        assert sensitive not in json.dumps(logging_obj.messages, ensure_ascii=False)
        assert sensitive not in json.dumps(logging_obj.model_call_details.get("input"), ensure_ascii=False)

    alice_fake: Final = str(protected["messages"][1]["content"][0]["content"]["name"])
    david_fake: Final = str(protected["messages"][0]["content"][0]["input"]["name"])
    assert alice_fake and alice_fake != "Alice Zhang"
    assert david_fake and david_fake != "David Miller"

    upstream_reply: Final[dict[str, object]] = {
        "id": "msg_reply_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [{"type": "text", "text": f"Confirmed {alice_fake} and {david_fake} using [REDACTED:API_KEY]"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 50, "output_tokens": 12},
    }
    restored: Final = await guardrail.async_post_call_success_hook(
        data=protected,
        user_api_key_dict=user_auth,
        response=upstream_reply,
    )
    assert isinstance(restored, dict)
    reply_text: Final = str(restored["content"][0]["text"])
    assert "Alice Zhang" in reply_text
    assert "David Miller" in reply_text
    assert alice_fake not in reply_text
    assert david_fake not in reply_text
    assert "[REDACTED:API_KEY]" in reply_text
    assert l4_secret not in reply_text


@pytest.mark.asyncio
async def test_embeddings_cross_protocol_pii_l4_redaction_and_zero_log_residue() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        guardrail_name="local_presidio",
        config=LocalPresidioConfig(pii_replace_enable="true", show_replacements=False),
        dependencies=LocalPresidioDependencies(analyzer=_StubPiiAnalyzer({"Alice Zhang": "PERSON"})),
    )
    l4_secret: Final = _synthetic_l4_secret()
    user_auth: Final = UserAPIKeyAuth(api_key="test-key", user_id="u1", team_id="t1")

    payload: dict[str, object] = {
        "model": "text-embedding-3-small",
        "input": [
            f"Customer Alice Zhang phone 13812345678 secret {l4_secret}",
            "Email alice@example.com for invoice retrieval",
        ],
        "dimensions": 512,
        "metadata": {"extension_protocol": True},
    }

    enforce_extension_protocol_raw_precheck(route_type="aembedding", data=payload)
    logging_obj, setup_data = litellm.utils.function_setup(
        original_function="aembedding",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime.now(),
        litellm_call_id="call-emb-1",
        **payload,
    )
    setup_data["litellm_logging_obj"] = logging_obj
    protected: Final = await guardrail.async_pre_call_hook(
        user_api_key_dict=user_auth,
        cache=None,  # pyright: ignore[reportArgumentType]  # DualCache is optional in unit test
        data=setup_data,
        call_type="aembedding",
    )
    assert protected is not None
    _sync_post_hook_logged_inputs(logging_obj, protected, "aembedding", None)

    outbound_inp: Final = json.dumps(protected["input"], ensure_ascii=False)
    logged_inp: Final = json.dumps(logging_obj.model_call_details.get("input"), ensure_ascii=False)
    logged_msgs: Final = json.dumps(logging_obj.messages, ensure_ascii=False)
    for sensitive in ("Alice Zhang", "13812345678", "alice@example.com", l4_secret):
        assert sensitive not in outbound_inp
        assert sensitive not in logged_inp
        assert sensitive not in logged_msgs


@pytest.mark.asyncio
async def test_budget_reservation_input_tokens_includes_anthropic_system_and_embeddings_input() -> None:
    short_body: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    sys_body: dict[str, object] = {
        "model": "claude-sonnet-4-20250514",
        "system": "system context " * 120,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    emb_body: dict[str, object] = {
        "model": "text-embedding-3-small",
        "input": ["alpha beta gamma " * 30, "delta epsilon"],
    }

    base_tokens: Final = count_input_tokens_for_model(short_body, "claude-sonnet-4-20250514")
    with_sys_tokens: Final = count_input_tokens_for_model(sys_body, "claude-sonnet-4-20250514")
    async_sys_counts: Final = await count_input_tokens(
        sys_body,
        json.dumps(sys_body).encode("utf-8"),
        ("claude-sonnet-4-20250514",),
    )
    emb_counts: Final = await count_input_tokens(
        emb_body,
        json.dumps(emb_body).encode("utf-8"),
        ("text-embedding-3-small",),
    )

    assert base_tokens is not None
    assert with_sys_tokens is not None
    assert with_sys_tokens > base_tokens + 100
    assert async_sys_counts["claude-sonnet-4-20250514"] == with_sys_tokens
    assert emb_counts["text-embedding-3-small"] > 50


@pytest.mark.asyncio
async def test_embeddings_endpoint_blocks_token_arrays_before_decoding_or_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream_called = False

    async def _unexpected_process(*args: object, **kwargs: object) -> object:
        nonlocal upstream_called
        upstream_called = True
        return {}

    monkeypatch.setattr(ProxyBaseLLMRequestProcessing, "base_process_llm_request", _unexpected_process)
    req: Final = _make_request(
        {
            "model": "text-embedding-3-small",
            "input": [[15496, 11, 995]],
        }
    )
    resp: Final = Response()
    auth: Final = UserAPIKeyAuth(api_key="test-key")

    with pytest.raises(ProxyException) as exc_info:
        await proxy_server.embeddings(request=req, fastapi_response=resp, user_api_key_dict=auth)

    assert upstream_called is False
    assert exc_info.value.code == "400"
    assert "Token ID array inputs" in exc_info.value.message

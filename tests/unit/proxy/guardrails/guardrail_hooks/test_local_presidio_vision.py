"""Synthetic inline media only. Intercept the provider HTTP boundary and run the actual OCR engine."""

from __future__ import annotations

import base64
import io
import json
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging, get_standard_logging_object_payload
from litellm.litellm_core_utils.served_output_texts import (
    record_served_output_texts,
    served_output_texts,
    served_stream_output_texts,
)
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import proxy_exception_from_http_exception
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import Candidate, align, image_url
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ScanContext
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import find_font_path
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RecognizerResultProtocol
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import (
    Keyword,
    Preferences,
    Privacy,
    mask_spend_texts,
    protect,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.spend_masking import configure_proxy_spend_masking
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.vision_pixels import encode, recognize
from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot
from litellm.proxy.management_endpoints.askpepio import gateway_runtime
from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Identity, Settings
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

_URL: Final = "http://127.0.0.1:8093/v1"
_EXTERNAL: Final = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
_NUMBER: Final = "13900001234"


def _config(**overrides: object) -> LocalPresidioConfig:
    return LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "non_text_policy": "redact",
            "show_replacements": False,
            "attachment_vision": {
                "enabled": True,
                "base_url": _URL,
                "api_key": "<API_KEY>",
                "endpoint_scope": "internal",
                **overrides,
            },
        }
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"base_url": _EXTERNAL},
        {"endpoint_scope": "external", "base_url": _EXTERNAL},
        {"endpoint_scope": "external", "allow_external_pages": True, "base_url": _EXTERNAL + ".example.org"},
        {"rapidocr": {"intra_op_num_threads": 8}},
        {"api_key": ""},
        {"model": "other"},
        {"concurrency": 0},
    ],
)
def test_vision_config_fails_closed(settings: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        _config(**settings)
    assert _config(enabled=False).attachment_vision is None


def test_alignment_keeps_source_offsets_and_repeated_values() -> None:
    items: Final = (Candidate(category="PHONE", value="13900001234"),)
    assert align("１３９\n00001234 13900001234", items, {"PHONE": "PHONE_NUMBER"}) == (
        (0, 12, "PHONE_NUMBER", 1.0),
        (13, 24, "PHONE_NUMBER", 1.0),
    )
    assert align("139000O1234", items, {"PHONE": "PHONE_NUMBER"}) is None


@pytest.mark.parametrize("masked", ["138****0000", "＋８６ １３８ ＊＊＊＊ ００００"])
def test_managed_image_preserves_masked_mobile_but_replaces_clear_number(masked: str) -> None:
    text: Final = f"{masked}\n{_NUMBER}"
    items: Final = tuple(Candidate(category="PHONE", value=value) for value in (masked, _NUMBER))
    spans: Final = align(text, items, {"PHONE": "PHONE_NUMBER"})
    assert spans is not None
    result: Final = protect(
        (("attachment", text),),
        Privacy(scope="attachments"),
        Preferences(),
        context=ScanContext(visual={0: spans}, notice_users=frozenset({0})),
        metadata={"pii_show_replacements": True},
    )
    assert result.privacy_notice
    (entry,) = result.privacy_notice["replacements"]
    assert entry["original"] == _NUMBER
    assert entry["surrogate"] != _NUMBER
    assert result.edits == (((len(masked) + 1, len(text), entry["surrogate"]),),)
    assert result.texts == (f"{masked}\n{entry['surrogate']}",)


def test_visual_email_preserves_chinese_text_outside_the_mailbox() -> None:
    email: Final = "alex@example.org"
    text: Final = f"请转告{email}"
    result: Final = protect(
        (("attachment", text),),
        Privacy(scope="attachments"),
        Preferences(),
        context=ScanContext(visual={0: ((0, len(text), "EMAIL_ADDRESS", 1.0),)}),
    )
    assert tuple(result.restore.values()) == (email,)
    assert result.edits == (((text.index(email), len(text), next(iter(result.restore))),),)


def test_managed_image_masked_mobile_still_respects_explicit_block() -> None:
    masked: Final = "138****0000"
    result: Final = protect(
        (("attachment", masked),),
        Privacy(rules={"PHONE": "block"}),
        Preferences(),
        context=ScanContext(visual={0: ((0, len(masked), "PHONE_NUMBER", 1.0),)}),
    )
    assert result.block_reasons == (("attachment", "PHONE"),)


class _TextAnalyzer:
    def __init__(self) -> None:
        self.seen: Final[list[str]] = []  # mutable-ok: record the text analyzer boundary

    def analyze(
        self, *, text: str, language: str, score_threshold: float, entities: list[str]
    ) -> Sequence[RecognizerResultProtocol]:
        self.seen.append(text)
        return RegexFallbackAnalyzer().analyze(
            text=text, language=language, score_threshold=score_threshold, entities=entities
        )


def _guard(cfg: LocalPresidioConfig, analyzer: _TextAnalyzer) -> LocalPresidioGuardrail:
    return LocalPresidioGuardrail(config=cfg, dependencies=LocalPresidioDependencies(analyzer=analyzer))


@pytest.mark.asyncio
async def test_plain_text_does_not_depend_on_vision() -> None:
    analyzer: Final = _TextAnalyzer()
    guard: Final = _guard(_config(), analyzer)
    request: Final = {"messages": [{"role": "user", "content": "Phone " + _NUMBER}]}
    with respx.mock as provider:
        await guard.async_pre_call_hook(data=request)
        assert not provider.calls
    assert analyzer.seen and _NUMBER not in request["messages"][0]["content"]


def _spend_logger(messages: Sequence[object], stream: bool, metadata: Mapping[str, object]) -> Logging:
    return Logging(
        model="test",
        messages=messages,
        stream=stream,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="private",
        function_id="private",
        kwargs={"metadata": dict(metadata)},
    )


def test_spend_copy_masks_enterprise_terms_and_unlabelled_echoes() -> None:
    detector: Final = _guard(LocalPresidioConfig(), _TextAnalyzer()).managed_detector
    policy: Final = Privacy(keywords=(Keyword(rule_id="project", term="Dolphin"),))
    value: Final = "sample" + "Value" + str(900)
    texts: Final = ("姓名：张三", f"密码：{value}", f"Dolphin, 张三, {value}", "Public text")
    result: Final = mask_spend_texts(texts, policy, detector)
    assert result[-2:] == ("[REDACTED], [REDACTED], [REDACTED]", "Public text")
    assert value not in str(result) and "张三" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("path", ["inactive", "bypass", "retain"])
async def test_disabled_replacement_preserves_client_text_and_masks_both_spend_columns(
    monkeypatch: pytest.MonkeyPatch, ledger: bool, path: str
) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {"store_prompts_in_spend_logs": True, "use_spend_logs_ledger": ledger}
    )
    original: Final = "qa@example.org"
    output_only: Final = "reply@example.org"
    messages: Final = [{"role": "user", "content": f"Contact {original}"}]
    metadata: Final = {"pii_replace": False, "note": original}
    guard: Final = LocalPresidioGuardrail(
        default_on=path != "inactive",
        config=LocalPresidioConfig(pii_replace_enable="metadata", retain_business_payload_in_logs=path == "retain"),
        dependencies=LocalPresidioDependencies(analyzer=_TextAnalyzer()),
    )
    litellm.logging_callback_manager.add_litellm_callback(guard)
    try:
        body: Final = {"metadata": metadata, "messages": messages}
        logger: Final = _spend_logger(messages, False, metadata)
        request: Final[dict[str, object]] = {**body, "litellm_logging_obj": logger}
        configure_proxy_spend_masking(request, None)
        if path != "inactive":
            await guard.async_pre_call_hook(data=request)
        assert request["messages"] == [{"role": "user", "content": f"Contact {original}"}]
        logger.update_environment_variables(
            optional_params={},
            custom_llm_provider="openai",
            litellm_params={"proxy_server_request": {"body": body}, "metadata": request["metadata"]},
        )
        reply: Final = f"To {original} from {output_only}"
        response: Final = litellm.ModelResponse(
            model="test", choices=[{"message": {"role": "assistant", "content": reply}}]
        )
        await logger.async_success_handler(result=response, start_time=logger.start_time, end_time=logger.start_time)
        row: Final = get_logging_payload(logger.model_call_details, response, logger.start_time, logger.start_time)
        assert response.choices[0].message.content == reply
        assert original not in str(row) and output_only not in str(row)
        assert json.loads(row["proxy_server_request"])["messages"] == [
            {"role": "user", "content": "Contact [REDACTED]"}
        ]
        assert json.loads(row["response"])["choices"][0]["message"]["content"] == "To [REDACTED] from [REDACTED]"
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(guard)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "store"),
    [
        ({}, False),
        ({"turn_off_message_logging": True}, True),
        ({"privacy_policy": {"retention_policy": "no_retention"}}, True),
        ({"user_api_key_metadata": {"store_prompts_in_spend_logs": False}}, True),
        ({"headers": {"x-litellm-enable-message-redaction": "true"}}, True),
        ({}, True),
    ],
)
async def test_spend_masking_never_falls_back_to_original_text_on_denial_or_scan_failure(
    monkeypatch: pytest.MonkeyPatch, metadata: Mapping[str, object], store: bool
) -> None:
    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": store})
    source: Final = "private@example.org"
    messages: Final = [{"role": "user", "content": f"Private note {source}"}]
    logger: Final = _spend_logger(messages, False, metadata)
    request: Final = {"messages": messages, "metadata": dict(metadata), "litellm_logging_obj": logger}
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="false", analyzer_config_path="/missing/test-analyzer-config"),
        dependencies=LocalPresidioDependencies(analyzer=_TextAnalyzer() if metadata or not store else None),
    )
    await guard.async_pre_call_hook(data=request)
    logger.update_environment_variables(
        optional_params={},
        custom_llm_provider="openai",
        litellm_params={"proxy_server_request": {"body": {"messages": messages}}, "metadata": request["metadata"]},
    )
    response: Final = litellm.ModelResponse(
        model="test",
        choices=[{"message": {"role": "assistant", "content": "Private reply " + source}}],
        usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    )
    await logger.async_success_handler(result=response, start_time=logger.start_time, end_time=logger.start_time)
    row: Final = get_logging_payload(logger.model_call_details, response, logger.start_time, logger.start_time)
    assert row["total_tokens"] == 8
    assert source not in str(row) and "Private note" not in str(row) and "Private reply" not in str(row)
    assert response.choices[0].message.content == "Private reply " + source


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_plain_text_spend_log_keeps_only_provider_aliases(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "store_prompts_in_spend_logs", True)
    monkeypatch.setitem(proxy_server.general_settings, "redact_tokens_in_spend_logs", True)
    source: Final = "contact@example.org"
    messages: Final = [{"role": "user", "content": source}]
    metadata: Final = {"pii_replace": True, "untrusted_note": source}
    logger: Final = _spend_logger(messages, stream, metadata)
    now: Final = logger.start_time
    request: Final[dict[str, object]] = {
        "messages": messages,
        "stream": stream,
        "litellm_logging_obj": logger,
        "proxy_server_request": {},
        "metadata": metadata,
    }
    auth: Final = UserAPIKeyAuth()
    guard: Final = _guard(_config(), _TextAnalyzer())
    refresh_proxy_server_request_body_snapshot(request)
    await guard.async_pre_call_hook(auth, data=request)
    refresh_proxy_server_request_body_snapshot(request, guardrails_applied=True)
    logger.update_environment_variables(
        optional_params={},
        custom_llm_provider="openai",
        litellm_params={"proxy_server_request": request["proxy_server_request"], "metadata": request["metadata"]},
    )
    alias: Final = messages[0]["content"]
    assert alias and alias != source
    response: Final = litellm.ModelResponse(
        model="test", choices=[{"message": {"role": "assistant", "content": alias}}]
    )
    if stream:
        chunk: Final = litellm.ModelResponseStream(choices=[{"delta": {"content": alias}, "finish_reason": "stop"}])

        async def chunks() -> AsyncGenerator[object, None]:
            yield chunk

        delivered: Final = [
            part async for part in guard.async_post_call_streaming_iterator_hook(auth, chunks(), request)
        ]
        texts = served_stream_output_texts(delivered)
        assert source not in chunk.model_dump_json()
    else:
        texts = served_output_texts(await guard.async_post_call_success_hook(request, auth, response))
    assert texts and texts[0].content == source
    record_served_output_texts(logger.model_call_details, texts)
    standard: Final = get_standard_logging_object_payload(
        kwargs=logger.model_call_details,
        init_response_obj=response,
        start_time=now,
        end_time=now,
        logging_obj=logger,
        status="success",
    )
    details, logged = await guard.async_logging_hook(
        {**logger.model_call_details, "standard_logging_object": standard}, response, "acompletion"
    )
    row: Final = get_logging_payload(
        kwargs=details,
        response_obj=logged,
        start_time=now,
        end_time=now,
    )
    assert source not in str(row)
    assert json.loads(row["proxy_server_request"])["messages"] == [{"role": "user", "content": alias}]
    assert json.loads(row["response"])["choices"][0]["message"]["content"] == alias


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "metadata"),
    [
        ("false", {}),
        ("true", {"no_retention": True}),
        ("true", {"turn_off_message_logging": True}),
        ("true", {"allowed_raw_entities": ["EMAIL_ADDRESS"]}),
        ("true", {"user_api_key_metadata": {"store_prompts_in_spend_logs": False}}),
    ],
)
async def test_protected_logging_respects_privacy_controls(
    monkeypatch: pytest.MonkeyPatch, enabled: str, metadata: Mapping[str, object]
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "store_prompts_in_spend_logs", True)
    messages: Final = [{"role": "user", "content": "contact@example.org"}]
    logger: Final = _spend_logger(messages, False, metadata)
    guard: Final = _guard(replace(_config(), pii_replace_enable=enabled), _TextAnalyzer())
    await guard.async_pre_call_hook(
        data={"messages": messages, "metadata": dict(metadata), "litellm_logging_obj": logger}
    )
    assert logger.standard_callback_dynamic_params.get("turn_off_message_logging") is True


def _image(number: int) -> Image.Image:
    pytest.importorskip("rapidocr_onnxruntime")
    font_path: Final = find_font_path(False)
    if not font_path:
        pytest.skip("The OCR integration suite needs a TrueType font")
    image: Final = Image.new("RGB", (900, 220), "white")
    draw: Final = ImageDraw.Draw(image)
    font: Final = ImageFont.truetype(font_path, 36)
    draw.text((50, 30), f"Sample {number}", font=font, fill="black")
    draw.text((50, 118), "Phone    " + _NUMBER, font=font, fill="black")
    return image


def _pdf() -> str:
    pytest.importorskip("pypdfium2")
    buffer: Final = io.BytesIO()
    _image(2).save(buffer, format="PDF", save_all=True, append_images=[_image(3)], resolution=144)
    return "data:application/pdf;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _reply(value: str = _NUMBER, reason: str = "stop") -> httpx.Response:
    payload: Final = {"entities": [{"value": value, "category": "PHONE"}]}
    return httpx.Response(
        200,
        json={
            "model": "qwen3.8-27b",
            "choices": [{"finish_reason": reason, "message": {"content": json.dumps(payload)}}],
        },
    )


def _checked(request: Mapping[str, object], policy: Privacy) -> gateway_runtime._Checked:
    fields, layout = expand(json.dumps(request).encode())
    access: Final = gateway_runtime._Access(
        Identity(member_id="alice", instance_id="device"),
        None,
        Settings(version=1, payload=policy.model_dump()),
        Settings(),
    )
    return gateway_runtime._check(gateway_runtime.Chat.model_validate(fields), layout, access)


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_mixed_request_single_page_calls_and_shared_alias(monkeypatch: pytest.MonkeyPatch, managed: bool) -> None:
    analyzer: Final = _TextAnalyzer()
    guard: Final = _guard(_config(), analyzer)
    monkeypatch.setattr(litellm, "callbacks", [guard])
    original: Final = image_url(encode(_image(1)))
    parts: Final = [
        {"type": "text", "text": "Body " + _NUMBER},
        {"type": "image_url", "image_url": {"url": original}},
        {"type": "file", "file": {"filename": "private.pdf", "file_data": _pdf()}},
    ]
    messages: Final = [{"role": "user", "content": parts}]
    logger: Final = _spend_logger(messages, False, {})
    request: Final = {"model": "demo", "messages": messages, **({} if managed else {"litellm_logging_obj": logger})}
    with respx.mock as provider:
        route = provider.post(_URL + "/chat/completions").mock(return_value=_reply())
        if managed:
            checked = _checked(request, Privacy(scope="all"))
            outgoing = checked.messages[0].model_dump()["content"]
        else:
            monkeypatch.setitem(proxy_server.general_settings, "store_prompts_in_spend_logs", True)
            await guard.async_pre_call_hook(data=request)
            assert logger.standard_callback_dynamic_params.get("turn_off_message_logging") is True
            outgoing = request["messages"][0]["content"]
        assert route.call_count == 3
        for call in route.calls:
            body = json.loads(call.request.content)
            assert len(body["messages"]) == 1 and not body["stream"] and "tools" not in body
            assert b"Body" not in call.request.content and b"private.pdf" not in call.request.content
            assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert not any("Sample" in text or "pdf" in text or "Phone" in text for text in analyzer.seen)
    assert _NUMBER not in json.dumps(outgoing) and "private.pdf" not in json.dumps(outgoing)
    assert [p["type"] for p in outgoing] == ["text", "image_url", "text", "image_url", "text", "image_url"]
    alias: Final = outgoing[0]["text"].split()[-1]
    for page, part in enumerate(outgoing[1::2], 1):
        url = part["image_url"]["url"]
        assert url != original
        scan = recognize(base64.b64decode(url.split(",")[1]), time.monotonic() + 10)
        assert f"Sample{page}" in scan.text.replace(" ", "")
        assert alias in scan.text and _NUMBER not in scan.text
    if managed:
        assert checked.protected.restore[alias] == _NUMBER
    else:
        response = litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": json.dumps({alias: [alias, 2]})}}]
        )
        result = await guard.async_post_call_success_hook(request, UserAPIKeyAuth(), response)
        assert json.loads(result.choices[0].message.content) == {alias: [_NUMBER, 2]}
        assert _NUMBER not in response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["429", "redirect", "invalid", "unmatched", "timeout", "truncated", "font"])
async def test_responses_fails_closed(fault: str) -> None:
    cfg: Final = replace(_config(), image_font="/missing/font.ttf" if fault == "font" else "")
    guard: Final = _guard(cfg, _TextAnalyzer())
    request: Final = {"input": [{"type": "input_image", "image_url": image_url(encode(_image(1)))}]}
    with respx.mock as provider:
        route = provider.post(_URL + "/chat/completions")
        if fault == "timeout":
            route.mock(side_effect=httpx.ReadTimeout("private detail"))
        elif fault == "redirect":
            route.respond(302, headers={"Location": _EXTERNAL})
        elif fault in ("429", "invalid"):
            route.respond(429 if fault == "429" else 200, content="private detail")
        else:
            route.mock(
                return_value=_reply(
                    "99999999999" if fault == "unmatched" else _NUMBER, "length" if fault == "truncated" else "stop"
                )
            )
        with pytest.raises(HTTPException) as error:
            await guard.async_pre_call_hook(data=request, call_type="responses")
        assert route.call_count == 1 and len(provider.calls) == 1
        assert "private detail" not in str(error.value) and _NUMBER not in str(error.value)


@pytest.mark.asyncio
async def test_restricted_request_and_unsafe_carriers_never_call_provider() -> None:
    cfg: Final = _config(endpoint_scope="external", base_url=_EXTERNAL, allow_external_pages=True)
    with respx.mock as provider:
        for config, url in ((replace(cfg, local_only=True), image_url(b"dummy")), (cfg, "https://example.org/raw")):
            with pytest.raises(HTTPException):
                await _guard(config, _TextAnalyzer()).async_pre_call_hook(
                    data={"input": [{"type": "input_image", "image_url": url}]}, call_type="responses"
                )
        assert not provider.calls


@pytest.mark.asyncio
async def test_managed_block_on_later_page_prevents_all_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    guard: Final = _guard(_config(), _TextAnalyzer())
    monkeypatch.setattr(litellm, "callbacks", [guard])
    parts: Final = [
        {"type": "image_url", "image_url": {"url": image_url(encode(_image(1)))}},
        {"type": "file", "file": {"filename": "private.pdf", "file_data": _pdf()}},
    ]
    with respx.mock as provider:
        with pytest.raises(HTTPException, match="privacy_blocked"):
            _checked(
                {"model": "demo", "messages": [{"role": "user", "content": parts}]},
                Privacy(scope="user", keywords=[{"term": "Sample 3", "action": "block", "rule_id": "stop"}]),
            )
        assert not provider.calls


def test_privacy_block_collects_body_and_all_local_pages_before_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_guard(_config(), _TextAnalyzer())])
    parts: Final = [
        {"type": "text", "text": "demo@example.org"},
        {"type": "image_url", "image_url": {"url": image_url(encode(_image(1)))}},
        {"type": "file", "file": {"filename": "private.pdf", "file_data": _pdf()}},
    ]
    policy: Final = Privacy(
        rules={"PHONE": "block", "EMAIL": "block"},
        keywords=[{"term": "Sample 3", "action": "block", "rule_id": "stop"}],
    )
    with respx.mock as provider:
        with pytest.raises(HTTPException, match="privacy_blocked") as denial:
            _checked({"model": "demo", "messages": [{"role": "user", "content": parts}]}, policy)
        failure: Final = proxy_exception_from_http_exception(denial.value, {})
        assert failure.provider_specific_fields == {
            "privacy_block": {
                "reasons": [
                    {"source": "body", "category": "EMAIL"},
                    {"source": "attachment", "category": "PHONE"},
                    {"source": "attachment", "category": "TERM"},
                ],
            }
        }
        assert not provider.calls


@pytest.mark.asyncio
async def test_streaming_json_restores_values_only_after_authorization() -> None:
    async def events() -> AsyncGenerator[str, None]:
        for piece in ('{"alias":["al', 'ias",3]}'):
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": piece}}]}) + "\n\n"
        yield 'data: {"choices":[{"index":0,"finish_reason":"stop","delta":{}}]}\n\n'

    async def allowed() -> bool:
        return True

    chunks: Final = [
        chunk
        async for chunk in restore_stream(
            events(),
            restore={"alias": '原"值'},
            tool_restore={},
            phone_tail_requested=False,
            allowed=allowed,
        )
    ]
    result: Final = "".join(json.loads(chunk[5:])["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert json.loads(result) == {"alias": ['原"值', 3]}


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["responses", "anthropic"])
async def test_page_protocols_and_empty_candidates_keep_local_matches(protocol: str) -> None:
    analyzer: Final = _TextAnalyzer()
    guard: Final = _guard(_config(), analyzer)
    page: Final = image_url(encode(_image(1)))
    parts: Final = (
        [{"type": "input_image", "image_url": page}]
        if protocol == "responses"
        else [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": page.split(",")[1]}}]
    )
    request: Final = {"input": parts} if protocol == "responses" else {"messages": [{"role": "user", "content": parts}]}
    with respx.mock as provider:
        route = provider.post(_URL + "/chat/completions").respond(
            200,
            json={
                "model": "qwen3.8-27b",
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"entities": []})}}],
            },
        )
        await guard.async_pre_call_hook(
            data=request, call_type="responses" if protocol == "responses" else "anthropic_messages"
        )
        assert route.call_count == 1
    assert not analyzer.seen
    output: Final = parts[0]["image_url"].split(",")[1] if protocol == "responses" else parts[0]["source"]["data"]
    assert _NUMBER not in recognize(base64.b64decode(output), time.monotonic() + 10).text


@pytest.mark.parametrize("action", ["mask", "block"])
def test_mandatory_managed_policy_on_image(monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    guard: Final = _guard(_config(), _TextAnalyzer())
    monkeypatch.setattr(litellm, "callbacks", [guard])
    request: Final = {
        "model": "demo",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(encode(_image(1)))}}]}
        ],
    }
    policy: Final = Privacy(scope="attachments", rules={"PHONE": action})
    with respx.mock(assert_all_called=False) as provider:
        route = provider.post(_URL + "/chat/completions").mock(return_value=_reply())
        if action == "block":
            with pytest.raises(HTTPException, match="privacy_blocked") as denial:
                _checked(request, policy)
            failure: Final = proxy_exception_from_http_exception(denial.value, {})
            assert failure.provider_specific_fields == {
                "privacy_block": {"reasons": [{"source": "attachment", "category": "PHONE"}]}
            }
            assert not route.calls
        else:
            checked = _checked(request, policy)
            assert not checked.protected.restore
            assert route.call_count == 1
            url = checked.messages[0].model_dump()["content"][0]["image_url"]["url"]
            assert _NUMBER not in recognize(base64.b64decode(url.split(",")[1]), time.monotonic() + 10).text


def test_json_protects_ids_keys_and_malformed_payloads() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    aliases: Final = {"fake": "original"}
    assert restore_sensitive_text('{"fake":"fake","row_id":"fake","id":"fake"}', aliases) == (
        '{"fake":"original","row_id":"fake","id":"fake"}'
    )
    assert restore_sensitive_text('{"fake":"fake"', aliases) == '{"fake":"fake"'


@pytest.mark.asyncio
async def test_incompatible_model_and_disallowed_region_block_before_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg: Final = _config(endpoint_scope="external", base_url=_EXTERNAL, allow_external_pages=True)
    monkeypatch.setattr(litellm, "model_cost", {"text-only": {"supports_vision": False}})
    with respx.mock as provider:
        for model, region in (("text-only", "cn-beijing"), ("demo", "private")):
            with pytest.raises(HTTPException) as blocked:
                await _guard(replace(cfg, allowed_regions=(region,)), _TextAnalyzer()).async_pre_call_hook(
                    data={"model": model, "input": [{"type": "input_image", "image_url": image_url(b"dummy")}]},
                    call_type="responses",
                )
            assert blocked.value.detail in ("target_does_not_support_images", "external_attachment_forbidden")
        assert not provider.calls


@pytest.mark.asyncio
async def test_managed_marker_is_bound_to_server_call_id() -> None:
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders

    guard: Final = _guard(_config(), _TextAnalyzer())
    request: Final = {
        "litellm_call_id": "verified",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(b"already processed")}}]}
        ],
    }
    with respx.mock as provider:
        with gateway_placeholders((), managed_call="verified"):
            assert await guard.async_pre_call_hook(data=request) is request
        with pytest.raises(HTTPException):
            await guard.async_pre_call_hook(data=request)
        assert not provider.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("media", ["image", "mixed", "pdf"])
async def test_notice_tracks_current_image_and_body_separately(
    monkeypatch: pytest.MonkeyPatch, managed: bool, media: str
) -> None:
    guard: Final = _guard(_config(), _TextAnalyzer())
    monkeypatch.setattr(litellm, "callbacks", [guard])
    original: Final = image_url(encode(_image(1)))
    include_body: Final = media == "mixed"
    attachment: Final = (
        {"type": "file", "file": {"filename": "sample.pdf", "file_data": _pdf()}}
        if media == "pdf"
        else {"type": "image_url", "image_url": {"url": original}}
    )
    caption: Final = "Phone " + _NUMBER if include_body else "Read the title"
    request: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "messages": [
            {"role": "user", "content": "old@example.org"},
            {"role": "assistant", "content": "Done"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": caption},
                    attachment,
                ],
            },
        ],
    }
    with respx.mock as provider:
        provider.post(_URL + "/chat/completions").mock(return_value=_reply())
        if managed:
            checked = _checked(request, Privacy(scope="user"))
            notice = checked.protected.privacy_notice
            outgoing = checked.messages[-1].model_dump()["content"]
        else:
            await guard.async_pre_call_hook(data=request)
            response = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "OK"}}])
            result = await guard.async_post_call_success_hook(request, UserAPIKeyAuth(), response)
            notice = result.model_dump().get("privacy_notice")
            outgoing = request["messages"][-1]["content"]
    assert outgoing[-1]["image_url"]["url"] != original
    assert notice
    rows: Final = notice["replacements"]
    assert [(r["source"], r["original"]) for r in rows] == (
        [("body", _NUMBER), ("attachment", _NUMBER)] if include_body else [("attachment", _NUMBER)]
    )
    assert len({r["surrogate"] for r in rows}) == 1
    assert rows[0]["surrogate"] != _NUMBER


def test_managed_ocr_credentials_stop_all_pages_even_with_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import attachment_vision, vision_pixels

    monkeypatch.setattr(litellm, "callbacks", [_guard(_config(), _TextAnalyzer())])
    scans: Final = iter(("登录账号：demo_reader", "passwo rd=" + "sample", "password=" + "sample"))
    monkeypatch.setattr(attachment_vision, "recognize", lambda *_: vision_pixels.Scan(next(scans), ()))
    parts: Final = [
        {"type": "text", "text": "demo@example.org"},
        *({"type": "image_url", "image_url": {"url": image_url(encode(_image(i)))}} for i in (1, 2, 3)),
    ]
    policy: Final = Privacy(rules={"EMAIL": "block", "ACCOUNT": "mask", "SECRET": "off"})
    with respx.mock as provider, pytest.raises(HTTPException, match="privacy_blocked") as denial:
        _checked({"model": "demo", "messages": [{"role": "user", "content": parts}]}, policy)
    assert not provider.calls
    failure: Final = proxy_exception_from_http_exception(denial.value, {})
    assert failure.provider_specific_fields == {
        "privacy_block": {
            "reasons": [
                {"source": "body", "category": "EMAIL"},
                {"source": "attachment", "category": "ACCOUNT"},
                {"source": "attachment", "category": "SECRET"},
            ]
        }
    }


@pytest.mark.asyncio
async def test_split_password_fails_closed_outside_managed_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import attachment_vision, vision_pixels

    scan: Final = vision_pixels.Scan("passwo rd=" + "sample", ())
    monkeypatch.setattr(attachment_vision, "recognize", lambda *_: scan)
    page: Final = image_url(encode(_image(1)))
    with respx.mock as provider, pytest.raises(HTTPException, match="attachment_credential"):
        await _guard(_config(), _TextAnalyzer()).async_pre_call_hook(
            data={"input": [{"type": "input_image", "image_url": page}]}, call_type="responses"
        )
    assert not provider.calls


@pytest.mark.parametrize(("text", "reason"), [("   ", "no_image_text"), ("bad\x00text", "invalid_image_text")])
def test_empty_ocr_is_distinct_from_invalid_output(monkeypatch: pytest.MonkeyPatch, text: str, reason: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import vision_pixels

    quad: Final = ((0, 0), (1, 0), (1, 1), (0, 1))
    rows: Final = ((quad, text, 1.0, (), (), ()),)
    monkeypatch.setattr(vision_pixels, "_engine", lambda: lambda *_args, **_kwargs: (rows, None))
    with pytest.raises(HTTPException, match=reason) as denial:
        recognize(encode(_image(1)), time.monotonic() + 30)
    assert denial.value.status_code == 422


@pytest.mark.parametrize(
    ("label", "kind"),
    [
        ("pass\nword", "PASSWORD"),
        ("password \n", "PASSWORD"),
        ("密 码", "PASSWORD"),
        ("口 令", "PASSWORD"),
        ("登 录 账 号", "LOGIN_ACCOUNT"),
        ("API K ey", "API_KEY"),
        ("私 钥", "PRIVATE_KEY"),
        ("公 钥", "PUBLIC_KEY"),
    ],
)
def test_ocr_label_breaks_preserve_value_positions(label: str, kind: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import ocr_credentials

    value: Final = "demo_reader"
    text: Final = "header\n" + label + "：\n" + value + "\nordinary text"
    assert [(hit.entity_type, text[hit.start : hit.end]) for hit in ocr_credentials(text)] == [(kind, value)]


@pytest.mark.parametrize("text", ["compass word=sample", "pass word policy", "任 务：样本", "user name list"])
def test_ocr_label_boundaries(text: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import ocr_credentials

    assert not ocr_credentials(text)


@pytest.mark.parametrize(
    "label",
    [
        "验证码：\n",
        "短 信 验 证 码：",
        "动\n态 码＝\n",
        "O T P: ",
        "Verification Co de:\n",
        "one-time-password:\n",
        "访 问 令 牌：\n",
        "to ken：",
        "Access_To ken:\n",
        "refresh token:\n",
        "se cret key：\n",
    ],
)
def test_ocr_split_codes_and_tokens_are_blocked_or_masked(label: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import ocr_credentials

    value: Final = "123" + str(456)
    text: Final = "表格\n" + label + value + "\nReport"
    assert {text[hit.start : hit.end] for hit in ocr_credentials(text)} == {value}
    context: Final = ScanContext(ocr_fields=range(1))
    denied: Final = protect((("attachment", text),), Privacy(scope="all"), Preferences(), context=context)
    assert denied.blocked and denied.block_reasons == (("attachment", "SECRET"),)
    mask: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    masked: Final = protect((("attachment", text),), mask, Preferences(), context=context)
    assert masked.texts == (text.replace(value, "[REDACTED]"),)


@pytest.mark.parametrize(
    "text",
    [
        "验 证 码：\n姓 名：sample",
        "动 态 码：60 秒",
        "验 证 码：2026 年",
        "to ken：\nPhone: sample",
        "访 问 令 牌：\n手 机 号：sample",
        "se cret key：\n批 次：sample",
        "max_to ken: 256",
        "total t o k e n: 256",
        "photoTP: sample",
        "Verification code policy: sample",
    ],
)
def test_ocr_code_labels_preserve_ordinary_fields_and_counts(text: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import ocr_credentials

    assert not ocr_credentials(text)


@pytest.mark.parametrize(
    "field", ["pass\nword=" + "sample", "验 证 码：\n" + str(123456), "Access_To ken:\n" + "sample"]
)
def test_mixed_ocr_never_sends_readable_credentials_to_vision(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import attachment_vision, vision_pixels

    monkeypatch.setattr(litellm, "callbacks", [_guard(_config(), _TextAnalyzer())])
    texts: Final = iter(("", field, "登录账 号：" + "reader"))

    def recognize(*_args: object) -> vision_pixels.Scan:
        text: Final = next(texts)
        if not text:
            raise HTTPException(422, "no_image_text")
        return vision_pixels.Scan(text, ())

    monkeypatch.setattr(attachment_vision, "recognize", recognize)
    parts: Final = [{"type": "image_url", "image_url": {"url": image_url(encode(_image(i)))}} for i in (1, 2, 3)]
    with respx.mock as provider, pytest.raises(HTTPException, match="privacy_blocked") as denial:
        _checked({"model": "demo", "messages": [{"role": "user", "content": parts}]}, Privacy())
    assert not provider.calls
    error: Final = proxy_exception_from_http_exception(denial.value, {})
    assert error.provider_specific_fields == {
        "privacy_block": {
            "reasons": [
                {"source": "attachment", "category": "SECRET"},
                {"source": "attachment", "category": "ACCOUNT"},
            ]
        }
    }


@pytest.mark.parametrize("reason", ["no_image_text", "invalid_image_text", "attachment_busy"])
@pytest.mark.parametrize("secret", [True, False])
def test_mixed_ocr_preserves_body_denial_and_image_errors(
    monkeypatch: pytest.MonkeyPatch, reason: str, secret: bool
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import attachment_vision, vision_pixels

    monkeypatch.setattr(litellm, "callbacks", [_guard(_config(), _TextAnalyzer())])
    status: Final = 503 if reason == "attachment_busy" else 422

    def recognize(*_args: object) -> vision_pixels.Scan:
        raise HTTPException(status, reason)

    monkeypatch.setattr(attachment_vision, "recognize", recognize)
    parts: Final = [
        {"type": "text", "text": "password=" + "sample" if secret else "public"},
        {"type": "image_url", "image_url": {"url": image_url(encode(_image(1)))}},
    ]
    request: Final = {"model": "demo", "messages": [{"role": "user", "content": parts}]}
    with respx.mock as provider:
        if secret and reason == "no_image_text":
            result: Final = _checked(request, Privacy())
            assert result.protected.block_reasons == (("body", "SECRET"),)
            assert result.protected.blocked and not result.messages
        else:
            with pytest.raises(HTTPException, match=reason) as failure:
                _checked(request, Privacy())
            assert failure.value.status_code == status
        assert not provider.calls


@pytest.mark.parametrize("field", ["姓名：", "任 务：", "Phone: ", "备注："])
def test_ocr_label_does_not_consume_next_form_field(field: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import ocr_credentials

    assert not ocr_credentials("密 码：\n" + field + "sample")


@pytest.mark.parametrize(
    ("prefix", "candidate", "suffix", "retained"),
    [
        ("会场：", "青竹厅", "", "青竹厅"),
        ("会议室\n", "白鹭室", "\n内部交流", "白鹭室"),
        ("会议室\n", "白鹭路12号303室", "", ""),
        ("会议场地：", "平安路三号楼二室", "", ""),
        ("会议地点：", "张明的办公室", "", ""),
        ("会议场地：", "王强私人工作室", "", ""),
        ("会议地点：", "王强的家客厅", "", ""),
        ("会议地点：", "陈家客厅", "", ""),
        ("会场：", "林总办公室", "", ""),
        ("会场：", "赵的茶室", "", ""),
        ("地址：", "青竹厅", "", ""),
        ("地址：", "育才路38号\n单据编号 618", "", "\n单据编号 618"),
        ("地址：", "育才路38号\n以", "上为本页内容", "\n以"),
        ("地址：", "育才路38号\n3号楼502室", "", ""),
        ("地址：", "育才路38号\n记录路66号", "", ""),
    ],
)
def test_ocr_address_boundaries(prefix: str, candidate: str, suffix: str, retained: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector

    text: Final = prefix + candidate + suffix
    hit: Final = dict(start=len(prefix), end=len(prefix + candidate), entity_type="STREET_ADDRESS", score=1.0)
    detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=_URL))
    context: Final = ScanContext(ocr_fields=range(1))
    with respx.mock as provider:
        provider.post(_URL + "/analyze").respond(json=[hit])
        result: Final = protect(
            (("attachment", text),), Privacy(scope="all"), Preferences(), detector=detector, context=context
        )
        assert tuple(text[start:end] for start, end, _ in result.edits[0]) == (
            () if candidate == retained else (candidate.removesuffix(retained),)
        )
        blocked: Final = protect(
            (("attachment", text),),
            Privacy(scope="all", rules={"ADDRESS": "block"}),
            Preferences(),
            detector=detector,
            context=context,
        )
        assert ("attachment", "ADDRESS") in blocked.block_reasons


def test_ocr_masked_credentials_do_not_assign_the_next_line_to_a_password() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector

    login: Final = "reader" + str(42)
    password: Final = "exercise-" + str(81)
    account: Final = "账 号：" + login
    secret: Final = "密码：" + password
    text: Final = f"表格\n{account}\n{secret}\n待发送"
    detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=_URL))
    with respx.mock as provider:
        analyze: Final = provider.post(_URL + "/analyze").respond(json=[])
        result: Final = protect(
            (("attachment", text),),
            Privacy(scope="all", rules={"SECRET": "mask", "ACCOUNT": "mask"}),
            Preferences(),
            detector=detector,
            context=ScanContext(ocr_fields=range(1)),
        )
        assert result.texts == ("表格\n账 号：[REDACTED]\n密码：[REDACTED]\n待发送",)
        assert json.loads(analyze.calls.last.request.content)["text"] == text.replace(
            account, " " * len(account)
        ).replace(secret, " " * len(secret))


@pytest.mark.parametrize(
    "prefix",
    [
        "account： 登 录 账 号：",
        "account：\taccount：",
        "public key： 公 钥：",
        "private key： 私 钥：",
        "api key： api key：",
    ],
)
def test_ocr_label_preserves_empty_field_before_confirmed_value(prefix: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector

    text: Final = prefix + "reader" + str(42)
    context: Final = ScanContext(ocr_fields=range(1))
    policy: Final = Privacy(
        scope="all", rules={"ACCOUNT": "mask", "SECRET": "mask", "PUBLIC_KEY": "mask", "PRIVATE_KEY": "mask"}
    )
    detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=_URL))
    with respx.mock as provider:
        analyze: Final = provider.post(_URL + "/analyze").respond(json=[])
        result: Final = protect(
            (("attachment", text + "\nReport"),), policy, Preferences(), detector=detector, context=context
        )
        assert result.texts == (prefix + "[REDACTED]\nReport",)
        assert json.loads(analyze.calls.last.request.content)["text"] == " " * len(text) + "\nReport"
        denied: Final = protect(
            (("attachment", text),), Privacy(scope="all"), Preferences(), detector=detector, context=context
        )
        assert denied.blocked and len(analyze.calls) == 1


@pytest.mark.parametrize("suffix", ["account", "account：", "account：part：value", "account：sample"])
def test_ocr_label_keeps_ambiguous_or_literal_account_values_masked(suffix: str) -> None:
    text: Final = "account： " + suffix
    result: Final = protect(
        (("body", text), ("attachment", text)),
        Privacy(scope="all", rules={"ACCOUNT": "mask"}),
        Preferences(),
        context=ScanContext(ocr_fields=range(1, 2)),
    )
    expected: Final = "account： [REDACTED]"
    assert result.texts == (expected, "account： account：[REDACTED]" if suffix == "account：sample" else expected)


def test_cjk_image_label_stays_visible_beside_a_narrow_value() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import OcrManager, redact_image_bytes

    pytest.importorskip("rapidocr_onnxruntime")
    path: Final = find_font_path(True)
    if not path:
        pytest.skip("The OCR integration suite needs a CJK font")
    source: Final = Image.new("RGB", (880, 150), "white")
    font: Final = ImageFont.truetype(path, 44)
    title: Final = "证件号"
    digits: Final = "3" * 18
    draw: Final = ImageDraw.Draw(source)
    draw.text((50, 42), title + "：" + digits, fill="black", font=font)
    original: Final = encode(source)
    lines: Final = OcrManager(LocalPresidioConfig(ocr_engine="rapidocr")).ocr_lines_for(original, cache=False)
    assert lines and len(lines) == 1
    line: Final = lines[0]
    start: Final = max(line.text.index(symbol) for symbol in "：:" if symbol in line.text) + 1
    rendered: Final = redact_image_bytes(original, ((line, ((start, len(line.text), ""),)),))
    assert rendered
    with Image.open(io.BytesIO(rendered)) as picture:
        label: Final = draw.textbbox((50, 42), title, font=font)
        assert picture.crop(label).tobytes() == source.crop(label).tobytes()
        left: Final = int(50 + draw.textlength(title + "：", font=font))
        assert picture.crop((left, 40, 850, 100)).getextrema() == ((255, 255),) * 3

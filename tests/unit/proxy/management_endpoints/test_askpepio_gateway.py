"""Managed text chat protection, input validation and opt-in behavior."""

from __future__ import annotations

from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.askpepio.gateway_policy import (
    Catalog,
    Keyword,
    ModelRule,
    Preferences,
    Privacy,
    protect,
)
from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, check_route, enabled


def test_only_managed_keys_are_restricted_and_only_after_enabling(monkeypatch: pytest.MonkeyPatch) -> None:
    device: Final = UserAPIKeyAuth(metadata={"askpepio_instance_id": "device"})
    monkeypatch.delenv("ASKPEPIO_GATEWAY_V2_ENABLED", raising=False)
    assert not enabled(device)
    check_route(device, "/v1/responses", "POST")
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    check_route(UserAPIKeyAuth(), "/v1/responses", "POST")
    check_route(device, "/v1/models", "GET")
    check_route(device, "/v1/chat/completions", "POST")
    with pytest.raises(HTTPException, match="unsupported_managed_route"):
        check_route(device, "/v1/responses", "POST")
    with pytest.raises(ValidationError):
        Chat.model_validate({"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": [{}]})
    with pytest.raises(ValidationError):
        Chat.model_validate({"model": "m", "messages": [{"role": "user", "content": "x"}], "api_base": "untrusted"})


def test_mandatory_terms_are_checked_in_every_part_and_block_wins_over_overlap() -> None:
    policy: Final = Privacy(
        scope="attachments",
        keywords=(
            Keyword(rule_id="short", term="星辰计划", mandatory=True),
            Keyword(rule_id="block", term="星辰计划预算", action="block"),
        ),
    )
    result: Final = protect(
        (("body", "星 辰\u200b计　划 public@test.org"), ("attachment", "internal@test.org")), policy, Preferences()
    )
    assert not result.blocked
    assert result.texts[0].endswith(" public@test.org") and "星" not in result.texts[0]
    assert "internal" not in result.texts[1] and "internal" not in str(result.hits)
    assert set(result.restore.values()) == {"星 辰\u200b计　划", "internal@test.org"}
    denied: Final = protect((("body", "星 辰计 划预算"),), policy, Preferences())
    assert denied.blocked and not denied.texts and not denied.restore
    assert denied.hits[0].rule_id == "block"
    assert not protect((("body", "星辰\n计划"),), policy, Preferences()).hits


def test_per_agent_choice_cannot_weaken_org_mask_or_credential_block() -> None:
    keyword: Final = Keyword(rule_id="term", term="ORION", action="replace")
    policy: Final = Privacy(scope="user", rules={"TERM": "mask"}, keywords=(keyword,))
    assert not protect((("body", "ＯＲＩＯＮ"),), policy, Preferences()).hits
    masked: Final = protect((("body", "ＯＲＩＯＮ"),), policy, Preferences(body_opt_in=True))
    assert masked.texts == ("[REDACTED]",) and not masked.restore
    assert protect((("attachment", "API_KEY=" + "synthetic"),), policy, Preferences()).blocked
    strict: Final = Privacy(rules={"TERM": "block"}, keywords=(keyword,))
    assert protect((("body", "Orion"),), strict, Preferences()).blocked
    disabled: Final = Privacy(scope="all", keywords=(keyword.model_copy(update={"enabled": False}),))
    assert not protect((("body", "Orion"),), disabled, Preferences()).hits
    with pytest.raises(ValidationError):
        Privacy(keywords=(keyword, Keyword(rule_id="duplicate", term="O RION")))


def test_empty_member_list_and_disabled_default_are_not_valid_catalogs() -> None:
    with pytest.raises(ValidationError):
        Catalog(default="m", models=(ModelRule(model="m", name="test", members=()),))
    with pytest.raises(ValidationError):
        Catalog(default="m", models=(ModelRule(model="m", name="test", enabled=False),))


def test_legacy_binding_requires_matching_litellm_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import Provider, Providers

    item: Final = Provider(
        name="internal", provider_id="p", protocol="openai", endpoint="https://example.org/v1", credential="OLD_REF"
    )
    directory: Final = Providers(items=(item,))
    model: Final = ModelRule(model="mini", name="Mini", provider_id="p", code="private-mini")
    deployment: Final = {
        "model_name": "mini",
        "litellm_params": {"model": "openai/private-mini", "api_base": item.endpoint, "api_key": "local"},
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[deployment]))
    assert directory.available(model)
    assert not directory.available(model.model_copy(update={"code": "different"}))
    assert not Providers(items=(item.model_copy(update={"enabled": False}),)).available(model)
    other: Final = {
        "model_name": "mini",
        "litellm_params": {
            "model": "openai/private-mini",
            "api_base": "https://other.example.org/v1",
            "api_key": "local",
        },
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[deployment, other]))
    assert not directory.available(model)
    assert directory.available(ModelRule(model="mini", name="Mini"))


def test_router_group_prices_distinguish_free_missing_and_multiple_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    from decimal import Decimal

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import router_model, usd_cny_rate

    monkeypatch.delenv("ASKPEPIO_USD_CNY_RATE", raising=False)
    fx: Final = usd_cny_rate()
    assert fx == Decimal("7.2")
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {"model": "openai/test-catalog-" + suffix, "api_key": "local"},
                "model_info": {}
                if prompt is None
                else {
                    "input_cost_per_token": prompt,
                    "output_cost_per_token": completion,
                },
            }
            for group, suffix, prompt, completion in (
                ("multi", "one", 2e-6, 3e-6),
                ("multi", "two", 1e-6, 4e-6),
                ("free", "three", 0.0, 0.0),
                ("mixed", "four", 1e-6, 2e-6),
                ("mixed", "five", None, None),
            )
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    multi: Final = router_model("multi", fx)
    assert multi.variable_price and multi.rate
    assert (multi.rate.input_price, multi.rate.output_price) == (Decimal("14.4"), Decimal("28.8"))
    free: Final = router_model("free", fx)
    assert free.rate and free.rate.price(100, 100) == 0
    assert router_model("mixed", fx).rate is None
    assert router_model("absent", fx).rate is None


@pytest.mark.parametrize("value", ["0", "-1", "NaN", "Infinity", "invalid", "0.0000001"])
def test_invalid_conversion_is_not_silently_applied(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import usd_cny_rate

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", value)
    with pytest.raises(HTTPException, match="invalid_usd_cny_rate"):
        usd_cny_rate()


@pytest.mark.parametrize(
    ("first", "second", "third", "expected"),
    [
        ("WF-1203 / 242", "WF-1203 / 24 套", "WF-1203/24套", "WF-1203 / 24 套"),
        ("WF-1203 / 24 8", "WF-1203 / 24 套", "WF-1203/24套", "WF-1203 / 24 套"),
        ("WF-1203 / 242", "WF-1203 / 24 套", "WF-1203 / 28 套", "[OCR uncertain]"),
        ("WF-1203 / 242", "WF-1203 / 24 套", "", "[OCR uncertain]"),
        ("WF-1203 / 242", "WF-1203 / 242", "unneeded", "WF-1203 / 242"),
    ],
)
def test_receipt_quantity_requires_spatially_matching_ocr_consensus(
    first: str, second: str, third: str, expected: str
) -> None:
    import io

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio.gateway_files import LocalOCR

    date: Final = "12月23日补交包装清单"
    email: Final = "user@example.org"

    def read(image: object) -> tuple[OcrLine, ...]:
        assert isinstance(image, Image.Image)
        if image.width == 2500:
            return (
                OcrLine(first, ((0, len(first), (550, 80, 610, 96)),), 0.99),
                OcrLine(date, ((0, len(date), (550, 120, 740, 150)),), 0.99),
                OcrLine(email, ((0, len(email), (550, 160, 730, 190)),), 0.99),
            )
        scale: Final = image.width // 512
        assert scale in (2, 3)
        value: Final = second if scale == 2 else third
        assert value != "unneeded"
        other: Final = OcrLine("999", ((0, 3, (226 * scale, 45 * scale, 286 * scale, 61 * scale)),), 0.99)
        target: Final = OcrLine(value, ((0, len(value), (226 * scale, 80 * scale, 286 * scale, 96 * scale)),), 0.98)
        schedule: Final = OcrLine(date, ((0, len(date), (226 * scale, 120 * scale, 416 * scale, 150 * scale)),), 0.99)
        return (other, target, schedule) if value else (other, schedule)

    buf: Final = io.BytesIO()
    Image.new("RGB", (2500, 1200), "white").save(buf, format="PNG")
    text: Final = LocalOCR(backend=read).read(buf.getvalue())
    assert text == "\n".join((expected, date, email))
    protected: Final = protect((("attachment", text),), Privacy(scope="attachments"), Preferences())
    assert protected.texts == (f"{expected}\n{date}\n{protected.hits[0].placeholder}",)
    assert tuple(protected.restore.values()) == (email,)


def test_inline_receipt_rechecks_high_confidence_ocr_before_applying_attachment_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import io
    import json
    import sys
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand, local_ocr

    class Reader:
        def __call__(self, image: object) -> tuple[tuple[object, ...], None]:
            assert isinstance(image, np.ndarray)
            scale: Final = image.shape[1] // 200
            points: Final = ((20, 10), (100, 10), (100, 26), (20, 26))
            quad: Final = tuple((x * scale, y * scale) for x, y in points)
            return ((quad, "242" if scale == 1 else "24 套", 0.99),), None

    monkeypatch.setenv("PII_OCR_ENGINE", "rapidocr")
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", SimpleNamespace(RapidOCR=Reader))
    buf: Final = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    uri: Final = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    picture: Final = {"type": "image_url", "image_url": {"url": uri}}
    raw: Final = json.dumps({"model": "mini", "messages": [{"role": "user", "content": [picture]}]}).encode()
    local_ocr.cache_clear()
    try:
        body, layout = expand(raw)
    finally:
        local_ocr.cache_clear()
    assert layout.attachments == {0}
    assert body == {"model": "mini", "messages": [{"role": "user", "content": "image.png\n24 套"}]}
    policy: Final = Privacy(keywords=(Keyword(rule_id="unit", term="24套", action="block"),))
    result: Final = protect((("attachment", Chat.model_validate(body).messages[0].content),), policy, Preferences())
    assert result.blocked and not result.texts


def test_ocr_review_preserves_first_pass_credentials_and_unrelated_date_text() -> None:
    import io

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio.gateway_files import LocalOCR

    secret: Final = "password" + "=" + "synthetic123"
    date: Final = "12月23日补交包装清单"

    def read(image: object) -> tuple[OcrLine, ...]:
        assert isinstance(image, Image.Image)
        if image.width == 200:
            return (
                OcrLine(secret, ((0, len(secret), (20, 10, 100, 25)),), 0.93),
                OcrLine(date, ((0, len(date), (20, 50, 120, 65)),), 0.92),
            )
        assert image.width == 400
        return (
            OcrLine("123", ((0, 3, (40, 20, 200, 50)),), 0.97),
            OcrLine("12月23日补交包装请单", ((0, len(date), (40, 100, 240, 130)),), 0.97),
        )

    buf: Final = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    text: Final = LocalOCR(backend=read).read(buf.getvalue())
    assert text == f"{secret}\n{date}"
    assert protect((("attachment", text),), Privacy(), Preferences()).blocked


def test_ocr_bounds_dense_table_retries_and_never_reuses_crops_between_images() -> None:
    import io
    from collections import Counter

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio.gateway_files import LocalOCR

    calls: Final[Counter[int]] = Counter()

    def read(image: object) -> tuple[OcrLine, ...]:
        assert isinstance(image, Image.Image)
        calls[image.width] += 1
        if image.width == 3600:
            return tuple(OcrLine("42", ((0, 2, (x, 30, x + 32, 45)),), 0.98) for x in range(60, 3500, 600))
        return ()

    buf: Final = io.BytesIO()
    Image.new("RGB", (3600, 300), "white").save(buf, format="PNG")
    reader: Final = LocalOCR(backend=read)
    for _ in range(2):
        assert reader.read(buf.getvalue()) == "\n".join(("42",) * 6)
    assert calls == {3600: 2, 1024: 8, 1536: 8}


def test_ocr_retry_failure_cannot_fall_back_to_an_unverified_number() -> None:
    import io

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio.gateway_files import LocalOCR

    def read(image: object) -> tuple[OcrLine, ...]:
        assert isinstance(image, Image.Image)
        if image.width == 200:
            return (OcrLine("242", ((0, 3, (20, 10, 100, 25)),), 0.72),)
        raise RuntimeError("unavailable")

    buf: Final = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    with pytest.raises(HTTPException, match="local_ocr_unavailable") as err:
        LocalOCR(backend=read).read(buf.getvalue())
    assert err.value.status_code == 503


def test_office_inline_parts_are_replaced_by_text_and_block_rules_span_runs() -> None:
    import base64
    import io
    import json
    import zipfile

    from litellm.proxy.management_endpoints.askpepio.gateway_files import File, expand, extract

    buf: Final = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<doc><p><r><t>星辰</t></r><r><t> 计划</t></r></p></doc>")
    encoded: Final = base64.b64encode(buf.getvalue()).decode()
    payload: Final = {
        "model": "mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"},
                    {"type": "file", "file": {"filename": "info.docx", "file_data": encoded}},
                ],
            }
        ],
    }
    expanded, layout = expand(json.dumps(payload).encode())
    parsed: Final = Chat.model_validate(expanded)
    assert layout.attachments == {1} and layout.indexes == (0, 0)
    assert parsed.messages[0].content == "ab"
    assert parsed.messages[1].content == "info.docx\n星辰 计划"
    assert encoded not in str(expanded)
    policy: Final = Privacy(keywords=(Keyword(rule_id="r", term="星辰计划", action="block"),))
    assert protect((("attachment", parsed.messages[1].content),), policy, Preferences()).blocked
    sheet: Final = io.BytesIO()
    with zipfile.ZipFile(sheet, "w") as z:
        z.writestr("xl/sharedStrings.xml", "<sst><si><t>internal@test.org</t></si></sst>")
        z.writestr("xl/worksheets/sheet1.xml", '<sheet><row><c t="s"><v>0</v></c></row></sheet>')
    value: Final = extract(File(filename="data.xlsx", file_data=base64.b64encode(sheet.getvalue()).decode()))
    assert value == "data.xlsx\ninternal@test.org"
    protected: Final = protect((("attachment", value),), Privacy(scope="attachments"), Preferences())
    assert "internal@test.org" not in protected.texts[0] and protected.hits[0].category == "EMAIL"


def test_unreadable_or_remote_attachments_never_fall_back_to_original_content() -> None:
    import base64
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import File, expand, extract

    for name in ("x.docx", "x.xlsm", "x.exe", "x.pdf"):
        with pytest.raises(HTTPException):
            extract(File(filename=name, file_data=base64.b64encode(b"invalid").decode()))
    url: Final = {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}}
    body: Final = {"messages": [{"role": "user", "content": [url]}]}
    with pytest.raises(HTTPException, match="inline_image_required"):
        expand(json.dumps(body).encode())


@pytest.mark.parametrize("metadata", [None, {}, {"session_id": "private-session", "context": {"turn": 1}}])
def test_openclaw_streaming_request_and_parallel_tool_history_survive_expansion(
    metadata: dict[str, object] | None,
) -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand

    calls: Final = [
        {"id": key, "type": "function", "function": {"name": "lookup", "arguments": '{"item":"a"}'}}
        for key in ("call_1", "call_2")
    ]
    body: Final = {
        "model": "demo",
        "stream": True,
        "store": False,
        "metadata": metadata,
        "reasoning_effort": "low",
        "stream_options": {"include_usage": True},
        "tools": [
            {"type": "function", "function": {"name": "lookup", "strict": False, "parameters": {"type": "object"}}}
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "messages": [
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "call_2", "name": "lookup", "content": "second"},
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "first"}]},
        ],
    }
    fields, layout = expand(json.dumps(body).encode())
    chat: Final = Chat.model_validate(fields)
    assert layout.indexes == (0, 1, 2, 3)
    assert chat.messages[1].model_dump(mode="json", exclude_none=True)["tool_calls"] == calls
    assert chat.messages[2].tool_call_id == "call_2"
    assert chat.messages[3].content == "first"
    assert chat.model_dump(mode="json", exclude_none=True)["tools"] == body["tools"]
    assert "metadata" not in chat.model_dump()
    assert "private-session" not in repr(chat)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "diagnostic"),
    [
        ({"prompt_cache_key": "private-value"}, "path=prompt_cache_key reason=extra_forbidden"),
        ({"metadata": "private-value"}, "path=metadata reason=dict_type"),
        ({"private-name\nforged": "private-value"}, "path=? reason=extra_forbidden"),
        ({"messages": [{"role": "assistant", "content": None}]}, "path=messages.0 reason=missing_content"),
        (
            {"messages": [{"role": "tool", "tool_call_id": "private-id", "content": "private-value"}]},
            "path=chat reason=unmatched_tool_result",
        ),
        (
            {"tools": [{"type": "function", "function": {"name": "private-name!"}}]},
            "path=tools.0.function.name reason=string_pattern_mismatch",
        ),
    ],
)
async def test_managed_rejection_logs_only_safe_fields(
    extra: dict[str, object], diagnostic: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import json

    from fastapi import Request

    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import prepare

    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    auth: Final = UserAPIKeyAuth(metadata={"askpepio_instance_id": "private-device"})
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": "private-content"}], **extra}

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": json.dumps(body).encode()}

    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions"}, receive)
    with caplog.at_level("WARNING", logger=verbose_proxy_logger.name), pytest.raises(HTTPException) as error:
        await prepare(request, auth)
    assert (error.value.status_code, error.value.detail) == (422, "managed_text_chat_required")
    assert f"event=managed_chat_rejected {diagnostic}" in caplog.messages
    assert "private-" not in caplog.text and "forged" not in caplog.text


@pytest.mark.parametrize(
    "extra",
    [
        {"store": True},
        {"metadata": ["invalid"]},
        {"metadata": {}, "litellm_metadata": {"turn_off_message_logging": False}},
        {"metadata": {}, "api_base": "override"},
        {"api_key": "override"},
        {"user_config": {}},
        {"tools": [{"type": "web_search"}]},
        {"tools": [{"type": "function", "function": {"name": "lookup", "api_base": "override"}}]},
        {"messages": [{"role": "tool", "content": "unbound"}]},
        {"messages": [{"role": "user", "content": "test", "tool_call_id": "call_1"}]},
        {"messages": [{"role": "assistant", "content": None}]},
    ],
)
def test_managed_chat_rejects_unsafe_options_and_malformed_tool_messages(extra: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Chat.model_validate({"model": "demo", "messages": [{"role": "user", "content": "test"}], **extra})


def test_long_openclaw_history_preserves_and_protects_the_last_tool_result() -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    history: Final = "history " * 14000
    email: Final = "tail@example.org"
    call: Final = {"id": "one", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    body: Final = {
        "model": "demo",
        "stream": True,
        "metadata": {},
        "tools": [{"type": "function", "function": {"name": "lookup", "description": email}}],
        "messages": [
            {"role": "system", "content": history},
            {"role": "user", "content": "lookup"},
            {"role": "assistant", "tool_calls": [call], "content": None},
            {"role": "tool", "tool_call_id": "one", "content": history + email},
        ],
    }
    fields, _ = expand(json.dumps(body).encode())
    chat: Final = Chat.model_validate(fields)
    result, messages, tools = protect_chat(
        chat.messages, chat.tools, ("body",) * 4, Privacy(scope="all"), Preferences()
    )
    assert tools and tools[0].function.description
    alias: Final = tools[0].function.description
    assert result.restore[alias] == email
    assert messages[0].content == history
    assert messages[-1].tool_call_id == "one" and messages[-1].content == history + alias


def test_long_text_part_is_scanned_to_the_end_for_blocked_secrets() -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    part: Final = {"type": "text", "text": "context " * 30000 + "password=synthetic"}
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": [part]}]}
    fields, _ = expand(json.dumps(body).encode())
    chat: Final = Chat.model_validate(fields)
    result, messages, _ = protect_chat(chat.messages, None, ("body",), Privacy(), Preferences())
    assert result.blocked and not messages


def test_managed_text_budget_includes_tool_schema_and_rejects_excess_without_truncation() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import MAX_CHAT_CHARS, protect_chat

    message: Final = {"role": "user", "content": "x" * MAX_CHAT_CHARS}
    with pytest.raises(ValidationError, match="chat_text_limit"):
        Chat.model_validate({"model": "demo", "messages": [message, {"role": "user", "content": "x"}]})
    tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    chat: Final = Chat.model_validate({"model": "demo", "messages": [message], "tools": [tool]})
    with pytest.raises(HTTPException, match="managed_text_limit"):
        protect_chat(chat.messages, chat.tools, ("body",), Privacy(), Preferences())


def test_tool_definitions_arguments_and_results_share_aliases_without_breaking_json() -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    email: Final = "sample@example.org"
    args: Final = json.dumps({"nested": [{"address": email, "count": 2}]}).replace("@", r"\u0040")
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": email,
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string", "description": email}},
                        },
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "messages": [
                {"role": "user", "content": email},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": email,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": args}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": email},
            ],
        }
    )
    result, messages, tools = protect_chat(
        chat.messages, chat.tools, ("body", "body", "body"), Privacy(scope="all"), Preferences()
    )
    alias: Final = messages[0].content
    assert result.restore == {alias: email}
    assert alias != email
    assert tools and tools[0].function.description == alias
    assert tools[0].function.parameters == {
        "type": "object",
        "properties": {"query": {"type": "string", "description": alias}},
    }
    assert messages[1].reasoning_content == messages[2].content == alias
    assert messages[1].tool_calls and messages[1].tool_calls[0].id == messages[2].tool_call_id
    assert json.loads(messages[1].tool_calls[0].function.arguments) == {"nested": [{"address": alias, "count": 2}]}


@pytest.mark.parametrize("location", ["description", "schema", "arguments", "result"])
def test_mandatory_privacy_rules_cover_tools_without_user_opt_in(location: str) -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    policy: Final = Privacy(keywords=(Keyword(rule_id="blocked", term="restricted", action="block"),))
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "restricted" if location == "description" else "search",
                        "parameters": {
                            "type": "object",
                            "description": "restricted" if location == "schema" else "input",
                        },
                    },
                }
            ],
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": json.dumps({"query": "restricted" if location == "arguments" else "ok"}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "restricted" if location == "result" else "ok"},
            ],
        }
    )
    result, messages, tools = protect_chat(chat.messages, chat.tools, ("body", "body"), policy, Preferences())
    assert result.blocked and not messages and tools is None


def test_structured_secret_is_blocked_or_masked_without_shifting_following_values() -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    call: Final = {
        "id": "one",
        "type": "function",
        "function": {
            "name": "demo",
            "arguments": json.dumps({"params": {"password": "synthetic", "visible": "after"}, "limit": 3}),
        },
    }
    message: Final = Message.model_validate({"role": "assistant", "content": "", "tool_calls": [call]})
    denied, _, _ = protect_chat((message,), None, ("body",), Privacy(), Preferences())
    assert denied.blocked
    masked, messages, _ = protect_chat(
        (message,), None, ("body",), Privacy(scope="all", rules={"SECRET": "mask"}), Preferences()
    )
    assert not masked.restore and messages[0].tool_calls
    assert json.loads(messages[0].tool_calls[0].function.arguments) == {
        "params": {"password": "[REDACTED]", "visible": "after"},
        "limit": 3,
    }


def test_orphan_tool_results_and_undeclared_tool_selection_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Unmatched tool result"):
        Chat.model_validate(
            {"model": "demo", "messages": [{"role": "tool", "tool_call_id": "other", "content": "result"}]}
        )
    with pytest.raises(ValidationError, match="declared tool"):
        Chat.model_validate(
            {
                "model": "demo",
                "messages": [{"role": "user", "content": "test"}],
                "tool_choice": {"type": "function", "function": {"name": "unknown"}},
            }
        )


def test_default_org_access_and_explicit_restrictions(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timezone

    from litellm.proxy.management_endpoints.askpepio.models import AdminGrantRecord, OrganizationMembershipRecord

    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    grant: Final = AdminGrantRecord(
        grant_id="grant",
        issuer="issuer",
        subject="subject",
        litellm_user_id="operator",
        role="org_admin",
        scopes=("usage.read", "member.manage", "instance.manage"),
        created_at=now,
        updated_at=now,
    )
    member: Final = OrganizationMembershipRecord(user_id="operator", organization_id="org", user_role="org_admin")
    monkeypatch.delenv("ASKPEPIO_GATEWAY_V2_ENABLED", raising=False)
    assert member.allowed_scopes(grant) == frozenset(grant.scopes)
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    assert member.allowed_scopes(grant) == frozenset(grant.scopes) | {
        "gateway.models.read",
        "gateway.models.write",
        "gateway.privacy.read",
        "gateway.privacy.write",
        "gateway.privacy.test",
        "gateway.providers.read",
        "gateway.audit.read",
        "budget.read",
        "budget.write",
    }
    revoked: Final = member.model_copy(update={"setup_scopes": (), "setup_extended": True})
    assert revoked.allowed_scopes(grant) == frozenset(grant.scopes)
    assert member.allowed_scopes(grant.model_copy(update={"scopes": ("usage.read",)})) == {"usage.read"}


def test_provider_limits_require_all_possible_routes() -> None:
    catalog: Final = Catalog(
        default="demo", models=(ModelRule(model="demo", name="Demo"),), member_providers={"alice": ("one",)}
    )
    assert catalog.permits_providers("alice", ("one",))
    assert not catalog.permits_providers("alice", ("one", "two"))
    assert not catalog.permits_providers("alice", ())
    assert catalog.permits_providers("bob", ("two",))

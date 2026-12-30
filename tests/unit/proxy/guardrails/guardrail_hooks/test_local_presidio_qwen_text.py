from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException

from litellm.caching.dual_cache import DualCache
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ManagedSession, ScanContext
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import LocalPresidioGuardrail
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import (
    Preferences,
    Privacy,
    mask_spend_texts,
    protect,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector
from litellm.types.utils import GenericGuardrailAPIInputs

_ONNX: Final = "http://127.0.0.1:5001"
_QWEN: Final = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
_DATE: Final = "1990年5月12日"
_TEXT: Final = "他出生于" + _DATE + "。"
_POLICY: Final = Privacy(scope="all", rules={"DATE_OF_BIRTH": "mask"})


def _config(**settings: object) -> LocalPresidioConfig:
    return LocalPresidioConfig.from_env(
        {
            "remote_analyzer_url": _ONNX,
            "qwen_text_enabled": True,
            "attachment_vision": {
                "enabled": True,
                "base_url": _QWEN,
                "api_key": "<API_KEY>",
                "endpoint_scope": "external",
                "allow_external_pages": True,
            },
            **settings,
        }
    )


def _reply(*items: tuple[str, str], finish: str = "stop", model: str = "qwen3.8-27b") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps({"items": items})}}],
        },
    )


@pytest.mark.parametrize(
    ("text", "qwen"),
    (
        ("交" * 1199, False),
        ("交" * 1200, True),
        ("交" * 3200, True),
        ("验收发生于" + _DATE, False),
        ("生产日期为" + _DATE, False),
        ("学生于" + _DATE + "报到。", False),
        ("陈先生于" + _DATE + "签收。", False),
        ("产生日志：" + _DATE, False),
        ("故障发生日期：" + _DATE, False),
        ("出生日期：2025年2月29日", True),
        ("她的生日为" + _DATE, True),
        (_TEXT, True),
    ),
)
def test_individual_fields_use_only_the_selected_service(text: str, qwen: bool) -> None:
    with respx.mock as provider:
        if qwen:
            route = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply())
        else:
            route = provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect((("body", text),), _POLICY, Preferences(), detector=PiiDetector(_config()))
        if qwen and _DATE in text:
            assert _DATE not in result.texts[0]
        else:
            assert result.texts == (text,)
        assert route.call_count == 1


def test_threshold_override_and_environment_are_used_before_packing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_QWEN_TEXT_MIN_CHARS", "7")
    ctx: Final = ScanContext(instructions=frozenset({0}), local_fields=frozenset({0}), dialogue=frozenset({1, 2}))
    with respx.mock as provider:
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply())
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        for config in (_config(), _config(qwen_text_min_chars=8)):
            result = protect(
                (("body", _TEXT), ("body", "甲" * 7), ("body", "乙" * 6)),
                Privacy(),
                Preferences(body_opt_in=True),
                detector=PiiDetector(config),
                context=ctx,
            )
            assert result.texts[1:] == ("甲" * 7, "乙" * 6)
        assert qwen.call_count == 1
        assert json.loads(qwen.calls[0].request.content)["messages"][-1]["content"] == "甲" * 7
        assert onnx.call_count == 2


@pytest.mark.parametrize(
    "metadata",
    [
        {"local_only": True},
        {"no_retention": True},
        {"allowed_regions": ["elsewhere"]},
        {"allowed_recipients": ["another"]},
        {"privacy_policy": {"no_retention": True}},
        {"require_privacy_authorization": True},
    ],
)
def test_restricted_requests_never_use_qwen(metadata: Mapping[str, object]) -> None:
    with respx.mock as provider:
        provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect(
            (("body", _TEXT),), _POLICY, Preferences(), detector=PiiDetector(_config()), metadata=metadata
        )
        assert _DATE not in result.texts[0]


@pytest.mark.parametrize(
    ("label", "value"),
    (("他生于", "1993年7月16日"), ("生日为", "1990-05-12"), ("出生日期：", "2000/2/29"), ("DOB: ", "1989-11-07")),
)
def test_restricted_birthdate_matches_only_the_labeled_date(label: str, value: str) -> None:
    text: Final = f"验收发生于2025年5月12日。{label}{value}。交付日期为2026-03-07。"
    with respx.mock as provider:
        provider.post(_ONNX + "/analyze").respond(json=[])
        result: Final = protect(
            (("body", text),), _POLICY, Preferences(), detector=PiiDetector(_config()), metadata={"no_retention": True}
        )
        assert tuple(text[start:end] for start, end, _ in result.edits[0]) == (value,)


def test_qwen_reuses_signed_offsets_without_reusing_onnx_or_logging_results() -> None:
    context: Final = ScanContext(session=ManagedSession("example", DualCache()))
    text: Final = _TEXT + _DATE
    cfg: Final = _config()
    with respx.mock as provider:
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        original: Final = protect(
            (("body", text),),
            _POLICY,
            Preferences(),
            detector=PiiDetector(replace(cfg, qwen_text_enabled=False)),
            context=context,
        )
        assert original.texts == (text,)
        for _ in range(2):
            result = protect((("body", text),), _POLICY, Preferences(), detector=PiiDetector(cfg), context=context)
            assert _DATE not in result.texts[0]
            assert tuple(text[start:end] for start, end, _ in result.edits[0]) == (_DATE, _DATE)
        assert _DATE not in mask_spend_texts((text,), _POLICY, PiiDetector(cfg))[0]
        assert qwen.call_count == 1
        assert onnx.call_count == 2


@pytest.mark.parametrize(
    "response",
    [
        _reply(("DATE_OF_BIRTH", "absent")),
        _reply(("UNKNOWN", _DATE)),
        _reply(finish="length"),
        _reply(model="wrong"),
        httpx.Response(200, text="invalid"),
        httpx.Response(503),
    ],
)
def test_failed_qwen_does_not_pass_or_use_a_weaker_fallback(response: httpx.Response) -> None:
    with respx.mock as provider:
        provider.post(_QWEN + "/chat/completions").mock(return_value=response)
        with pytest.raises(HTTPException) as exc:
            protect(
                (("body", _TEXT),),
                _POLICY,
                Preferences(),
                detector=PiiDetector(_config(remote_analyzer_fallback_to_local=True)),
            )
        assert (exc.value.status_code, exc.value.detail) == (503, "privacy_detector_unavailable")


def test_qwen_text_receives_no_execution_secrets_and_offsets_survive() -> None:
    secret: Final = "fake" + "PrivateValue123"
    text: Final = "密码：" + secret + "。" + _TEXT
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask", "DATE_OF_BIRTH": "mask"})
    with respx.mock as provider:
        route: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        result: Final = protect((("body", text),), policy, Preferences(), detector=PiiDetector(_config()))
        assert secret not in json.loads(route.calls[0].request.content)["messages"][-1]["content"]
        assert secret not in result.texts[0]
        assert _DATE not in result.texts[0]


def test_qwen_timeout_fails_closed() -> None:
    with respx.mock as provider:
        provider.post(_QWEN + "/chat/completions").mock(side_effect=httpx.ReadTimeout("timeout"))
        with pytest.raises(HTTPException, match="privacy_detector_unavailable"):
            protect((("body", _TEXT),), _POLICY, Preferences(), detector=PiiDetector(_config()))


@pytest.mark.asyncio
async def test_apply_endpoint_obeys_request_restrictions_on_identical_text() -> None:
    guard: Final = LocalPresidioGuardrail(config=_config())
    inputs: Final = GenericGuardrailAPIInputs(texts=[_TEXT])
    with respx.mock as provider:
        qwen: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        onnx: Final = provider.post(_ONNX + "/analyze").respond(json=[])
        masked: Final = await guard.apply_guardrail(inputs, {}, "request")
        assert _DATE not in str(masked["texts"])
        restricted: Final = await guard.apply_guardrail(inputs, {"metadata": {"no_retention": True}}, "request")
        assert _DATE not in str(restricted["texts"])
        assert qwen.call_count == onnx.call_count == 1


@pytest.mark.asyncio
async def test_proxy_route_replaces_birthdates_but_keeps_the_system_prompt_local() -> None:
    guard: Final = LocalPresidioGuardrail(config=_config(pii_replace_enable=True, dual_check_enabled=False))
    data: Final = {"messages": [{"role": "system", "content": "生日提醒"}, {"role": "user", "content": _TEXT}]}
    with respx.mock as provider:
        route: Final = provider.post(_QWEN + "/chat/completions").mock(return_value=_reply(("DATE_OF_BIRTH", _DATE)))
        await guard.async_pre_call_hook(user_api_key_dict=None, cache=DualCache(), data=data, call_type="acompletion")
        assert route.call_count == 1
        assert _DATE not in data["messages"][1]["content"]
        assert json.loads(route.calls[0].request.content)["messages"][-1]["content"] == _TEXT

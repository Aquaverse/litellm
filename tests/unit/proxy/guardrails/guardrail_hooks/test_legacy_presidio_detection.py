from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import httpx
import pytest

from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
    PiiDetector,
    RemotePresidioOnnxAnalyzer,
    find_execution_secrets,
)
from litellm.types.utils import Choices, ModelResponse


def _remote_analyzer(client: httpx.Client) -> RemotePresidioOnnxAnalyzer:
    return RemotePresidioOnnxAnalyzer(base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client))


def _outbound_message(data: Mapping[str, object]) -> str:
    messages: Final = data["messages"]
    assert isinstance(messages, list)
    first: Final = messages[0]
    assert isinstance(first, dict)
    content: Final = first["content"]
    assert isinstance(content, str)
    return content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "value", "kind"),
    (
        ("My bank number is 00012345.", "00012345", "US_BANK_NUMBER"),
        ("Bank account: 00012345", "00012345", "US_BANK_NUMBER"),
        ("US bank account number: 000987654321", "000987654321", "US_BANK_NUMBER"),
        ("My driving permit is 00001234.", "00001234", "US_DRIVER_LICENSE"),
        ("Driver's license: D1234567", "D1234567", "US_DRIVER_LICENSE"),
        ("Gehaltsabrechnung\nSteuer-ID: 72123456789", "72123456789", "DE_TAX_ID"),
        ("SV-Nummer: 12010199Z123", "12010199Z123", "DE_SV_NUMBER"),
        ("Sozialversicherungsnummer: 12010190A123", "12010190A123", "DE_SV_NUMBER"),
        ("Call me at 555-0199.", "555-0199", "PHONE_NUMBER"),
        ("My phone: +81 90 0000 0000", "+81 90 0000 0000", "PHONE_NUMBER"),
        ("Telefon: 069/123456", "069/123456", "PHONE_NUMBER"),
        ("请联系张三确认发货。", "张三", "PERSON"),
        ("通知李明核实订单。", "李明", "PERSON"),
        ("王五先生今天来访。", "王五", "PERSON"),
        ("收到，张晓明女士明天出差。", "张晓明", "PERSON"),
        ("欧阳明先生已确认。", "欧阳明", "PERSON"),
        ("IBAN: DE00 0000 0000 0000 0000 00", "DE00 0000 0000 0000 0000 00", "IBAN_CODE"),
        ("IBAN: GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 32", "IBAN_CODE"),
        ("SSN: 078-05-1120", "078-05-1120", "US_SSN"),
        ("身份证：110101199001011234", "110101199001011234", "CN_ID_CARD"),
    ),
)
async def test_labeled_values_survive_remote_misses_and_round_trip(text: str, value: str, kind: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        guardrail: Final = LocalPresidioGuardrail(
            config=LocalPresidioConfig(pii_replace_enable="true"),
            dependencies=LocalPresidioDependencies(analyzer=_remote_analyzer(client)),
        )
        managed: Final = guardrail.managed_detector.detect_managed_spans(text)
        assert {(text[start:end], category) for start, end, category, _ in managed} == {(value, kind)}
        data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": text}]}
        await guardrail.async_pre_call_hook(data=data)
        outbound: Final = _outbound_message(data)
        assert value not in outbound
        reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": outbound}}])
        restored: Final = await guardrail.async_post_call_success_hook(
            data=data, user_api_key_dict=UserAPIKeyAuth(), response=reply
        )
        assert isinstance(restored, ModelResponse)
        choice: Final = restored.choices[0]
        assert isinstance(choice, Choices)
        assert choice.message.content == text


def test_local_candidates_do_not_override_stronger_analyzer_scores() -> None:
    text: Final = "Driver's license: D1234567"
    start: Final = text.index("D1234567")
    hit: Final = {"entity_type": "US_DRIVER_LICENSE", "start": start, "end": len(text), "score": 0.99}
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[hit]))) as client:
        config: Final = LocalPresidioConfig(min_confidence_threshold=0.95)
        detector: Final = PiiDetector(config, analyzer=_remote_analyzer(client))
        assert detector.detect_pii_spans(text)[1] == ((start, len(text), "US_DRIVER_LICENSE", 0.99),)


@pytest.mark.parametrize(
    "text",
    (
        "Invoice: 000123456789. Reference: 00001234.",
        "Order 12010199Z123",
        "Invoice number DE00 0000 0000 0000 0000 00",
        "Tracking reference D1234567",
        "Order 555-0199, invoice 030-12345.",
        "请联系客户确认发货。",
        "客户先生今天来访。",
        "各位女士下午好。",
        "常见女士服装。",
        "高端女士手表。",
        "王五今天来访。",
        "先生今天来访。",
        "新产品经理今天来访。",
        "bank number is 1234567 or 00012345678900001234",
        "bank account00012345",
        "Driver's license: D1234-567@example.com",
        "订单编号 72123456789。",
    ),
)
def test_legacy_candidates_require_local_evidence(text: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=_remote_analyzer(client))
        assert detector.detect_managed_spans(text) == ()


def test_identifier_rescue_respects_entity_selection_and_switches() -> None:
    config: Final = LocalPresidioConfig(entities=("DE_TAX_ID", "DE_SV_NUMBER", "IBAN_CODE"), detect_de_id=False)
    text: Final = (
        "Gehaltsabrechnung\nSteuer-ID: 72123456789, SV-Nummer: 12010199Z123\nIBAN: DE00 0000 0000 0000 0000 00\n"
        "US bank account number: 00012345, Driver's license: D1234567, Call me at 555-0199."
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        detector: Final = PiiDetector(config, analyzer=_remote_analyzer(client))
        assert detector.detect_managed_spans(text) == ()


@pytest.mark.parametrize(
    "text",
    (
        "Login account: 00012345",
        "account: 00012345",
        "Online bank account: 00012345",
        "Bank account: 00012345abcd",
        "Bank account: 00012345@example.com",
        "Bank account: 00012345-99",
        "Bank account: alice@example.com",
        "登录账号：alice@example.com",
    ),
)
def test_numeric_bank_field_does_not_relax_login_account_protection(text: str) -> None:
    assert [item.entity_type for item in find_execution_secrets(text)] == ["LOGIN_ACCOUNT"]

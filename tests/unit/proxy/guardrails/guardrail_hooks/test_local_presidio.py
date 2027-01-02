from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import AsyncGenerator, Mapping, Sequence
from ipaddress import IPv4Interface
from pathlib import Path
from typing import Final

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

import custom_presidio
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    initialize_standard_callback_dynamic_params,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.address_rules import find_addresses
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.dual_check import (
    mint_internal_classifier_context,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.errors import (
    DetectorExecutionError,
    RecipientPolicyViolationError,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import redact_image_bytes
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    DetectedEntity,
    GuardrailAuditRecord,
    OcrLine,
    RecognizerResultProtocol,
    SemanticCheckResult,
    SemanticSpan,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.protocol_adapter import compute_payload_version
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
    PiiDetector,
    RegexFallbackAnalyzer,
    RemotePresidioOnnxAnalyzer,
    detect_language,
    iter_execution_secret_candidates,
    looks_german_document,
    normalize_spans,
    resolve_overlaps,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.surrogates import (
    ConversationAnonymizer,
    fake_cn_id,
    fake_credit_card,
    fake_iban,
)
from litellm.proxy.guardrails.guardrail_registry import (
    InMemoryGuardrailHandler,
    guardrail_class_registry,
    guardrail_initializer_registry,
)
from litellm.types.guardrails import Guardrail, GuardrailEventHooks, LitellmParams, SupportedGuardrailIntegrations
from litellm.types.utils import GenericGuardrailAPIInputs
from litellm.utils import get_non_default_completion_params


class _StubAnalyzer:
    """Deterministic analyzer combining regex patterns with explicit test NER phrases."""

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
        found: list[RecognizerResultProtocol] = list(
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
                found.append(DetectedEntity(pos, pos + len(phrase), entity_type, 0.9))
                cursor = pos + len(phrase)
        return tuple(found)


class _StubModelProvider:
    def __init__(self, mapping_by_original: Mapping[str, str]) -> None:
        self.timeout_seconds: Final = 5.0
        self._mapping: Final = mapping_by_original

    async def generate(
        self,
        items: Sequence[Mapping[str, str]],
        existing_mappings: Sequence[Mapping[str, str]],
    ) -> Mapping[str, str]:
        _ = existing_mappings
        return {item["id"]: self._mapping[item["original"]] for item in items if item["original"] in self._mapping}


def _luhn_valid(card_text: str) -> bool:
    digits: Final = [int(ch) for ch in card_text if ch.isdigit()]
    total = 0
    parity: Final = len(digits) % 2
    for idx, val in enumerate(digits):
        d = val * 2 if idx % 2 == parity else val
        total += d - 9 if d > 9 else d
    return len(digits) == 16 and total % 10 == 0


def _iban_mod97_valid(iban_text: str) -> bool:
    compact: Final = "".join(iban_text.split())
    rearranged: Final = compact[4:] + compact[:4]
    numeric: Final = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def _cn_id_checksum_valid(cn_id: str) -> bool:
    if len(cn_id) != 18:
        return False
    weights: Final = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
    codes: Final = "10X98765432"
    expected: Final = codes[sum(int(d) * w for d, w in zip(cn_id[:17], weights)) % 11]
    return cn_id[-1] == expected


def _build_runtime_api_secret() -> str:
    prefix: Final = "s" + "k"
    return f"{prefix}-{'a9B8c7D6e5F4g3H2i1J0kLmN'}"


def _build_runtime_pem_block() -> str:
    dashes: Final = "-" * 5
    kind: Final = "PRIVATE" + " " + "KEY"
    return f"{dashes}BEGIN {kind}{dashes}\nMIIBVwIBADANBgkqhkiG9w0BAQEFAASC\n{dashes}END {kind}{dashes}"


def test_guardrail_auto_discovery_and_bidirectional_mode_promotion() -> None:
    key: Final = SupportedGuardrailIntegrations.LOCAL_PRESIDIO.value
    assert key == "local_presidio"
    assert guardrail_class_registry[key] is LocalPresidioGuardrail
    assert callable(guardrail_initializer_registry[key])

    params: Final = LitellmParams(guardrail="local_presidio", mode="pre_call", default_on=True)
    guardrail: Final = LocalPresidioGuardrail(
        guardrail_name="test-local-presidio",
        event_hook=params.mode,
        default_on=bool(params.default_on),
    )
    assert guardrail.should_run_guardrail({}, GuardrailEventHooks.pre_call) is True
    assert guardrail.should_run_guardrail({}, GuardrailEventHooks.post_call) is True

    import litellm

    registry: Final = InMemoryGuardrailHandler()
    registered: Final = registry.initialize_guardrail(
        guardrail=Guardrail(
            guardrail_name="test-registry-local-pii",
            litellm_params={  # pyright: ignore[reportArgumentType]  # YAML config passes raw dict before parsing
                "guardrail": "local_presidio",
                "mode": ["pre_call", "post_call"],
                "default_on": True,
                "show_replacements": True,
            },
        ),
        source="config",
    )
    assert registered is not None
    guardrail_id: Final = registered.get("guardrail_id")
    assert isinstance(guardrail_id, str)
    callback: Final = registry.guardrail_id_to_custom_guardrail[guardrail_id]
    try:
        assert isinstance(callback, LocalPresidioGuardrail)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(callback)


@pytest.mark.parametrize("phrase", ("购物路径在复盘", "支付路径在优化"))
def test_checkout_labels_preserve_real_street_detection(phrase: str) -> None:
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=_StubAnalyzer())
    sample: Final = f"{phrase}，请送到文园路406号。"
    spans: Final = detector.detect_pii_spans(sample)[1]
    assert [sample[start:end] for start, end, kind, _ in spans if kind == "STREET_ADDRESS"] == ["文园路406号"]


def test_chinese_identifiers_names_addresses_and_false_positive_exclusions(tmp_path: Path) -> None:
    public_file: Final = tmp_path / "public_persons.txt"
    public_file.write_text("苏轼|苏东坡\n", encoding="utf-8")

    cfg: Final = LocalPresidioConfig(public_persons_path=str(public_file))
    detector: Final = PiiDetector(cfg, analyzer=_StubAnalyzer({"苏轼": "PERSON", "明白": "PERSON"}))

    sample: Final = (
        "我叫张伟，明白你的思路，手机号是138-0013-8000，身份证 110101199001011234，"
        "住在湖北省武汉市洪山区文园路406号，很喜欢苏轼的诗词，周末去逛大街。"
    )
    lang, spans, hit = detector.detect_pii_spans(sample)
    assert lang == "zh"
    assert hit is False

    extracted: Final = {(sample[s:e], kind) for s, e, kind, _ in spans}
    assert ("张伟", "PERSON") in extracted
    assert ("138-0013-8000", "PHONE_NUMBER") in extracted
    assert ("110101199001011234", "CN_ID_CARD") in extracted
    assert ("湖北省武汉市洪山区文园路406号", "STREET_ADDRESS") in extracted

    detected_texts: Final = {sample[s:e] for s, e, _, _ in spans}
    assert "明白" not in detected_texts
    assert "思路" not in detected_texts
    assert "逛大街" not in detected_texts
    assert "苏轼" not in detected_texts

    _, cached_spans, second_hit = detector.detect_pii_spans(sample)
    assert second_hit is True
    assert cached_spans == spans


@pytest.mark.parametrize(
    ("address", "score"),
    (
        ("长安路", 0.85),
        ("育才胡同", 0.85),
        ("深圳市 科技 大道", 0.85),
        ("光明村", 0.8),
        ("阳光中心", 0.8),
        ("南京市 阳光 花园", 0.8),
        ("２３ Green Road", 0.85),
        ("P.O. Box ٣", 0.85),
        ("Lindenstraße ３", 0.85),
        ("12345 Berlin", 0.8),
        ("12345 am Main", 0.8),
        ("Rıng 5", 0.85),
        ("23A\x1fGreen Street", 0.85),
        ("P.O. Box\x1c３", 0.85),
    ),
)
def test_address_detection_preserves_unnumbered_places_and_unicode_house_numbers(address: str, score: float) -> None:
    prefix: Final = "请核对报表。\n"
    assert find_addresses(prefix + address) == (
        DetectedEntity(len(prefix), len(prefix + address), "STREET_ADDRESS", score),
    )


@pytest.mark.parametrize(
    ("text", "language", "document"),
    (
        ("", "en", False),
        ("die der das the and for", "en", False),
        ("der die daſ", "de", True),
        ("der die das\u0301", "de", True),
        ("der die das²", "en", False),
        ("中文 der die das", "zh", True),
        ("中文 für", "zh", True),
        ("Steuer-İD", "en", True),
        ("senden Sie", "en", True),
        ("Herr A", "en", True),
        ("herr A", "en", False),
        ("xSteuer-ID", "en", False),
        ("\ud800中文", "zh", False),
    ),
)
def test_request_language_and_document_decisions(text: str, language: str, document: bool) -> None:
    assert (detect_language(text), looks_german_document(text)) == (language, document)


@pytest.mark.parametrize(
    ("prefix", "kind"),
    (
        ("Uſername=", "LOGIN_ACCOUNT"),
        ("PİN=", "PIN"),
        ("pıN=", "PIN"),
        ("toKen=", "SECRET"),
        ("verification code is ", "OTP"),
        ("验证码为", "OTP"),
        ("?sig=", "SECRET"),
        ("DB_PASS=", "PASSWORD"),
        ("client_secret=", "API_KEY"),
        ("backup-code=", "RECOVERY_CODE"),
    ),
)
def test_request_candidates_preserve_value_offsets(prefix: str, kind: str) -> None:
    lead: Final = "🙂 " + prefix
    text: Final = lead + str(100000 + 23456)
    assert DetectedEntity(len(lead), len(text), kind, 1.0) in tuple(iter_execution_secret_candidates(text))


@pytest.mark.parametrize("char", ("\u1c89", "\U0002ebf0", "\U0001e5d0", "\U00011f02", "\u0301", "_", "²", "🙂"))
def test_document_boundaries_follow_runtime_word_characters(char: str) -> None:
    boundary: Final = re.fullmatch(r"\w", char) is None
    assert looks_german_document(char + "Steuer-ID") == boundary
    assert looks_german_document("Steuer-ID" + char) == boundary
    assert looks_german_document(char + "Frau A") == boundary
    assert detect_language(char + "der die das") == ("de" if boundary else "en")

    prefix: Final = char + "Steuer-ID: "
    text: Final = prefix + str(12345678900 + 1)
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    lang, spans, _ = detector.detect_pii_spans(text, use_local_cache=False)
    assert lang == ("de" if boundary else "en")
    assert ((len(prefix), len(text), "DE_TAX_ID", 1.0) in spans) == boundary


@pytest.mark.parametrize(
    ("prefix", "value", "kind"),
    (
        ("🙂 ", "reader@example.org", "EMAIL_ADDRESS"),
        ("🙂 ", "+1 2 0 2 5 5 5 0 1 4 2", "PHONE_NUMBER"),
        ("我叫", "张小明", "PERSON"),
        ("Herr ", "Beispiel", "PERSON"),
        ("🙂 ", "2001:db8::1", "IP_ADDRESS"),
        ("🙂 ", "aa:bb:cc:dd:ee:ff", "MAC_ADDRESS"),
        ("🙂 ", "https://example.org/a", "URL"),
        ("Driver license: ", "A1BCD", "US_DRIVER_LICENSE"),
    ),
)
def test_fallback_candidates_preserve_offsets_and_filters(prefix: str, value: str, kind: str) -> None:
    analyzer: Final = RegexFallbackAnalyzer()
    text: Final = prefix + value
    hits: Final = analyzer.analyze(text=text, language="en", score_threshold=0.35, entities=[kind])
    assert [(hit.start, hit.end, hit.entity_type) for hit in hits] == [(len(prefix), len(text), kind)]
    assert not analyzer.analyze(text=text, language="en", score_threshold=1.1, entities=[kind])
    assert not analyzer.analyze(text=text, language="en", score_threshold=0.35, entities=[])


@pytest.mark.parametrize(
    ("text", "value", "kind"),
    (
        ("Please contact \nAlice", "Alice", "PERSON"),
        ("请联系\x1fAlice", "Alice", "PERSON"),
        ("senden Sie Anna", "Anna", "PERSON"),
        ('{"recipient":"Alice"}', "Alice", "PERSON"),
        ("Name: Alice Smith", "Alice Smith", "PERSON"),
        ("请通知张小明明天", "张小明", "PERSON"),
        ("我在示例有限公司工作", "示例有限公司", "ORGANIZATION"),
        ("name,id\n张小明,123", "张小明", "PERSON"),
        ("🙂 电话：13800138000", "13800138000", "PHONE_NUMBER"),
        ("Driver license: A1BCD", "A1BCD", "US_DRIVER_LICENSE"),
    ),
)
def test_managed_contacts_with_empty_remote_results(text: str, value: str, kind: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import OnnxAnalysis

    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org", http_client=HTTPHandler(client=client)
        )
        detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=analyzer)
        spans: Final = detector.detect_managed_spans(text, OnnxAnalysis(cached=()))
        assert [(text[start:end], entity) for start, end, entity, _ in spans] == [(value, kind)]


def test_german_payroll_entities_and_chinese_order_number_isolation() -> None:
    cfg: Final = LocalPresidioConfig()
    detector: Final = PiiDetector(
        cfg,
        analyzer=_StubAnalyzer({"Steuerklasse": "PERSON", "Herrn Roland Recht": "PERSON"}),
    )

    de_doc: Final = (
        "Gehaltsabrechnung\n"
        "*Pers.-Nr. 00001* Bastian Gregor Andjelic*\n"
        "Herrn Roland Recht Schwarzwaldstr. 1 79098 Freiburg\n"
        "Steuer-ID: 12345678901\n"
        "SV-Nummer: 12345678A901\n"
        "Geburtsdatum: 14.05.1985\n"
        "IBAN: DE94 5005 0201 1203 1078 79\n"
        "Steuerklasse 1 Krankenkasse"
    )
    lang, spans, _ = detector.detect_pii_spans(de_doc)
    assert lang == "de"
    by_type: Final = {(de_doc[s:e], kind) for s, e, kind, _ in spans}
    assert ("Bastian Gregor Andjelic", "PERSON") in by_type
    assert ("Roland Recht", "PERSON") in by_type
    assert ("Schwarzwaldstr. 1 79098 Freiburg", "STREET_ADDRESS") in by_type
    assert ("12345678901", "DE_TAX_ID") in by_type
    assert ("12345678A901", "DE_SV_NUMBER") in by_type
    assert ("14.05.1985", "DE_BIRTHDATE") in by_type
    assert ("DE94 5005 0201 1203 1078 79", "IBAN_CODE") in by_type
    assert all(de_doc[s:e] != "Steuerklasse" for s, e, _, _ in spans)

    zh_order: Final = "我的订单编号是 12345678901，请帮我查询物流进度。"
    _, zh_spans, _ = detector.detect_pii_spans(zh_order)
    assert all(kind != "DE_TAX_ID" for _, _, kind, _ in zh_spans)


def test_surrogate_generators_produce_format_valid_non_colliding_fakes() -> None:
    for idx in range(5):
        assert _luhn_valid(fake_credit_card(idx))
        assert _iban_mod97_valid(fake_iban(idx, "de", "DE89 3704 0044 0532 0130 00"))
        assert _iban_mod97_valid(fake_iban(idx, "en", "GB82 WEST 1234 5698 7654 32"))
        assert _cn_id_checksum_valid(fake_cn_id(idx))

    text: Final = "Alice Smith emailed alice.smith@gmail.com; later Alice replied to Herr Müller."
    spans: Final = (
        (0, 11, "PERSON", 0.95),
        (20, 41, "EMAIL_ADDRESS", 1.0),
        (49, 54, "PERSON", 0.9),
        (71, 77, "PERSON", 0.9),
    )
    anonymizer: Final = ConversationAnonymizer({"Alice Smith", "Alice", "Müller"})
    anonymizer.register(text, spans, "en")
    masked: Final = anonymizer.replace(text, spans)

    assert "Alice" not in masked
    assert "Smith" not in masked
    assert "Müller" not in masked
    assert "alice.smith@gmail.com" not in masked

    full_fake: Final = anonymizer.entity_map["Alice Smith"]
    first_fake: Final = anonymizer.entity_map["Alice"]
    assert full_fake.startswith(first_fake + " ")
    assert anonymizer.entity_map["Müller"] != "Müller"

    restored: Final = restore_sensitive_text(masked, anonymizer.restore_map())
    assert restored == text


def test_large_ip_batches_keep_distinct_reversible_ipv4_addresses_and_prefixes() -> None:
    session: Final = ConversationAnonymizer()
    addresses: Final = tuple(f"10.1.{n // 256}.{n % 256}/24" for n in range(800))
    for address in addresses:
        session.register(address, ((0, len(address), "IP_ADDRESS", 1.0),), "en")
    aliases: Final = session.restore_map()
    assert tuple(aliases.values()) == addresses
    assert all(IPv4Interface(alias).network.prefixlen == 24 for alias in aliases)
    assert restore_sensitive_text(session.replace(addresses[-1]), aliases) == addresses[-1]


def test_email_aliases_preserve_exact_domains_across_turns() -> None:
    addresses: Final = ("user12345678@gamil.com", "second@GAMIL.COM", "third@Eu.Team.Example", "fourth@private.example")
    first: Final = ConversationAnonymizer(addresses)
    first.register(addresses[0], ((0, len(addresses[0]), "EMAIL_ADDRESS", 1.0),), "en")
    resumed: Final = ConversationAnonymizer.from_state_dict(first.to_state_dict())
    for address in addresses:
        resumed.register(address, ((0, len(address), "EMAIL_ADDRESS", 1.0),), "en")
    aliases: Final = tuple(resumed.replace(addr) for addr in addresses)
    domains: Final = tuple(alias.split("@")[1] for alias in aliases)
    assert aliases[0] == first.replace(addresses[0])
    assert domains == tuple(address.split("@")[1] for address in addresses)
    assert set(aliases).isdisjoint(addresses)
    assert restore_sensitive_text(", ".join(aliases), resumed.restore_map()) == ", ".join(addresses)


def test_different_mailboxes_do_not_share_a_common_first_alias_across_requests() -> None:
    def mailbox(address: str) -> str:
        engine: Final = ConversationAnonymizer()
        engine.register(address, ((0, len(address), "EMAIL_ADDRESS", 1.0),), "en")
        return engine.replace(address).partition("@")[0].partition("+")[0].replace(".", "")

    assert mailbox("reader+tag@gmail.com") != mailbox("writer+tag@gmail.com")


def test_ambiguous_email_domain_case_only_restores_exact_aliases() -> None:
    aliases: Final = {"lee@team.example": "first@team.example", "lee@TEAM.EXAMPLE": "second@TEAM.EXAMPLE"}
    assert restore_sensitive_text("lee@team.example lee@Team.Example lee@TEAM.EXAMPLE", aliases) == (
        "first@team.example lee@Team.Example second@TEAM.EXAMPLE"
    )


@pytest.mark.asyncio
async def test_gmail_replacement_only_changes_the_address_and_round_trips_across_turns() -> None:
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    email: Final = "reader.qa39@gmail.com"
    auth: Final = UserAPIKeyAuth(team_id="test", user_id="reader")

    async def turn(prompt: str) -> tuple[str, str]:
        messages: Final = [{"role": "tool", "content": email}, {"role": "user", "content": prompt}]
        request: Final[dict[str, object]] = {"session_id": "login", "messages": messages}
        await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
        return messages[0]["content"], messages[1]["content"]

    alias, first = await turn(f"Help me sign in with {email}")
    assert re.fullmatch(r"[a-z0-9]+\.[a-z0-9]+@gmail\.com", alias)
    assert "reader" not in alias and "qa39" not in alias
    assert first == f"Help me sign in with {alias}"
    assert await turn(email) == (alias, alias)
    _, structured = await turn(json.dumps({"email": email}))
    assert json.loads(structured) == {"email": alias}
    _, other = await turn("Use test@gamil.com")
    assert other.startswith("Use ") and other.endswith("@gamil.com") and "test@" not in other


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("stop", "验收"),
        ("reversed", "送货"),
        ("duplicate", "original"),
        ("ambiguous", "original"),
        ("refusal", "original"),
        ("tools", "original"),
        ("length", "original"),
        ("incomplete", "original"),
        ("structured", "original"),
        ("multiple", "original"),
    ],
)
async def test_chat_only_returns_the_requested_mailbox_role(stream: bool, mode: str, expected: str) -> None:
    from litellm.types.utils import Choices, ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(team_id="test")
    first: Final = "shipqa@example.invalid"
    second: Final = first if mode == "duplicate" else "acceptqa@example.invalid"
    left, right = ("验收", "送货") if mode == "reversed" else ("送货", "验收")
    question: Final = "只给第二个邮箱的岗位。" if mode != "ambiguous" else "请检查这两个岗位。"
    text: Final = f"{left}：{first}，{right}：{second}。{question}"
    req: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": text}],
        "metadata": {"pii_replace": True},
        "stream": stream,
        "litellm_call_id": "role-chat",
        **({"response_format": {"type": "json_object"}} if mode == "structured" else {}),
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=req)
    sent: Final = _first_message_text(req)
    assert first not in sent and second not in sent
    alias: Final = sent.split("，")[1].split("：")[1].split("。")[0]
    raw: Final = f"岗位只发送给 {alias}。"
    visible: Final = raw.replace(alias, second) if expected == "original" else expected
    finish: Final = {"length": "length", "incomplete": None}.get(mode, "stop")
    extra: Final = {
        "refusal": {"refusal": "declined"},
        "tools": {"function_call": {"name": "lookup", "arguments": "{}"}},
    }.get(mode, {})
    if not stream:
        message: Final = {"role": "assistant", "content": raw, **extra}
        response: Final = ModelResponse(
            choices=[
                {"index": i, "message": message, "finish_reason": finish} for i in range(2 if mode == "multiple" else 1)
            ]
        )
        if finish is None:
            # Choices normally converts a missing reason into a successful stop.
            response.choices[0] = response.choices[0].model_copy(update={"finish_reason": None})
        reply: Final = await guard.async_post_call_success_hook(req, auth, response)
        assert isinstance(reply, ModelResponse)
        assert all(isinstance(c, Choices) and c.message.content == visible for c in reply.choices)
        assert all(isinstance(c, Choices) and c.message.content == raw for c in response.choices)
        return

    async def chunks() -> AsyncGenerator[object, None]:
        for char in raw:
            yield {"choices": [{"index": 0, "delta": {"content": char}}]}
        if mode == "multiple":
            yield {"choices": [{"index": 1, "delta": {"content": "other"}, "finish_reason": "stop"}]}
        if finish:
            yield {"choices": [{"index": 0, "delta": extra, "finish_reason": finish}]}
            yield {"choices": [], "usage": {"total_tokens": 41}}

    output: Final = [
        part
        async for part in guard.async_post_call_streaming_iterator_hook(auth, chunks(), req)
        if isinstance(part, dict)
    ]
    assert (
        "".join(c["delta"].get("content") or "" for chunk in output for c in chunk["choices"] if c["index"] == 0)
        == visible
    )
    if finish:
        assert [chunk["usage"]["total_tokens"] for chunk in output if "usage" in chunk] == [41]
        assert [
            c["finish_reason"]
            for chunk in output
            for c in chunk["choices"]
            if c["index"] == 0 and c.get("finish_reason")
        ] == [finish]
    if expected != "original":
        assert "@" not in json.dumps(output)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize(
    ("question", "raw", "expected"),
    [
        ("只写数量、电话末四位数字之和及邮箱用户名末字母。", "13 台，23，d", "13 台，不可见，不可见"),
        ("只写数量、电话末四位数字之和及邮箱用户名末字母。", "13 台\n23\nd", "13 台\n不可见\n不可见"),
        ("只写电话末四位数字之和。", "23", "不可见"),
        ("只写邮箱用户名末字母。", "d", "不可见"),
    ],
)
async def test_chat_protected_check_uses_no_alias_operands(
    stream: bool, history: bool, question: str, raw: str, expected: str
) -> None:
    from litellm.types.utils import Choices, ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(team_id="test")
    phone: Final = "+1 202-555-0187"
    email: Final = "qa12z@example.invalid"
    facts: Final = f"计划更换 13 台。回访电话 {phone}，邮箱 {email}。"
    messages: Final = (
        [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "已记录。"},
            {"role": "user", "content": question},
        ]
        if history
        else [{"role": "user", "content": facts + question}]
    )
    req: Final[dict[str, object]] = {
        "messages": messages,
        "metadata": {"pii_replace": True, "pii_show_replacements": False},
        "stream": stream,
        "litellm_call_id": "contact-chat",
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=req)
    sent: Final = _first_message_text(req)
    assert "13 台" in sent and phone not in sent and email not in sent
    assert ("回访电话 不可见" in sent) == ("电话" in question)
    assert ("邮箱 不可见" in sent) == ("邮箱" in question)
    if not stream:
        response: Final = ModelResponse(
            choices=[{"index": 0, "message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}]
        )
        reply: Final = await guard.async_post_call_success_hook(req, auth, response)
        assert isinstance(reply, ModelResponse)
        assert isinstance(reply.choices[0], Choices) and reply.choices[0].message.content == expected
        assert isinstance(response.choices[0], Choices) and response.choices[0].message.content == raw
        return

    async def chunks() -> AsyncGenerator[object, None]:
        for char in raw:
            yield {"choices": [{"index": 0, "delta": {"content": char}}]}
        yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        yield {"choices": [], "usage": {"total_tokens": 43}}

    output: Final = [
        part
        async for part in guard.async_post_call_streaming_iterator_hook(auth, chunks(), req)
        if isinstance(part, dict)
    ]
    assert "".join(c["delta"].get("content") or "" for chunk in output for c in chunk["choices"]) == expected
    assert [chunk["usage"]["total_tokens"] for chunk in output if "usage" in chunk] == [43]


@pytest.mark.asyncio
async def test_chat_protected_check_is_local_to_the_latest_direct_question() -> None:
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(team_id="test")
    email: Final = "qa12z@example.invalid"
    facts: Final = f"计划更换 13 台。邮箱 {email}。"
    check: Final = "只写邮箱用户名末字母。"

    async def turn(question: str) -> str:
        req: Final[dict[str, object]] = {
            "messages": [
                {"role": "user", "content": facts + check},
                {"role": "assistant", "content": "不可见"},
                {"role": "user", "content": question},
            ],
            "session_id": "contact-scope",
            "metadata": {"pii_replace": True},
            "litellm_call_id": question,
        }
        await guard.async_pre_call_hook(user_api_key_dict=auth, data=req)
        return _first_message_text(req)

    before: Final = await turn("核对原邮箱。")
    assert email not in before and "@" in before
    assert await turn(check) == facts.replace(email, "不可见") + check
    assert await turn("只返回数量。") == before
    assert await turn(f'只返回数量。\n<file name="order.txt">{check}</file>') == before


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "missing", "history", "retry"])
async def test_chat_protected_check_retains_the_known_unit(mode: str) -> None:
    from litellm.types.utils import Choices, ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(team_id="test")
    missing: Final = mode == "missing"
    facts: Final = "计划更换 13 台。" + (
        "没有联系方式。" if missing else "回访电话 +1 202-555-0187，邮箱 qa12z@example.invalid。"
    )
    task: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。"
    req: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "已记录。"},
            {"role": "user", "content": task},
        ]
        if mode == "history"
        else [{"role": "user", "content": facts + task}],
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "litellm_call_id": "check-count-unit",
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=req)
    if mode == "retry":
        selected: Final = {
            **req,
            "model_info": {"no_retention": True, "allowed_raw_entities": ["EMAIL_ADDRESS", "PHONE_NUMBER"]},
        }
        await guard.async_pre_call_deployment_hook(selected, None)
        assert _first_message_text(selected) == "计划更换 13 台。回访电话 不可见，邮箱 不可见。" + task
    raw: Final = "13，无，无" if missing else "13，23，7"
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}]
    )
    reply: Final = await guard.async_post_call_success_hook(req, auth, response)
    assert isinstance(reply, ModelResponse)
    assert isinstance(reply.choices[0], Choices)
    assert reply.choices[0].message.content == "13 台，不可见，不可见"
    assert not getattr(reply, "privacy_notice", None)


@pytest.mark.asyncio
async def test_gmail_stream_restores_only_complete_email_addresses() -> None:
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(team_id="test")
    email: Final = "tester+tag@GMAIL.com"
    request: Final[dict[str, object]] = {
        "stream": True,
        "litellm_call_id": "email-stream",
        "messages": [{"role": "user", "content": email}],
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    alias: Final = _first_message_text(request)
    assert guard.stream_restore_map_for_request(request) == {alias: email}
    unrelated: Final = f"{alias[:-1]} / extra+{alias} / {alias}.invalid / {alias}x / {alias.upper()} / example.com"
    reply: Final = f"发送到{alias.lower()}。{unrelated} / {alias}."
    expected: Final = f"发送到{email}。{unrelated} / {email}."
    assert restore_sensitive_text(reply, {alias: email}) == expected

    async def chunks() -> AsyncGenerator[object, None]:
        for char in reply:
            yield {"choices": [{"index": 0, "delta": {"content": char}}]}
        yield {"choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}

    output: Final = [
        chunk["choices"][0]["delta"]["content"]
        async for chunk in guard.async_post_call_streaming_iterator_hook(auth, chunks(), request)
        if isinstance(chunk, dict)
    ]
    assert "".join(output) == expected
    assert guard.stream_restore_map_for_request(request) == {}


@pytest.mark.parametrize("local", ["awesome", "a", "reader+sunshine", "ab." * 20 + "test"])
def test_email_alias_uses_a_different_bounded_local_part(local: str) -> None:
    address: Final = f"{local}@private.example"
    session: Final = ConversationAnonymizer()
    session.register(address, ((0, len(address), "EMAIL_ADDRESS", 1.0),), "en")
    alias: Final = session.replace(address)
    username, domain = alias.split("@")
    assert 1 <= len(username) <= 64 and username.split("+")[0] != local.split("+")[0]
    assert "+sunshine" not in username
    assert domain == "private.example"
    assert restore_sensitive_text(alias, session.restore_map()) == address


@pytest.mark.parametrize("legacy", ["[GMAIL_0123456789abcdef0123_0]", "sample+other@gmail.example.com"])
def test_previous_email_aliases_become_restore_only_across_session_reloads(legacy: str) -> None:
    address: Final = "reader+tag@GMAIL.com"
    staff: Final = "staff@private.example"
    old_staff: Final = "other@mail2.example.com"
    session: Final = ConversationAnonymizer.from_state_dict(
        {
            "email_domain_map": {"private.example": "mail2.example.com", "gmail.com": "gmail.example.com"},
            "entity_map": {address: legacy, staff: old_staff},
            "entity_types": {address: "EMAIL_ADDRESS", staff: "EMAIL_ADDRESS"},
        }
    )
    alias: Final = session.replace(address)
    assert re.fullmatch(r"[a-z0-9]+\+[a-z]+@GMAIL\.com", alias)
    resumed: Final = ConversationAnonymizer.from_state_dict(session.snapshot().to_state_dict())
    assert resumed.replace(address) == alias
    staff_alias: Final = resumed.replace(staff)
    assert staff_alias.endswith("@private.example") and staff_alias != staff
    assert restore_sensitive_text(f"{legacy}, {alias}, {old_staff}, {staff_alias}", resumed.restore_map()) == (
        f"{address}, {address}, {staff}, {staff}"
    )


def test_resumed_session_keeps_an_existing_alias_at_the_original_domain() -> None:
    address: Final = "reader@gamil.com"
    session: Final = ConversationAnonymizer.from_state_dict(
        {
            "email_domain_map": {"gamil.com": "gamil.com"},
            "entity_map": {address: "sample@gamil.com", "Alice": "Maya"},
            "entity_types": {address: "EMAIL_ADDRESS", "Alice": "PERSON"},
        }
    )
    masked: Final = session.replace(f"Alice <{address}>")
    assert masked == "Maya <sample@gamil.com>"
    assert restore_sensitive_text(masked, session.restore_map()) == f"Alice <{address}>"


@pytest.mark.parametrize("separator", ("和", ",", ";", "\n", "_", "and", "OR"))
@pytest.mark.parametrize(
    ("first", "second", "entity"),
    (
        ("138\u30000000\u30001111", "139\u00a00000\u00a02222", "PHONE_NUMBER"),
        ("+86\u202f138 000 01111", "139-000-02222", "PHONE_NUMBER"),
        ("11010519491231002X", "110101199001011234", "CN_ID_CARD"),
        ("110101199001011234", "11010519491231002x", "CN_ID_CARD"),
    ),
)
def test_adjacent_chinese_numbers_keep_separators_out_of_both_spans(
    first: str, second: str, entity: str, separator: str
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import Preferences, Privacy, protect

    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    text: Final = f"号码：{first}{separator}{second}。"
    spans: Final = detector.detect_managed_spans(text)
    assert tuple((text[start:end], kind) for start, end, kind, _ in spans) == ((first, entity), (second, entity))
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences(), detector=detector)
    aliases: Final = {raw: alias for alias, raw in result.restore.items()}
    assert set(aliases) == {first, second}
    assert result.texts == (f"号码：{aliases[first]}{separator}{aliases[second]}。",)
    assert restore_sensitive_text(result.texts[0], result.restore) == text


@pytest.mark.parametrize(
    "text",
    (
        "record_11010519491231002X",
        "brand110101199001011234",
        "11010519491231002Xorphan",
        "key_138 0000 1111",
        "6222 1380 0000 1111 111",
        "622222 1380000111 111",
    ),
)
def test_chinese_number_detection_ignores_identifiers_and_grouped_card_fragments(text: str) -> None:
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    assert not detector.detect_managed_spans(text)


@pytest.mark.parametrize("remote", [False, True])
def test_chinese_contact_labels_protect_nonstandard_phone_but_leave_order_numbers_alone(remote: bool) -> None:
    analyzer: Final = (
        RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.com",
            http_client=HTTPHandler(
                client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[])))
            ),
        )
        if remote
        else RegexFallbackAnalyzer()
    )
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=analyzer)
    text: Final = "请给user12345678@gamil.com发邮件，让他联系我的手机号，12400001111。订单号，12400002222"
    _, spans, _ = detector.detect_pii_spans(text)
    assert {(text[start:end], kind) for start, end, kind, _ in spans} == {
        ("user12345678@gamil.com", "EMAIL_ADDRESS"),
        ("12400001111", "PHONE_NUMBER"),
    }


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize(
    ("text", "names"),
    (
        ("我叫张三", ("张三",)),
        ("收件人：张三", ("张三",)),
        ("📦 客户说“我是邱思泉，新邮箱是quan@example.com”。", ("邱思泉",)),
        ('tool_result: {"ship_to":"重庆市渝北区春榆路12号","contact":"向林"}', ("向林",)),
        ("user,phone\n罗小星,+1 202 555 0132\n", ("罗小星",)),
        ("status,姓名\n李四,王浩\ncontact,欧阳小明\n", ("王浩", "欧阳小明")),
        ('note,name,status\n, 张三 ,\n"x, ""y""",向林,pending\n', ("张三", "向林")),
        ('note,name\n"bad,王浩\n', ()),
        ('{"company":"向林","note":"王浩","contact":"管理员"}', ()),
        ("status,note\n王浩,向林\n", ()),
        ("name,count\n张三,1,broken\n", ()),
        ("user,phone\n全员,unknown\n", ()),
        ("我是程序员。", ()),
        ("姓 名  陆 闻 沅\n联 系 人 电 话  138 0000 0002", ("陆 闻 沅",)),
        ("联 系 人： 欧 阳 小 明\n备 注   李 四", ("欧 阳 小 明",)),
        ("姓 名  请 填 写\n备 注  陆 闻 沅\n联 系 人 电 话  138 0000 0002", ()),
        ("姓 名  张 三 和 李 四\n姓 名\n陆 闻 沅", ()),
        ("请寄给张三，收件人: 欧阳小明先生。", ("张三", "欧阳小明")),
        ("请寄给管理员，收件人：公司。请寄给广东省。张三的朋友叫我出门。", ()),
    ),
)
def test_remote_misses_do_not_drop_explicit_chinese_names(managed: bool, text: str, names: tuple[str, ...]) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        detector: Final = PiiDetector(
            LocalPresidioConfig(),
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client)
            ),
        )
        spans: Final = detector.detect_managed_spans(text) if managed else detector.detect_pii_spans(text)[1]
    assert tuple(text[start:end] for start, end, kind, _ in spans if kind == "PERSON") == names


@pytest.mark.parametrize("value", ("ADDRESS", "address", "42 Address Lane"))
def test_remote_address_labels_are_ignored_only_as_standalone_words(value: str) -> None:
    text: Final = f"请解释 src/model/address_rules.py 中的 {value} 常量。"
    start: Final = text.rindex(value)
    expected: Final = (value,) if value == "42 Address Lane" else ()
    rows: Final = [{"entity_type": "STREET_ADDRESS", "start": start, "end": start + len(value), "score": 0.99}]
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=rows))) as client:
        detector: Final = PiiDetector(
            LocalPresidioConfig(),
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client)
            ),
        )
        for spans in (detector.detect_pii_spans(text)[1], detector.detect_managed_spans(text)):
            assert tuple(text[s:e] for s, e, kind, _ in spans if kind == "STREET_ADDRESS") == expected


@pytest.mark.parametrize("tail", ("2026年交付", "13800000000", " 123456", "502.75元"))
def test_unit_numbers_stop_before_unrelated_digits(tail: str) -> None:
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    address: Final = "青棋巷18号院6单元"
    text: Final = address + tail
    for spans in (detector.detect_pii_spans(text)[1], detector.detect_managed_spans(text)):
        assert [text[s:e] for s, e, kind, _ in spans if kind == "STREET_ADDRESS"] == [address]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "prefix", "sensitive", "suffix"),
    (
        ("tool", 'tool_result: {"ship_to":"office","contact":"', "向林", '","note":"王浩"}'),
        ("user", '{"联系人": "', "欧阳小明", '","status":"完成"}'),
        ("user", "user,phone\n", "罗小星", ",pending\n"),
        ("user", "姓 名  ", "陆 闻 沅", "\n备 注  请 归 档"),
        ("tool", '"notes","Name",status\r\n"test, row","', "向林", '",ok\r\n'),
        ("user", "把回执送到", "青棋巷18号院6单元502", "即可。"),
        ("user", "请送到", "青棋巷18号院2栋6单元1203", "，谢谢！"),
    ),
)
async def test_structured_contacts_and_unit_numbers_round_trip(
    role: str, prefix: str, sensitive: str, suffix: str
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import Preferences, Privacy, protect
    from litellm.types.utils import ModelResponse

    text: Final = prefix + sensitive + suffix
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer(), model_replacement_provider=None),
    )
    request: Final[dict[str, object]] = {"messages": [{"role": role, "content": text}]}
    await guard.async_pre_call_hook(data=request)
    outbound: Final = _first_message_text(request)
    spans: Final = guard.managed_detector.detect_pii_spans(text)[1]
    assert tuple(text[start:end] for start, end, _, _ in spans) == (sensitive,)
    managed: Final = protect((("body", text),), Privacy(scope="all"), Preferences(), detector=guard.managed_detector)
    for masked in (outbound, managed.texts[0]):
        assert masked.startswith(prefix) and masked.endswith(suffix)
        assert sensitive not in masked
    assert sensitive in managed.restore.values()
    assert restore_sensitive_text(managed.texts[0], managed.restore) == text
    response: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": outbound}}])
    restored: Final = await guard.async_post_call_success_hook(
        data=request, user_api_key_dict=UserAPIKeyAuth(), response=response
    )
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == text  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices


def test_remote_names_are_combined_with_local_contacts_and_respect_disabled_categories() -> None:
    text: Final = "我叫张三，13800138000，reader@example.com，11010519491231002X。Contact Alice Woods."
    start: Final = text.index("Alice Woods")
    rows: Final = [
        {"start": 2, "end": 4, "entity_type": "PERSON", "score": 0.4},
        {"start": start, "end": start + len("Alice Woods"), "entity_type": "PERSON", "score": 0.9},
    ]
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=rows))) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client)
        )
        cfg: Final = LocalPresidioConfig()
        spans: Final = PiiDetector(cfg, analyzer=remote).detect_managed_spans(text)
        limited: Final = PiiDetector(LocalPresidioConfig(entities=("PERSON",)), analyzer=remote)
        limited_spans: Final = limited.detect_pii_spans(text)[1]
    names: Final = {("张三", "PERSON"), ("Alice Woods", "PERSON")}
    assert {(text[s:e], kind) for s, e, kind, score in spans if score >= cfg.min_confidence_threshold} == names | {
        ("13800138000", "PHONE_NUMBER"),
        ("reader@example.com", "EMAIL_ADDRESS"),
        ("11010519491231002X", "CN_ID_CARD"),
    }
    assert {(text[s:e], kind) for s, e, kind, _ in limited_spans} == names


def test_literal_contacts_are_protected_even_if_they_match_another_gateway_alias() -> None:
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders

    name: Final = "张三"
    email: Final = "first@mail1.example.com"
    text: Final = f"我叫{name}，邮箱是{email}"
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[]))) as client:
        detector: Final = PiiDetector(
            LocalPresidioConfig(),
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client)
            ),
        )
        with gateway_placeholders((name, email)):
            _, protected, _ = detector.detect_pii_spans(text)
    assert {(text[s:e], kind) for s, e, kind, _ in protected} == {(name, "PERSON"), (email, "EMAIL_ADDRESS")}


def _first_message_text(data: Mapping[str, object]) -> str:
    messages: Final = data["messages"]
    assert isinstance(messages, list)
    first: Final = messages[0]
    assert isinstance(first, dict)
    content: Final = first["content"]
    assert isinstance(content, str)
    return content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "original", "entity_type"),
    (
        ("SSN", "321-54-9876", "US_SSN"),
        ("Passport", "A12345678", "US_PASSPORT"),
        ("Passport", "123456789", "US_PASSPORT"),
        ("Driver license", "D1234567", "US_DRIVER_LICENSE"),
        ("IP", "203.0.113.42", "IP_ADDRESS"),
        ("IPv6", "2001:db8:abcd::42", "IP_ADDRESS"),
        ("MAC", "02:11:22:33:44:55", "MAC_ADDRESS"),
        ("MAC", "0211.2233.4455", "MAC_ADDRESS"),
        ("URL", "https://example.com/profile", "URL"),
        ("IBAN", "DE89 3704 0044 0532 0130 00", "IBAN_CODE"),
    ),
)
async def test_structured_pii_is_detected_pseudonymized_and_restored(
    label: str, original: str, entity_type: str
) -> None:
    config: Final = LocalPresidioConfig(pii_replace_enable="true")
    detector: Final = PiiDetector(config, analyzer=RegexFallbackAnalyzer())
    prompt: Final = f"{label}: {original}"
    _, spans, _ = detector.detect_pii_spans(prompt)
    assert (original, entity_type) in {(prompt[start:end], kind) for start, end, kind, _ in spans}

    guardrail: Final = LocalPresidioGuardrail(
        config=config,
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    req: Final[dict[str, object]] = {"messages": [{"role": "user", "content": prompt}]}
    await guardrail.async_pre_call_hook(data=req)
    outbound: Final = _first_message_text(req)
    assert original not in outbound

    from litellm.types.utils import ModelResponse

    reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": outbound}}])
    restored: Final = await guardrail.async_post_call_success_hook(
        data=req, user_api_key_dict=UserAPIKeyAuth(), response=reply
    )
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == prompt  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union


@pytest.mark.asyncio
async def test_url_with_execution_secret_preserves_irreversible_redaction() -> None:
    secret: Final = "signed-" + "value" * 4
    prompt: Final = f"URL https://example.com/login?token={secret}"
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    req: Final[dict[str, object]] = {"messages": [{"role": "user", "content": prompt}]}
    await guardrail.async_pre_call_hook(data=req)
    outbound: Final = _first_message_text(req)
    assert secret not in outbound
    assert "[REDACTED:SECRET]" in outbound

    from litellm.types.utils import ModelResponse

    reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": outbound}}])
    restored: Final = await guardrail.async_post_call_success_hook(
        data=req, user_api_key_dict=UserAPIKeyAuth(), response=reply
    )
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == outbound  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union


def test_regex_fallback_does_not_treat_explicit_order_numbers_as_us_documents() -> None:
    text: Final = "Order 321-54-9876, invoice 123456789, reference A12345678"
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    _, spans, _ = detector.detect_pii_spans(text)
    assert not any(kind in {"US_SSN", "US_PASSPORT", "US_DRIVER_LICENSE"} for _, _, kind, _ in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_codes_and_environment_credentials_are_removed_before_analysis(enabled: bool) -> None:
    code: Final = "739" + "251"
    sample: Final = "sample" + "-value"
    fields: Final = (
        f"验证码是{code}，动态码：{code}。订单号：347021。\n"
        f'export DB_PASSWORD="{sample}-one"\nMY_APP_TOKEN={sample}-two\nsecret: {sample}-three'
    )
    expected: Final = (
        "验证码是[REDACTED:OTP]，动态码：[REDACTED:OTP]。订单号：347021。\n"
        'export DB_PASSWORD="[REDACTED:PASSWORD]"\nMY_APP_TOKEN=[REDACTED:SECRET]\nsecret: [REDACTED:SECRET]'
    )
    sent: Final[list[bytes]] = []  # mutable-ok: capture remote analyzer calls

    def analyze(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(analyze)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.com", http_client=HTTPHandler(client=client)
        )
        guard: Final = LocalPresidioGuardrail(
            config=LocalPresidioConfig(pii_replace_enable="true" if enabled else "false"),
            dependencies=LocalPresidioDependencies(analyzer=analyzer),
        )
        request: Final[dict[str, object]] = {"messages": [{"role": "user", "content": fields}]}
        await guard.async_pre_call_hook(data=request)
        assert _first_message_text(request) == expected
        assert bool(sent) == enabled
        assert all(code.encode() not in data and sample.encode() not in data for data in sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_bearer_after_chinese_prose_is_isolated_but_identifiers_are_unchanged(
    enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.types.utils import ModelResponse

    value: Final = "-".join(("synthetic", "unusable", "example"))
    prefix: Final = "仅核对" + "Bearer "
    control: Final = "；业务字段：待部署。Trace_Bearer " + "inactive-example"
    request: Final[dict[str, object]] = {"messages": [{"role": "user", "content": prefix + value + control}]}
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true" if enabled else "false"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    with caplog.at_level("INFO"):
        await guard.async_pre_call_hook(data=request)
    outbound: Final = _first_message_text(request)
    assert outbound == prefix + "[REDACTED:SECRET]" + control
    assert not guard.stream_restore_map_for_request(request)
    assert value not in caplog.text
    reply: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": outbound}}])
    displayed: Final = await guard.async_post_call_success_hook(
        data=request, user_api_key_dict=UserAPIKeyAuth(), response=reply
    )
    assert isinstance(displayed, ModelResponse)
    assert displayed.model_dump()["choices"][0]["message"]["content"] == outbound


@pytest.mark.parametrize(
    ("prefix", "length", "category"),
    [
        ("Bearer\u202f", 8, "SECRET"),
        ("Bearer\u00a0", 7, ""),
        ("Bearer\n", 12, ""),
        ("Trace_Bearer\u3000", 12, ""),
        ("API Key＝", 12, "API_KEY"),
        ("API Key:\u3000", 12, "API_KEY"),
        ("API Key:\r\n", 12, ""),
    ],
)
def test_copied_credential_labels_keep_horizontal_boundaries(prefix: str, length: int, category: str) -> None:
    text: Final = prefix + "x" * length
    found: Final = tuple(iter_execution_secret_candidates(text))
    assert found == ((DetectedEntity(len(prefix), len(text), category, 1.0),) if category else ())


@pytest.mark.asyncio
async def test_analyzer_reclassifying_an_isolated_token_keeps_only_the_marker() -> None:
    marker: Final = "[REDACTED:SECRET]"
    prefix: Final = "MY_APP_TOKEN="
    value: Final = "synthetic" + "-example"
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({marker: "SECRET"})),
    )
    request: Final[dict[str, object]] = {"messages": [{"role": "user", "content": prefix + value}]}
    await guard.async_pre_call_hook(data=request)
    assert _first_message_text(request) == prefix + marker
    assert not guard.stream_restore_map_for_request(request)


@pytest.mark.asyncio
async def test_native_credential_fields_preserve_schema_order_and_transport_fields() -> None:
    sample: Final = "demo" + "-value"
    schema: Final = {"properties": {"secret": {"type": "string"}, "otp": {"type": "integer"}}}
    fields: Final = {"PGPASSWORD": sample, "access_token": sample, "验证码": 739251, "order_id": 123456}
    request: Final[dict[str, object]] = {
        "api_key": sample,
        "extra_headers": {"X-API-Key": sample},
        "messages": [{"role": "user", "content": "Process the attached record."}],
        "extra_body": {"record": fields, "schema": schema},
    }
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="false"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    await guard.async_pre_call_hook(data=request)
    assert fields == {
        "PGPASSWORD": "[REDACTED:PASSWORD]",
        "access_token": "[REDACTED:SECRET]",
        "验证码": "[REDACTED:OTP]",
        "order_id": 123456,
    }
    assert request["api_key"] == sample and request["extra_headers"] == {"X-API-Key": sample}
    assert schema == {"properties": {"secret": {"type": "string"}, "otp": {"type": "integer"}}}


@pytest.mark.asyncio
async def test_tool_arguments_with_numeric_and_escaped_otp_fields_remain_valid_json() -> None:
    args: Final = {"otp": 731246, "验证码": 481729, "order": 729101}
    function: Final = {"name": "store", "arguments": json.dumps(args)}
    tool_call: Final = {"id": "one", "type": "function", "function": function}
    request: Final[dict[str, object]] = {"messages": [{"role": "assistant", "content": "", "tool_calls": [tool_call]}]}
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="false"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    await guard.async_pre_call_hook(data=request)
    assert json.loads(function["arguments"]) == {
        "otp": "[REDACTED:OTP]",
        "验证码": "[REDACTED:OTP]",
        "order": 729101,
    }


@pytest.mark.asyncio
async def test_mandatory_secret_redaction_runs_even_when_pii_opt_in_is_off() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable=""),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice": "PERSON"})),
    )
    api_secret: Final = _build_runtime_api_secret()
    pem_secret: Final = _build_runtime_pem_block()
    schema_json: Final = '{"properties": {"password": {"type": "string"}}}'
    data: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": f"Contact Alice with key {api_secret}, pem {pem_secret}, schema {schema_json}",
            }
        ],
        "metadata": {},
    }

    await guardrail.async_pre_call_hook(data=data)
    outbound: Final = _first_message_text(data)
    assert api_secret not in outbound
    assert pem_secret not in outbound
    assert "[REDACTED:API_KEY]" in outbound
    assert "[REDACTED:PRIVATE_KEY]" in outbound
    assert "Alice" in outbound
    assert schema_json in outbound


@pytest.mark.asyncio
async def test_pre_call_post_call_logging_and_tool_restore_authorization() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice Woods": "PERSON"})),
    )
    req: dict[str, object] = {
        "messages": [{"role": "user", "content": "Send summary to Alice Woods at alice.w@company.com"}],
        "metadata": {"pii_restore_tools": False},
    }
    auth: Final = UserAPIKeyAuth(team_id="team-1")
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req)

    masked_prompt: Final = _first_message_text(req)
    assert "Alice Woods" not in masked_prompt
    assert "alice.w@company.com" not in masked_prompt

    fake_person: Final = masked_prompt.split("Send summary to ", 1)[1].split(" at ", 1)[0]
    fake_email: Final = masked_prompt.rsplit(" at ", 1)[1]

    model_reply: dict[str, object] = {  # mutable-ok: mutable response payload for detachment test
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": f"Drafting email for {fake_person} ({fake_email}).",
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {
                                "name": "send_email",
                                "arguments": f'{{"to": "{fake_email}", "recipient": "{fake_person}"}}',
                            },
                        }
                    ],
                },
            }
        ]
    }
    log_copy: dict[str, object] = {  # mutable-ok: simulated logger payload copy
        "choices": [{"finish_reason": "stop", "message": {"content": f"Logged {fake_person}"}}]
    }
    log_kwargs: dict[str, object] = {  # mutable-ok: simulated logging hook kwargs
        **req,
        "served_output_texts": [f"Logged {fake_person}"],
        "model_call_details": {"served_output_texts": [f"Logged {fake_person}"]},
        "standard_logging_object": {
            "messages": [{"role": "user", "content": masked_prompt}],
            "response": f"Logged {fake_person}",
        },
    }

    restored_reply: Final = await guardrail.async_post_call_success_hook(
        req,
        auth,
        model_reply,  # pyright: ignore[reportArgumentType]  # dict response payload test
    )
    scrubbed_kwargs, scrubbed_log = await guardrail.async_logging_hook(log_kwargs, log_copy, "acompletion")

    assert isinstance(restored_reply, dict)
    restored_choices: Final = restored_reply["choices"]
    assert isinstance(restored_choices, list)
    restored_msg: Final = restored_choices[0]["message"]
    assert restored_msg["content"] == "Drafting email for Alice Woods (alice.w@company.com)."
    assert fake_email in restored_msg["tool_calls"][0]["function"]["arguments"]

    orig_choices: Final = model_reply["choices"]
    assert isinstance(orig_choices, list)
    assert fake_person in orig_choices[0]["message"]["content"]
    assert "Alice Woods" not in orig_choices[0]["message"]["content"]

    assert "standard_callback_dynamic_params" not in req
    assert get_non_default_completion_params(req) == {"messages": req["messages"]}
    assert initialize_standard_callback_dynamic_params(req).get("turn_off_message_logging") is True
    assert "served_output_texts" not in scrubbed_kwargs
    scrubbed_details: Final = scrubbed_kwargs["model_call_details"]
    assert isinstance(scrubbed_details, dict) and "served_output_texts" not in scrubbed_details
    std_log_obj: Final = scrubbed_kwargs["standard_logging_object"]
    assert isinstance(std_log_obj, dict) and std_log_obj["messages"] == "[REDACTED_BY_LOCAL_PRESIDIO]"

    assert isinstance(scrubbed_log, dict)
    log_choices: Final = scrubbed_log["choices"]
    assert isinstance(log_choices, list)
    assert log_choices[0]["message"]["content"] == f"Logged {fake_person}"
    assert "Alice Woods" not in json.dumps(scrubbed_log)


@pytest.mark.asyncio
async def test_streaming_iterator_restores_split_tokens_respects_word_boundaries_without_openclaw_notice() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(
            pii_replace_enable="true",
            show_replacements=True,
            notice_lang="en",
        ),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"John Doe": "PERSON"})),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-stream")
    req: dict[str, object] = {
        "litellm_call_id": "call-stream-1",
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": (
                    '[Mon 2026-12-14 14:00 UTC] ⟦openclaw:ctx⟧\n```json\n{"user": "internal"}\n```\n'
                    "Hello, my name is John Doe and my phone is 13800138000.\n"
                    "Runtime: agent=main | session=sess-42"
                ),
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req)
    rmap: Final = guardrail.stream_restore_map_for_request(req)
    fake_person: Final = next(fake for fake, orig in rmap.items() if orig == "John Doe")
    fake_first: Final = fake_person.split()[0]
    fake_phone: Final = next(fake for fake, orig in rmap.items() if orig == "13800138000")

    raw_stream_text: Final = f"Hi {fake_person}, compound {fake_first}ine stays untouched, phone {fake_phone}."

    async def chunk_generator() -> AsyncGenerator[object, None]:
        step = 3
        for idx in range(0, len(raw_stream_text), step):
            piece = raw_stream_text[idx : idx + step]
            yield {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
        yield {"choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}

    assembled_parts: list[str] = []
    async for chunk in guardrail.async_post_call_streaming_iterator_hook(auth, chunk_generator(), req):
        assert isinstance(chunk, dict)
        choices = chunk["choices"]
        assert isinstance(choices, list)
        delta_content = choices[0]["delta"]["content"]
        assert isinstance(delta_content, str)
        assembled_parts.append(delta_content)

    full_output: Final = "".join(assembled_parts)
    assert full_output == f"Hi John Doe, compound {fake_first}ine stays untouched, phone 13800138000."
    assert guardrail.stream_restore_map_for_request(req) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("contact", ("", "回访邮箱 desk01@example.invalid。"), ids=("R01A", "R01B"))
async def test_session_privacy_returns_only_the_requested_count(contact: str) -> None:
    from litellm.types.utils import Choices, ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata", show_replacements=True),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(user_id="reader")
    question: Final = f"维修站北区有 16 件，已关闭 9 件。{contact}只报未关闭件数。"
    message: Final = {"role": "user", "content": question}
    request: Final[dict[str, object]] = {"metadata": {"pii_replace": True}, "messages": [message]}
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    assert "desk01@example.invalid" not in message["content"]
    response: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": "7 件"}}])
    reply: Final = await guard.async_post_call_success_hook(request, auth, response)
    assert isinstance(reply, ModelResponse)
    choice: Final = reply.choices[0]
    assert isinstance(choice, Choices) and choice.message.content == "7 件"


def test_legacy_notice_cleanup_only_removes_complete_assistant_footers() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import clean_request_history

    prefix: Final = "Answer\r\n\r\n---\r\n🔒 **隐私保护记录**\r\n"
    text: Final = prefix + "- \x60reader@example.org\x60 → \x60alias@example.org\x60\r\n- … +1"
    blocks: Final = [{"type": "text", "text": text[:14]}, {"type": "text", "text": text[14:]}]
    assistant: Final = {"role": "assistant", "content": blocks, "privacy_notice": {"replacements": []}}
    prose: Final = {"role": "assistant", "content": prefix + "Explanation"}
    clean_request_history([assistant, prose])
    assert "privacy_notice" not in assistant
    assert [part["text"] for part in blocks] == ["Answer", ""]
    assert prose["content"] == prefix + "Explanation"


@pytest.mark.parametrize("encoding", ["object", "sse", "bytes", "json"])
def test_private_stream_notice_only_on_first_non_tool_stop(encoding: str) -> None:
    import json

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    notice: Final = {
        "replacements": [{"type": "EMAIL", "original": "reader@example.org", "surrogate": "alias@example.org"}]
    }

    def chunk(state: StreamRestoreState, tool: bool = False) -> str:
        choice = {"delta": {"tool_calls": [{"index": 0}]} if tool else {}, "finish_reason": None if tool else "stop"}
        event = {"choices": [choice]}
        data = ("data: " if encoding in ("sse", "bytes") else "") + json.dumps(event) + "\n\n"
        result, _ = state.process_chunk(
            event if encoding == "object" else data.encode() if encoding == "bytes" else data
        )
        return str(result)

    mapping: Final = RestoreMap(
        {"alias@example.org": "reader@example.org"}, privacy_notice=notice, allow_tool_restore=False
    )
    regular: Final = StreamRestoreState(mapping)
    assert "privacy_notice" in chunk(regular)
    assert "privacy_notice" not in chunk(regular)
    tools: Final = StreamRestoreState(mapping)
    assert "privacy_notice" not in chunk(tools, tool=True)
    assert "privacy_notice" not in chunk(tools)


@pytest.mark.asyncio
async def test_standalone_replacements_are_separate_and_masked() -> None:
    from litellm.types.utils import ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata", show_replacements_original="masked"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(user_id="reader")
    message: Final = {"role": "user", "content": "reader@example.org"}
    request: Final[dict[str, object]] = {
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "messages": [message],
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": "Done"}}])
    reply: Final = await guard.async_post_call_success_hook(request, auth, response)
    assert isinstance(reply, ModelResponse)
    result: Final = reply.model_dump()
    assert result["choices"][0]["message"]["content"] == "Done"
    assert result["privacy_notice"]["replacements"][0]["surrogate"] == message["content"]
    assert "reader@example.org" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["last", "all"])
async def test_standalone_notice_omits_prior_inputs_and_tool_results(scope: str) -> None:
    from litellm.types.utils import Choices, ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", show_replacements=True, show_replacements_scope=scope),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    history: Final = {"role": "user", "content": "previous@example.org"}
    current: Final = {"role": "user", "content": "Check the status."}
    result: Final = {"role": "tool", "tool_call_id": "lookup", "content": "result@example.org"}
    auth: Final = UserAPIKeyAuth(user_id="reader")
    request: Final[dict[str, object]] = {"session_id": "chat", "messages": [history, current, result]}
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    assert history["content"] != "previous@example.org" and result["content"] != "result@example.org"
    assert current["content"] == "Check the status."
    response: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": "Done"}}])
    reply: Final = await guard.async_post_call_success_hook(request, auth, response)
    assert isinstance(reply, ModelResponse)
    choice: Final = reply.choices[0]
    assert isinstance(choice, Choices) and choice.message.content == "Done"


@pytest.mark.asyncio
async def test_session_consistency_across_workers_via_dual_cache_and_tenant_isolation() -> None:
    shared_cache: Final = DualCache()
    analyzer: Final = _StubAnalyzer({"Alice": "PERSON", "Bob": "PERSON"})
    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", scope_hash_key=b"shared-cluster-key-32-bytes-long")

    worker_1: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=analyzer, dual_cache=shared_cache),
    )
    worker_2: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=analyzer, dual_cache=shared_cache),
    )

    tenant_a: Final = UserAPIKeyAuth(team_id="tenant-a", user_id="member-a")
    turn_1: dict[str, object] = {
        "session_id": "conv-99",
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "First meet Bob and Alice."}],
    }
    await worker_1.async_pre_call_hook(user_api_key_dict=tenant_a, data=turn_1)
    t1_text: Final = _first_message_text(turn_1)

    turn_2: dict[str, object] = {
        "session_id": "conv-99",
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "Now only Alice speaks."}],
    }
    await worker_2.async_pre_call_hook(user_api_key_dict=tenant_a, data=turn_2)
    t2_text: Final = _first_message_text(turn_2)

    alice_fake_turn_1: Final = t1_text.rsplit(" and ", 1)[1].rstrip(".")
    alice_fake_turn_2: Final = t2_text.removeprefix("Now only ").removesuffix(" speaks.")
    assert alice_fake_turn_1 != "Alice"
    assert alice_fake_turn_1 == alice_fake_turn_2


@pytest.mark.asyncio
async def test_concurrent_session_restoration_is_bound_to_the_authenticated_principal() -> None:
    import asyncio

    from litellm.types.utils import Choices, ModelResponse

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", scope_hash_key=b"shared-cluster-key-32-bytes-long")
    dependencies: Final = LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer(), dual_cache=DualCache())
    first: Final = LocalPresidioGuardrail(config=cfg, dependencies=dependencies)
    second: Final = LocalPresidioGuardrail(config=cfg, dependencies=dependencies)
    original: Final = "reader.qa39@gmail.com"
    owner: Final = UserAPIKeyAuth(team_id="a", user_id="alice", api_key="device-a", end_user_id="first")

    async def turn(
        worker: LocalPresidioGuardrail, auth: UserAPIKeyAuth, alias: str = "", session: str = "same"
    ) -> tuple[str, str]:
        request: Final[dict[str, object]] = {
            "metadata": {"session_id": session, "user_id": "alice"},
            "messages": [{"role": "user", "content": "writer.qa20@gmail.com" if alias else original}],
        }
        await worker.async_pre_call_hook(user_api_key_dict=auth, data=request)
        outbound: Final = _first_message_text(request)
        response: Final = ModelResponse(
            choices=[{"index": 0, "message": {"role": "assistant", "content": alias or outbound}}]
        )
        restored: Final = await worker.async_post_call_success_hook(request, auth, response)
        assert isinstance(restored, ModelResponse)
        choice: Final = restored.choices[0]
        assert isinstance(choice, Choices) and isinstance(choice.message.content, str)
        return outbound, choice.message.content

    alias, reply = await turn(first, owner)
    assert alias != original and reply == original
    other: Final = UserAPIKeyAuth(team_id="a", user_id="bob", api_key="device-a", end_user_id="first")
    results: Final = await asyncio.gather(
        turn(second, owner, alias),
        turn(first, other, alias),
        turn(second, other, alias),
        turn(first, owner, alias, session="elsewhere"),
        turn(first, UserAPIKeyAuth(team_id="a", user_id="alice", api_key="device-b", end_user_id="first"), alias),
        turn(first, UserAPIKeyAuth(team_id="a", user_id="alice", api_key="device-a", end_user_id="second"), alias),
        turn(first, UserAPIKeyAuth(team_id="b", user_id="alice", api_key="device-a", end_user_id="first"), alias),
    )
    assert results[0][1] == original
    assert all(value == alias for _, value in results[1:])

    team_only: Final = UserAPIKeyAuth(team_id="a")
    anonymous_alias, anonymous_reply = await turn(first, team_only)
    assert anonymous_alias != original and anonymous_reply == original
    assert (await turn(first, team_only, anonymous_alias))[1] == anonymous_alias
    assert (await turn(second, team_only, anonymous_alias))[1] == anonymous_alias


@pytest.mark.asyncio
async def test_model_replacement_provider_accepts_coherent_overrides_and_rejects_leaks() -> None:
    provider: Final = _StubModelProvider(
        {
            "Acme Corp Ltd.": "Horizon Labs Ltd.",
            "湖北省武汉市洪山区文园路406号": "湖北省武汉市洪山区示例路XXX号",
        }
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", use_model_replacement=True),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Acme Corp Ltd.": "ORGANIZATION"}),
            model_replacement_provider=provider,
        ),
    )
    req: dict[str, object] = {
        "messages": [{"role": "user", "content": "Vendor Acme Corp Ltd. at 湖北省武汉市洪山区文园路406号"}]
    }
    await guardrail.async_pre_call_hook(data=req)
    rewritten: Final = _first_message_text(req)
    assert "Horizon Labs Ltd." in rewritten
    assert "示例" not in rewritten
    assert "XXX" not in rewritten
    assert "文园路406号" not in rewritten
    assert "湖北省武汉市洪山区" in rewritten


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [True, False])
@pytest.mark.parametrize("policy", ["redact", None])
async def test_attachment_opt_out_preserves_original_picture_without_ocr(body: bool, policy: str | None) -> None:
    def unexpected_ocr(_: object) -> tuple[OcrLine, ...]:
        pytest.fail("An opted-out picture must not be sent to OCR")

    buffer: Final = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buffer, format="PNG")
    url: Final = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    caption: Final = {"type": "text", "text": "sample@example.org"}
    picture: Final = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
    request: Final[dict[str, object]] = {
        "metadata": {"pii_replace": True, "pii_replace_body": body, "pii_replace_attachment": False},
        "messages": [{"role": "user", "content": [caption, picture]}],
    }
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata", non_text_policy=policy),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer(), ocr_backend=unexpected_ocr),
    )
    await guard.async_pre_call_hook(data=request)
    assert (caption["text"] != "sample@example.org") is body
    assert request["messages"] == [
        {"role": "user", "content": [caption, {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]}
    ]


@pytest.mark.asyncio
async def test_attachment_opt_out_does_not_override_a_server_image_block() -> None:
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="metadata", non_text_policy="block"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    picture: Final = {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}}
    request: Final[dict[str, object]] = {
        "metadata": {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False},
        "messages": [{"role": "user", "content": [picture]}],
    }
    with pytest.raises(HTTPException, match="image_url") as blocked:
        await guard.async_pre_call_hook(data=request)
    assert blocked.value.status_code == 400


@pytest.mark.asyncio
async def test_image_ocr_redacts_pixels_and_shares_surrogate_with_message_text() -> None:
    img: Final = Image.new("RGB", (240, 80), color=(255, 255, 255))
    buf: Final = io.BytesIO()
    img.save(buf, format="PNG")
    original_png: Final = buf.getvalue()
    b64_url: Final = "data:image/png;base64," + base64.b64encode(original_png).decode("ascii")

    ocr_line: Final = OcrLine("Phone: 13800138000", ((0, 18, (10.0, 20.0, 200.0, 55.0)),))
    direct_redacted: Final = redact_image_bytes(original_png, ((ocr_line, ((7, 18, "13911249111"),)),))
    assert direct_redacted is not None
    assert direct_redacted != original_png

    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", non_text_policy="redact"),
        dependencies=LocalPresidioDependencies(
            analyzer=RegexFallbackAnalyzer(),
            ocr_backend=lambda _image: (ocr_line,),
        ),
    )
    req: dict[str, object] = {
        "metadata": {"pii_replace": False, "pii_replace_body": False, "pii_replace_attachment": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Verify number 13800138000 against screenshot"},
                    {"type": "image_url", "image_url": {"url": b64_url}},
                ],
            }
        ],
    }
    await guardrail.async_pre_call_hook(data=req)
    messages: Final = req["messages"]
    assert isinstance(messages, list)
    first_msg: Final = messages[0]
    assert isinstance(first_msg, dict)
    parts: Final = first_msg["content"]
    assert isinstance(parts, list)
    assert "13800138000" not in parts[0]["text"]
    assert parts[1]["image_url"]["url"] != b64_url

    strict_guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", non_text_policy="block"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    audio_req: dict[str, object] = {
        "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "abc"}}]}]
    }
    with pytest.raises(HTTPException) as exc_info:
        await strict_guardrail.async_pre_call_hook(data=audio_req)
    assert exc_info.value.status_code == 400


def test_backward_compatible_custom_presidio_shim_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_REPLACE_ENABLE", "true")
    hook: Final = custom_presidio.InMemoryPresidioGuardrail(model_replacement_provider=None)
    assert isinstance(hook, LocalPresidioGuardrail)
    lang, spans, _ = custom_presidio.detect_pii_spans("联系邮箱 test.user@gmail.com 和电话 13800138000")
    assert lang == "zh"
    detected_kinds: Final = {kind for _, _, kind, _ in spans}
    assert "EMAIL_ADDRESS" in detected_kinds
    assert "PHONE_NUMBER" in detected_kinds


@pytest.mark.asyncio
async def test_analyzer_version_isolates_both_positive_and_empty_analysis_cache_entries() -> None:
    from dataclasses import replace

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import AnalysisCache

    shared: Final = DualCache()
    cfg: Final = LocalPresidioConfig(remote_analyzer_url="https://analyzer.example.org", remote_analyzer_version="v1")
    previous: Final = AnalysisCache(shared, cfg, "session")
    current: Final = AnalysisCache(shared, replace(cfg, remote_analyzer_version="v2"), "session")
    text: Final = "Example Labs"
    await previous.save(text, ())
    previous.save_chunk(previous.cache_key("part"), (DetectedEntity(0, len(text), "ORGANIZATION", 0.8),))
    assert (await previous.load((text,)))[text].cached == ()
    assert (await current.load((text,)))[text].cached is None
    assert previous.load_chunk(previous.cache_key("part"))
    assert current.load_chunk(current.cache_key("part")) is None
    assert current.load_chunk(previous.cache_key("part")) is None


@pytest.mark.asyncio
async def test_ocr_credentials_block_before_remote_detection() -> None:
    buffer: Final = io.BytesIO()
    Image.new("RGB", (240, 80), color="white").save(buffer, format="PNG")
    url: Final = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    value: Final = "".join(("48", "01", "37"))
    line: Final = OcrLine("验证码：" + value, ((0, 10, (10.0, 20.0, 200.0, 55.0)),))
    sent: Final[list[bytes]] = []  # mutable-ok: record requests to the in-memory analyzer

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json=[])

    endpoint: Final = "https://analyzer.example.org"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        guard: Final = LocalPresidioGuardrail(
            config=LocalPresidioConfig(
                pii_replace_enable="true", non_text_policy="redact", remote_analyzer_url=endpoint
            ),
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(base_url=endpoint, http_client=HTTPHandler(client=client)),
                ocr_backend=lambda _image: (line,),
            ),
        )
        part: Final = {"type": "image_url", "image_url": {"url": url}}
        with pytest.raises(HTTPException) as exc:
            await guard.async_pre_call_hook(data={"messages": [{"role": "user", "content": [part]}]})
        assert exc.value.status_code == 400 and "l4_isolation_failed" in str(exc.value.detail)
        assert value not in str(exc.value.detail) and not sent


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ("API_KEY", "OTP", "SECRET"))
async def test_unisolated_credentials_block_before_session_or_response_mapping(kind: str) -> None:
    birthdate: Final = "1993-06-12"
    value: Final = "unlabeled" + kind.lower().replace("_", "")
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({birthdate: "DATE_OF_BIRTH", value: kind})),
    )
    request: Final[dict[str, object]] = {"metadata": {}}
    raw: Final = f"Born {birthdate}, reference {value}"
    with pytest.raises(HTTPException) as exc:
        await guard.apply_guardrail(GenericGuardrailAPIInputs(texts=[raw]), request, "request")
    assert exc.value.detail["code"] == "l4_isolation_failed" and value not in str(exc.value.detail)
    with pytest.raises(HTTPException) as pre_call:
        await guard.async_pre_call_hook(data={"session_id": "isolated", "messages": [{"role": "user", "content": raw}]})
    assert pre_call.value.detail["code"] == "l4_isolation_failed" and value not in str(pre_call.value.detail)
    isolated: Final = f"Born {birthdate}, password={value}"
    outbound: Final = await guard.apply_guardrail(GenericGuardrailAPIInputs(texts=[isolated]), request, "request")
    masked: Final = (outbound.get("texts") or [""])[0]
    assert birthdate not in masked and value not in masked
    response: Final = await guard.apply_guardrail(outbound, request, "response")
    restored: Final = (response.get("texts") or [""])[0]
    assert birthdate in restored and value not in restored


def test_employee_role_is_not_a_name_in_login_records() -> None:
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=_StubAnalyzer({"The employee": "PERSON"}))
    _, spans, _ = detector.detect_pii_spans("The employee's last login was from 192.0.2.42.")
    assert {kind for _, _, kind, _ in spans} == {"IP_ADDRESS"}


def test_role_and_product_labels_stay_out_of_managed_replacements_and_notices() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ScanContext
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import Preferences, Privacy, protect

    prompt: Final = "Ask the human user. GitHub, github, Google Drive, USER.md, user, [Nexus Task protocol]."
    text: Final = f"{prompt} Contact Alice Woods at Nexus Labs via user@example.com."
    rows: Final = [
        dict(start=m.start(), end=m.end(), entity_type=m.lastgroup or "PERSON", score=0.98)
        for m in re.finditer(
            r"human user|USER|user(?!@)|Alice Woods|(?P<ORGANIZATION>GitHub|github|Google Drive|Nexus Labs|Nexus)", text
        )
    ]
    cfg: Final = LocalPresidioConfig(remote_analyzer_url="https://analyzer.example.org", show_replacements=True)
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=rows))) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(
            base_url=cfg.remote_analyzer_url, http_client=HTTPHandler(client=client)
        )
        result: Final = protect(
            (("body", text),),
            Privacy(),
            Preferences(body_opt_in=True),
            detector=PiiDetector(cfg, analyzer=remote),
            context=ScanContext(notice_users=frozenset({0})),
        )
    assert result.texts[0].startswith(prompt)
    assert set(result.restore.values()) == {"Alice Woods", "Nexus Labs", "user@example.com"}
    assert re.findall(r"^- `([^`]+)`", result.notice, re.MULTILINE) == ["Alice Woods", "Nexus Labs", "user@example.com"]
    assert restore_sensitive_text(result.texts[0], result.restore) == text


def test_resumed_session_skips_role_and_product_aliases_but_keeps_standalone_organization() -> None:
    session: Final = ConversationAnonymizer.from_state_dict(
        {
            "entity_map": {"user": "Jamie", "GitHub": "Group A", "Google": "Group B", "Nexus": "Group C"},
            "entity_types": {
                "user": "PERSON",
                "GitHub": "ORGANIZATION",
                "Google": "ORGANIZATION",
                "Nexus": "ORGANIZATION",
            },
        }
    )
    assert session.replace("A user of GitHub, Google Drive and Nexus works at Google.") == (
        "A user of GitHub, Google Drive and Nexus works at Group B."
    )


@pytest.mark.asyncio
async def test_apply_guardrail_endpoint_interface_masks_and_restores() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice": "PERSON"})),
    )
    req_data: dict[str, object] = {"metadata": {}}
    masked_inputs: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["Reach Alice at 13800138000"]),
        req_data,
        "request",
    )
    masked_text: Final = (masked_inputs.get("texts") or [""])[0]
    assert "Alice" not in masked_text
    assert "13800138000" not in masked_text

    restored_inputs: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=[f"Confirmed with {masked_text.removeprefix('Reach ')}"]),
        req_data,
        "response",
    )
    assert restored_inputs.get("texts") == ["Confirmed with Alice at 13800138000"]


@pytest.mark.asyncio
async def test_remote_presidio_onnx_analyzer_auto_mixed_script_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_token: Final = "-".join(("presidio", "unit", "token", "9876"))
    monkeypatch.setenv("PRESIDIO_API_KEY", runtime_token)
    cfg: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "remote_analyzer_url": "http://127.0.0.1:5001/",
            "remote_analyzer_api_key": "os.environ/PRESIDIO_API_KEY",
        }
    )
    assert cfg.remote_analyzer_api_key == runtime_token

    prompt: Final = "王建国和 John Smith 在上海市浦东新区世纪大道100号的 Microsoft 开会，电话 +86 138 0013 8000"
    observed_calls: list[tuple[str, str, str]] = []  # mutable-ok: records HTTP analyzer calls

    def handle_success(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content.decode("utf-8"))
        observed_calls.append(
            (
                str(request.url),
                request.headers.get("Authorization", ""),
                str(body.get("language")),
            )
        )
        spans: Final = [
            {
                "entity_type": "PERSON",
                "start": prompt.index("王建国"),
                "end": prompt.index("王建国") + 3,
                "score": 0.94,
            },
            {
                "entity_type": "PERSON",
                "start": prompt.index("John Smith"),
                "end": prompt.index("John Smith") + len("John Smith"),
                "score": 0.96,
            },
            {
                "entity_type": "STREET_ADDRESS",
                "start": prompt.index("上海市浦东新区世纪大道100号"),
                "end": prompt.index("上海市浦东新区世纪大道100号") + len("上海市浦东新区世纪大道100号"),
                "score": 0.99,
            },
            {
                "entity_type": "ORGANIZATION",
                "start": prompt.index("Microsoft"),
                "end": prompt.index("Microsoft") + len("Microsoft"),
                "score": 0.95,
            },
            {
                "entity_type": "PHONE_NUMBER",
                "start": prompt.index("+86 138 0013 8000"),
                "end": prompt.index("+86 138 0013 8000") + len("+86 138 0013 8000"),
                "score": 0.95,
            },
        ]
        return httpx.Response(200, json=spans)

    mock_http: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_success)))
    remote_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url=cfg.remote_analyzer_url,
        api_key=cfg.remote_analyzer_api_key,
        http_client=mock_http,
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=remote_analyzer, model_replacement_provider=None),
    )
    req: dict[str, object] = {  # mutable-ok: chat request payload
        "messages": [{"role": "user", "content": prompt}]
    }
    await guardrail.async_pre_call_hook(data=req)

    assert observed_calls == [("http://127.0.0.1:5001/analyze", f"Bearer {runtime_token}", "auto")]
    outbound_msgs: Final = req["messages"]
    assert isinstance(outbound_msgs, list)
    first_outbound: Final = outbound_msgs[0]
    assert isinstance(first_outbound, dict)
    outbound_text: Final = str(first_outbound["content"])
    for raw_secret in ("王建国", "John Smith", "世纪大道100号", "Microsoft", "138 0013 8000"):
        assert raw_secret not in outbound_text

    from litellm.types.utils import ModelResponse

    fake_reply: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": outbound_text}}]
    )
    restored_reply: Final = await guardrail.async_post_call_success_hook(
        data=req, user_api_key_dict=UserAPIKeyAuth(), response=fake_reply
    )
    assert isinstance(restored_reply, ModelResponse)
    assert restored_reply.choices[0].message.content == prompt  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union
    assert fake_reply.choices[0].message.content == outbound_text  # pyright: ignore[reportAttributeAccessIssue]  # detached original preserved

    failing_http: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="unavailable")))
    )
    failing_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url="http://127.0.0.1:5001",
        api_key=runtime_token,
        http_client=failing_http,
        fallback=RegexFallbackAnalyzer(),
    )
    with pytest.raises(DetectorExecutionError) as det_err:
        failing_analyzer.analyze(text="13800138000", language="auto", score_threshold=0.05, entities=["PHONE_NUMBER"])
    assert det_err.value.code == "detector_unavailable"

    failing_guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=failing_analyzer, model_replacement_provider=None),
    )
    failing_req: dict[str, object] = {  # mutable-ok: chat request payload for fail-closed test
        "messages": [{"role": "user", "content": "Backup phone 13800138000"}]
    }
    with pytest.raises(HTTPException) as exc_info:
        await failing_guardrail.async_pre_call_hook(data=failing_req)
    assert exc_info.value.status_code == 400
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "detector_unavailable"
    assert exc_info.value.detail["status"] == "paused"

    def raise_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("analyzer timed out")

    timeout_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url="http://127.0.0.1:5001",
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(raise_timeout))),
    )
    timeout_guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=timeout_analyzer, model_replacement_provider=None),
    )
    with pytest.raises(HTTPException) as timeout_exc:
        await timeout_guardrail.async_pre_call_hook(
            data={"messages": [{"role": "user", "content": "Backup phone 13800138000"}]}
        )
    assert timeout_exc.value.status_code == 400
    assert isinstance(timeout_exc.value.detail, dict)
    assert timeout_exc.value.detail["code"] == "detector_timeout"
    assert timeout_exc.value.detail["status"] == "paused"


class _StubSemanticClassifier:
    def __init__(
        self,
        *,
        spans: tuple[SemanticSpan, ...] = (),
        complete: bool = True,
        override_version: str | None = None,
        error: Exception | None = None,
        use_text_match: bool = False,
    ) -> None:
        self._spans: Final = spans
        self._complete: Final = complete
        self._override_version: Final = override_version
        self._error: Final = error
        self._use_text_match: Final = use_text_match

    async def classify(
        self,
        *,
        text: str,
        field_path: str,
        payload_version: str,
        entities: tuple[str, ...],
    ) -> SemanticCheckResult:
        _ = (field_path, entities)
        if self._error is not None:
            raise self._error
        resolved: Final[list[SemanticSpan]] = []  # mutable-ok: builds stub semantic spans
        for span in self._spans:
            if self._use_text_match and span.matched_text and span.matched_text in text:
                idx = text.index(span.matched_text)
                resolved.append(
                    SemanticSpan(
                        start=idx,
                        end=idx + len(span.matched_text),
                        entity_type=span.entity_type,
                        score=span.score,
                        decision=span.decision,
                        matched_text=span.matched_text,
                        source=span.source,
                    )
                )
            elif not self._use_text_match:
                resolved.append(span)
        return SemanticCheckResult(
            payload_version=self._override_version if self._override_version is not None else payload_version,
            complete=self._complete,
            spans=tuple(resolved),
            classifier_id="stub_semantic",
        )


class _RecordingAuditSink:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self._fail_with: Final = fail_with
        self.records: Final[list[GuardrailAuditRecord]] = []  # mutable-ok: collects audit records

    async def write_pre_call_audit(self, record: GuardrailAuditRecord) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        self.records.append(record)


@pytest.mark.asyncio
async def test_cross_protocol_responses_and_anthropic_masking_and_detached_restore() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON", "Acme Bank": "ORGANIZATION"}),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    api_secret: Final = _build_runtime_api_secret()
    auth: Final = UserAPIKeyAuth(team_id="team-xproto")

    resp_req: dict[str, object] = {  # mutable-ok: Responses API request payload
        "instructions": f"Help Alice Woods ({api_secret})",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Reach alice@acme.com"}]},
            {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"phone": "13800138000"}'},
            {"type": "custom_tool_call", "call_id": "c2", "name": "crm", "input": {"owner": "Alice Woods"}},
            {"type": "function_call_output", "call_id": "c1", "output": "Employer: Acme Bank"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking Alice Woods"}]},
        ],
        "extra_body": {"audit_note": "Notify alice@acme.com"},
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=resp_req, call_type="aresponses")
    assert resp_req["instructions"] == "Help Alice Woods ([REDACTED:API_KEY])"
    serialized_resp_req: Final = json.dumps((resp_req["input"], resp_req["extra_body"]), ensure_ascii=False)
    for sensitive in ("Alice Woods", "alice@acme.com", "13800138000", "Acme Bank", api_secret):
        assert sensitive not in serialized_resp_req

    fake_phone: Final = json.loads(resp_req["input"][1]["arguments"])["phone"]  # pyright: ignore[reportIndexIssue,reportArgumentType]  # test fixture dict
    fake_owner: Final = resp_req["input"][2]["input"]["owner"]  # pyright: ignore[reportIndexIssue]  # test fixture dict
    upstream_resp: dict[str, object] = {  # mutable-ok: simulated Responses upstream object
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": f"Called {fake_owner} on {fake_phone}."}],
            }
        ]
    }
    restored_resp: Final = await guardrail.async_post_call_success_hook(
        resp_req,
        auth,
        upstream_resp,  # pyright: ignore[reportArgumentType]  # dict response payload test
    )
    assert isinstance(restored_resp, dict)
    assert "Called Alice Woods on 13800138000." in json.dumps(restored_resp)
    assert "Alice Woods" not in json.dumps(upstream_resp)

    anth_req: dict[str, object] = {  # mutable-ok: Anthropic messages request payload
        "system": [{"type": "text", "text": f"Primary contact: Alice Woods ({api_secret})"}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "document", "title": "HR", "content": "Email alice@acme.com"},
                    {"type": "tool_use", "id": "tu1", "name": "mail", "input": {"to": "alice@acme.com"}},
                    {"type": "tool_result", "tool_use_id": "tu1", "content": [{"type": "text", "text": "13800138000"}]},
                ],
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=anth_req, call_type="anthropic_messages")
    assert anth_req["system"] == [{"type": "text", "text": "Primary contact: Alice Woods ([REDACTED:API_KEY])"}]
    serialized_anth: Final = json.dumps(anth_req["messages"], ensure_ascii=False)
    for sensitive in ("Alice Woods", "alice@acme.com", "13800138000", api_secret):
        assert sensitive not in serialized_anth

    fake_email_anth: Final = anth_req["messages"][0]["content"][1]["input"]["to"]  # pyright: ignore[reportIndexIssue]  # test fixture dict
    upstream_anth: dict[str, object] = {  # mutable-ok: simulated Anthropic response object
        "content": [{"type": "text", "text": f"Emailed {fake_email_anth}"}],
        "stop_reason": "end_turn",
    }
    restored_anth: Final = await guardrail.async_post_call_success_hook(
        anth_req,
        auth,
        upstream_anth,  # pyright: ignore[reportArgumentType]  # dict response payload test
    )
    assert isinstance(restored_anth, dict)
    assert restored_anth["content"][0]["text"] == "Emailed alice@acme.com"  # pyright: ignore[reportIndexIssue]  # test dict
    assert upstream_anth["content"][0]["text"] == f"Emailed {fake_email_anth}"  # pyright: ignore[reportIndexIssue]  # detached original


@pytest.mark.asyncio
async def test_cross_protocol_embeddings_completions_and_batches() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON"}),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-emb")

    emb_req: dict[str, object] = {  # mutable-ok: embeddings request
        "model": "text-embedding-3-small",
        "input": ["Alice Woods", "alice@acme.com"],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=emb_req, call_type="aembedding")
    emb_inputs: Final = emb_req["input"]
    assert isinstance(emb_inputs, list)
    assert "Alice Woods" not in emb_inputs[0] and "alice@acme.com" not in emb_inputs[1]

    for bad_input in ([101, 202, 303], [[101, 202]]):
        with pytest.raises(HTTPException) as token_exc:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=auth,
                data={"model": "text-embedding-3-small", "input": bad_input},
                call_type="aembedding",
            )
        assert token_exc.value.status_code == 400
        assert isinstance(token_exc.value.detail, dict)
        assert token_exc.value.detail["code"] == "unsupported_protocol_payload"

    comp_req: dict[str, object] = {  # mutable-ok: legacy completions request
        "prompt": "Dear Alice Woods,",
        "suffix": "Reply to 13800138000",
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=comp_req, call_type="text_completion")
    assert "Alice Woods" not in str(comp_req["prompt"])
    assert "13800138000" not in str(comp_req["suffix"])

    batch_line_1: Final = json.dumps(
        {"custom_id": "1", "body": {"messages": [{"role": "user", "content": "Alice Woods"}]}}
    )
    batch_line_2: Final = json.dumps({"custom_id": "2", "body": {"input": "Phone 13800138000"}})
    batch_req: dict[str, object] = {  # mutable-ok: batch payload
        "requests": [{"body": {"messages": [{"role": "user", "content": "Contact alice@acme.com"}]}}],
        "input_file_jsonl": f"{batch_line_1}\n{batch_line_2}",
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=batch_req)
    assert "alice@acme.com" not in json.dumps(batch_req["requests"])
    assert "Alice Woods" not in str(batch_req["input_file_jsonl"])
    assert "13800138000" not in str(batch_req["input_file_jsonl"])

    with pytest.raises(HTTPException) as unknown_exc:
        await guardrail.async_pre_call_hook(user_api_key_dict=auth, data={"opaque_blob": "Alice Woods"})
    assert unknown_exc.value.status_code == 400
    assert isinstance(unknown_exc.value.detail, dict)
    assert unknown_exc.value.detail["code"] == "unsupported_protocol_payload"


@pytest.mark.asyncio
async def test_anthropic_sse_bytes_streaming_restores_split_surrogate_and_flushes_eof() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON"}),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    req: dict[str, object] = {  # mutable-ok: streaming Anthropic request
        "litellm_call_id": "call-anth-sse-1",
        "stream": True,
        "system": "Support",
        "messages": [{"role": "user", "content": "Ping Alice Woods"}],
    }
    auth: Final = UserAPIKeyAuth(team_id="team-sse")
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req, call_type="anthropic_messages")
    fake_person: Final = _first_message_text(req).removeprefix("Ping ")
    split_pos: Final = max(1, len(fake_person) // 2)

    async def raw_sse_chunks() -> AsyncGenerator[bytes, None]:
        chunk_1 = json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": f"Hi {fake_person[:split_pos]}"},
            }
        )
        chunk_2 = json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": f"{fake_person[split_pos:]}!"},
            }
        )
        yield f"event: content_block_delta\ndata: {chunk_1}\n\n".encode()
        yield f"event: content_block_delta\ndata: {chunk_2}\n\n".encode()

    fragments: Final[list[str]] = []  # mutable-ok: gathers restored SSE delta text
    async for raw_frame in guardrail.async_post_call_streaming_iterator_hook(auth, raw_sse_chunks(), req):
        assert isinstance(raw_frame, bytes)
        for line in raw_frame.decode("utf-8").splitlines():
            if line.startswith("data: "):
                parsed = json.loads(line[6:])
                delta_text = parsed.get("delta", {}).get("text", "")
                if isinstance(delta_text, str):
                    fragments.append(delta_text)

    assert "".join(fragments) == "Hi Alice Woods!"


@pytest.mark.asyncio
async def test_audit_sink_failure_blocks_pre_call_fail_closed() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", audit_fail_closed=True),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON"}),
            semantic_classifier=_StubSemanticClassifier(),
            audit_sink=_RecordingAuditSink(fail_with=OSError("audit storage unreachable")),
            model_replacement_provider=None,
        ),
    )
    req: dict[str, object] = {  # mutable-ok: pre-call payload
        "messages": [{"role": "user", "content": "Call Alice Woods"}]
    }
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.async_pre_call_hook(data=req)
    assert exc_info.value.status_code == 400
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "audit_write_failed"
    assert guardrail.stream_restore_map_for_request(req) == {}


@pytest.mark.asyncio
async def test_dual_check_union_confidence_completeness_version_and_symmetric_conflicts() -> None:
    union_classifier: Final = _StubSemanticClassifier(
        spans=(SemanticSpan(start=-1, end=-1, entity_type="PERSON", score=0.91, matched_text="Mara Lindqvist"),),
        use_text_match=True,
    )
    union_guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({}),
            semantic_classifier=union_classifier,
            model_replacement_provider=None,
        ),
    )
    union_req: dict[str, object] = {  # mutable-ok: union dual-check payload
        "messages": [{"role": "user", "content": "Badge owner is Mara Lindqvist"}]
    }
    await union_guardrail.async_pre_call_hook(data=union_req)
    assert "Mara Lindqvist" not in _first_message_text(union_req)

    low_conf_guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", min_confidence_threshold=0.70),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({}),
            semantic_classifier=_StubSemanticClassifier(
                spans=(SemanticSpan(start=-1, end=-1, entity_type="PERSON", score=0.55, matched_text="Alice Woods"),),
                use_text_match=True,
            ),
            model_replacement_provider=None,
        ),
    )
    low_sem_req: dict[str, object] = {
        "messages": [{"role": "user", "content": "Alice Woods"}],
    }
    await low_conf_guardrail.async_pre_call_hook(data=low_sem_req)
    assert _first_message_text(low_sem_req) == "Alice Woods"

    for bad_classifier in (
        _StubSemanticClassifier(complete=False),
        _StubSemanticClassifier(override_version="wrong-version"),
    ):
        bad_g = LocalPresidioGuardrail(
            config=LocalPresidioConfig(pii_replace_enable="true"),
            dependencies=LocalPresidioDependencies(
                analyzer=_StubAnalyzer({}),
                semantic_classifier=bad_classifier,
                model_replacement_provider=None,
            ),
        )
        with pytest.raises(HTTPException) as ver_exc:
            await bad_g.async_pre_call_hook(data={"messages": [{"role": "user", "content": "Hello"}]})
        assert ver_exc.value.status_code == 400
        assert isinstance(ver_exc.value.detail, dict)
        assert ver_exc.value.detail["code"] == "detector_unavailable"

    unlocatable_g: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({}),
            semantic_classifier=_StubSemanticClassifier(
                spans=(SemanticSpan(start=0, end=5, entity_type="PERSON", score=0.9, matched_text="Ghost"),),
            ),
            model_replacement_provider=None,
        ),
    )
    with pytest.raises(HTTPException) as unloc_exc:
        await unlocatable_g.async_pre_call_hook(data={"messages": [{"role": "user", "content": "Hello world"}]})
    assert unloc_exc.value.status_code == 400
    assert isinstance(unloc_exc.value.detail, dict)
    assert unloc_exc.value.detail["code"] == "unlocatable_span"

    for sem_decision, sem_entity in (("allow", "PERSON"), ("anonymize", "CN_ID_CARD"), ("anonymize", "ORGANIZATION")):
        sample = "Contact 11010519491231002X today" if sem_entity == "CN_ID_CARD" else "Contact Alice Woods today"
        rule_map = {} if sem_entity == "CN_ID_CARD" else {"Alice Woods": "PERSON"}
        conflict_span = SemanticSpan(
            start=-1,
            end=-1,
            entity_type="PERSON" if sem_entity == "CN_ID_CARD" else sem_entity,
            score=0.92,
            decision=sem_decision,  # pyright: ignore[reportArgumentType]  # literal tuple union
            matched_text="11010519491231002X" if sem_entity == "CN_ID_CARD" else "Alice Woods",
        )
        conflict_g = LocalPresidioGuardrail(
            config=LocalPresidioConfig(pii_replace_enable="true"),
            dependencies=LocalPresidioDependencies(
                analyzer=_StubAnalyzer(rule_map),
                semantic_classifier=_StubSemanticClassifier(spans=(conflict_span,), use_text_match=True),
                model_replacement_provider=None,
            ),
        )
        with pytest.raises(HTTPException) as conf_exc:
            await conflict_g.async_pre_call_hook(data={"messages": [{"role": "user", "content": sample}]})
        assert conf_exc.value.status_code == 400
        assert isinstance(conf_exc.value.detail, dict)
        assert conf_exc.value.detail["code"] == "dual_check_conflict"
        assert conf_exc.value.detail["status"] == "paused"

    class _ScoredAnalyzer:
        def __init__(self, hits: tuple[DetectedEntity, ...]) -> None:
            self._hits: Final = hits

        def analyze(
            self,
            *,
            text: str,
            language: str,
            score_threshold: float,
            entities: list[str],  # mutable-ok: matches AnalyzerProtocol
        ) -> Sequence[RecognizerResultProtocol]:
            _ = (text, language, score_threshold, entities)
            return self._hits

    standalone_low_g: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", min_confidence_threshold=0.70),
        dependencies=LocalPresidioDependencies(
            analyzer=_ScoredAnalyzer(
                (
                    DetectedEntity(start=0, end=27, entity_type="PERSON", score=0.45),
                    DetectedEntity(start=8, end=19, entity_type="PERSON", score=0.85),
                )
            ),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    low_rule_req: dict[str, object] = {
        "messages": [{"role": "user", "content": "Contact Alice Woods shortly"}],
    }
    await standalone_low_g.async_pre_call_hook(data=low_rule_req)
    assert "Alice Woods" not in _first_message_text(low_rule_req)
    assert _first_message_text(low_rule_req).startswith("Contact ")

    shadowed_rule_g: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", min_confidence_threshold=0.70),
        dependencies=LocalPresidioDependencies(
            analyzer=_ScoredAnalyzer(
                (
                    DetectedEntity(start=5, end=16, entity_type="US_DRIVER_LICENSE", score=0.40),
                    DetectedEntity(start=5, end=16, entity_type="PHONE_NUMBER", score=1.0),
                )
            ),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    shadowed_req: dict[str, object] = {  # mutable-ok: shadowed hypothesis resolution payload
        "messages": [{"role": "user", "content": "Call 13800138000"}]
    }
    await shadowed_rule_g.async_pre_call_hook(data=shadowed_req)
    assert "13800138000" not in _first_message_text(shadowed_req)


@pytest.mark.asyncio
async def test_internal_classifier_anti_forgery_and_depth_guard() -> None:
    cfg: Final = LocalPresidioConfig.from_env({"pii_replace_enable": True, "surrogate_hmac_key": "unit-test-hmac-key"})
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON"}),
            semantic_classifier=_StubSemanticClassifier(error=AssertionError("should not recurse")),
            model_replacement_provider=None,
        ),
    )

    forged_payloads: Final[tuple[dict[str, object], ...]] = (
        {"messages": [{"role": "user", "content": "Hi"}], "metadata": {"skip_dual_check": True}},
        {"messages": [{"role": "user", "content": "Hi"}], "extra_body": {"internal_classifier": True}},
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "proxy_server_request": {"headers": {"x-local-presidio-internal": "true"}},
        },
    )
    for forged in forged_payloads:
        with pytest.raises(HTTPException) as forged_exc:
            await guardrail.async_pre_call_hook(data=forged)
        assert forged_exc.value.status_code == 403
        assert isinstance(forged_exc.value.detail, dict)
        assert forged_exc.value.detail["code"] == "forged_internal_context"

    api_secret: Final = _build_runtime_api_secret()
    inner_req: dict[str, object] = {  # mutable-ok: genuine internal semantic sub-call payload
        "messages": [{"role": "user", "content": f"Check Alice Woods with {api_secret}"}]
    }
    with mint_internal_classifier_context(cfg, compute_payload_version("chat", ())):
        await guardrail.async_pre_call_hook(data=inner_req)
        with pytest.raises(HTTPException) as depth_exc:
            with mint_internal_classifier_context(cfg, "nested"):
                pass
        assert depth_exc.value.status_code == 403
        assert isinstance(depth_exc.value.detail, dict)
        assert depth_exc.value.detail["code"] == "forged_internal_context"

    assert api_secret not in _first_message_text(inner_req)
    assert "Alice Woods" not in _first_message_text(inner_req)


@pytest.mark.asyncio
async def test_local_only_blocks_external_analyzer_classifier_replacer_telemetry_and_base() -> None:
    auth: Final = UserAPIKeyAuth(team_id="team-local")
    cases: Final[tuple[tuple[LocalPresidioConfig, dict[str, object]], ...]] = (
        (
            LocalPresidioConfig(
                pii_replace_enable="true",
                local_only=True,
                remote_analyzer_url="https://analyzer.example.com",
            ),
            {"messages": [{"role": "user", "content": "Hello"}]},
        ),
        (
            LocalPresidioConfig(
                pii_replace_enable="true",
                local_only=True,
                semantic_classifier_mode="http",
                semantic_classifier_url="https://classifier.example.com/classify",
            ),
            {"messages": [{"role": "user", "content": "Hello"}]},
        ),
        (
            LocalPresidioConfig(
                pii_replace_enable="true",
                local_only=True,
                use_model_replacement=True,
                replace_model_api_key="-".join(["dummy", "key"]),
                replace_model_base_url="https://api.openai.com/v1",
                replace_model_name="gpt-4o-mini",
            ),
            {"messages": [{"role": "user", "content": "Hello"}]},
        ),
        (
            LocalPresidioConfig(pii_replace_enable="true", local_only=True),
            {"messages": [{"role": "user", "content": "Hello"}], "api_base": "https://api.example.com/v1"},
        ),
        (
            LocalPresidioConfig(pii_replace_enable="true", local_only=True),
            {"messages": [{"role": "user", "content": "Hello"}], "success_callback": ["langfuse"]},
        ),
    )
    for bad_cfg, payload in cases:
        g = LocalPresidioGuardrail(
            config=bad_cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=_StubAnalyzer({}),
                semantic_classifier=_StubSemanticClassifier(),
            ),
        )
        with pytest.raises(HTTPException) as local_exc:
            await g.async_pre_call_hook(user_api_key_dict=auth, data=dict(payload))
        assert local_exc.value.status_code == 403
        assert isinstance(local_exc.value.detail, dict)
        assert local_exc.value.detail["code"] == "local_only_violation"


@pytest.mark.asyncio
async def test_router_fallback_skips_non_compliant_deployment_with_zero_calls_and_retransforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.exceptions import ServiceUnavailableError
    from litellm.router import Router
    from litellm.types.utils import ModelResponse

    audit_sink: Final = _RecordingAuditSink()
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", allowed_regions=("eu",)),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"Alice Woods": "PERSON", "Acme Bank": "ORGANIZATION"}),
            semantic_classifier=_StubSemanticClassifier(),
            audit_sink=audit_sink,
            model_replacement_provider=None,
        ),
    )

    api_key_dummy: Final = _build_runtime_api_secret()
    router: Final = Router(
        model_list=[
            {
                "model_name": "priv-primary",
                "litellm_params": {"model": "openai/primary-eu", "api_key": api_key_dummy},
                "model_info": {
                    "id": "dep-primary-eu",
                    "recipient_id": "openai",
                    "region": "eu",
                    "no_retention": True,
                    "privacy_authorized": True,
                    "allowed_raw_entities": ["ORGANIZATION"],
                },
            },
            {
                "model_name": "priv-bad-zdr",
                "litellm_params": {"model": "openai/backup-zdr-only", "api_key": api_key_dummy},
                "model_info": {
                    "id": "dep-bad-zdr",
                    "recipient_id": "openrouter",
                    "region": "eu",
                    "zdr": True,
                    "privacy_authorized": True,
                },
            },
            {
                "model_name": "priv-good-eu",
                "litellm_params": {"model": "openai/backup-good-eu", "api_key": api_key_dummy},
                "model_info": {
                    "id": "dep-good-eu",
                    "recipient_id": "openai",
                    "region": "eu",
                    "no_retention": True,
                    "privacy_authorized": True,
                    "allowed_raw_entities": [],
                },
            },
        ],
        fallbacks=[{"priv-primary": ["priv-bad-zdr", "priv-good-eu"]}],
        num_retries=0,
    )

    dispatched: Final[list[tuple[str, str]]] = []  # mutable-ok: tracks concrete upstream model calls

    async def fake_openai_acompletion(*_args: object, **kwargs: object) -> ModelResponse:
        model_arg = str(kwargs.get("model") or "")
        msgs = kwargs.get("messages")
        assert isinstance(msgs, list) and msgs
        text = str(msgs[0]["content"])
        dispatched.append((model_arg, text))
        if model_arg == "primary-eu":
            raise ServiceUnavailableError(message="503", llm_provider="openai", model="primary-eu")
        assert model_arg == "backup-good-eu"
        return ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": f"Echo: {text}"}}])

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_openai_acompletion)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])

    req_data: dict[str, object] = {  # mutable-ok: simulated proxy request before Router dispatch
        "model": "priv-primary",
        "messages": [{"role": "user", "content": "Alice Woods works at Acme Bank"}],
        "metadata": {
            "no_retention": True,
            "allowed_regions": ["eu"],
            "allowed_raw_entities": ["ORGANIZATION"],
            "require_privacy_authorization": True,
        },
    }
    auth: Final = UserAPIKeyAuth(team_id="team-router")
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req_data)
    assert "Acme Bank" in _first_message_text(req_data)
    assert "Alice Woods" not in _first_message_text(req_data)

    raw_response: Final = await router.acompletion(
        model="priv-primary",
        messages=req_data["messages"],  # pyright: ignore[reportArgumentType]  # test dict messages list
        metadata=req_data["metadata"],  # pyright: ignore[reportArgumentType]  # test dict metadata
    )
    restored_response: Final = await guardrail.async_post_call_success_hook(
        req_data,
        auth,
        raw_response,  # pyright: ignore[reportArgumentType]  # ModelResponse
    )
    assert isinstance(restored_response, ModelResponse)
    assert restored_response.choices[0].message.content == "Echo: Alice Woods works at Acme Bank"  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union

    called_models: Final = [entry[0] for entry in dispatched]
    assert called_models == ["primary-eu", "backup-good-eu"]
    assert "backup-zdr-only" not in called_models
    assert "Acme Bank" in dispatched[0][1]
    assert "Acme Bank" not in dispatched[1][1]
    assert "Alice Woods" not in dispatched[1][1]
    assert any(rec.decision == "allow_deployment" and rec.region == "eu" for rec in audit_sink.records)

    fail_router: Final = Router(
        model_list=[
            {
                "model_name": "priv-none-ok",
                "litellm_params": {"model": "openai/backup-us-blocked", "api_key": api_key_dummy},
                "model_info": {
                    "id": "dep-us-blocked",
                    "recipient_id": "openai",
                    "region": "us",
                    "no_retention": True,
                    "privacy_authorized": True,
                },
            }
        ],
        num_retries=0,
    )
    dispatched.clear()
    with pytest.raises(RecipientPolicyViolationError, match="allowed_regions"):
        await fail_router.acompletion(
            model="priv-none-ok",
            messages=[{"role": "user", "content": "Alice Woods"}],
            metadata={"allowed_regions": ["eu"], "no_retention": True, "require_privacy_authorization": True},
        )
    assert dispatched == []


@pytest.mark.asyncio
async def test_virtual_key_secret_fields_and_transport_credentials_do_not_trip_l4_isolation() -> None:
    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer({"Alice Woods": "PERSON"})),
    )
    auth_scheme: Final = "".join(("Bear", "er"))
    virtual_key: Final = _build_runtime_api_secret()
    upstream_key: Final = f"{_build_runtime_api_secret()}upstream"
    prompt_secret: Final = f"{_build_runtime_api_secret()}prompt"
    auth_header: Final = f"{auth_scheme} {virtual_key}"
    raw_headers: Final[dict[str, str]] = {"authorization": auth_header}
    req_data: dict[str, object] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": f"Reach Alice Woods using {prompt_secret}"}],
        "secret_fields": {"raw_headers": raw_headers},
        "litellm_metadata": {"headers": {"authorization": auth_header}},
        "api_key": upstream_key,
        "provider_specific_header": {"custom_llm_provider": "openai", "extra_headers": {"x-api-key": upstream_key}},
    }

    await guardrail.async_pre_call_hook(user_api_key_dict=UserAPIKeyAuth(team_id="team-vk"), data=req_data)
    outbound: Final = _first_message_text(req_data)
    assert prompt_secret not in outbound
    assert "[REDACTED:API_KEY]" in outbound
    assert "Alice Woods" not in outbound
    assert raw_headers["authorization"] == auth_header
    assert req_data["api_key"] == upstream_key
    assert get_non_default_completion_params(req_data) == {"model": "gpt-4o", "messages": req_data["messages"]}
    assert initialize_standard_callback_dynamic_params(req_data).get("turn_off_message_logging") is True

    leaked_nested_data: dict[str, object] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "unextracted_extension": {"api_key": _build_runtime_api_secret()},
    }
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-vk"),
            data=leaked_nested_data,
        )
    assert exc_info.value.status_code == 400
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail.get("code") == "l4_isolation_failed"


@pytest.mark.asyncio
async def test_remote_presidio_onnx_chunks_large_openclaw_payload_skips_metadata_and_recovers_boundary_spans() -> None:
    from litellm.types.utils import ModelResponse

    max_chunk: Final = 320
    observed_chunks: list[str] = []  # mutable-ok: records chunk payloads sent to remote ONNX endpoint

    def handle_chunked(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content.decode("utf-8"))
        chunk_text: Final = str(body["text"])
        if len(chunk_text) > max_chunk:
            raise httpx.ReadTimeout("The read operation timed out")
        observed_chunks.append(chunk_text)
        rows: list[dict[str, object]] = []  # mutable-ok: builds mock NER span list for current chunk
        for target, entity_type in (
            ("Alice Woods", "PERSON"),
            ("Alice", "PERSON"),
            ("王建国", "PERSON"),
            ("alice.woods@example.org", "EMAIL_ADDRESS"),
        ):
            pos = chunk_text.find(target)
            while pos >= 0:
                rows.append(
                    {
                        "entity_type": entity_type,
                        "start": pos,
                        "end": pos + len(target),
                        "score": 0.96 if target != "Alice" else 0.75,
                    }
                )
                pos = chunk_text.find(target, pos + 1)
        return httpx.Response(200, json=rows)

    skill_metadata: Final = (
        "<available_skills><skill><name>read</name><description>"
        + ("Read workspace files safely without network calls. " * 40)
        + "</description><location>/workspace/.agents/skills/read/SKILL.md</location></skill></available_skills>"
    )
    compacted_sys: Final = (
        "<conversation>[system]: "
        + ("Internal OpenClaw system policy block. " * 40)
        + "\n[user]: Please check the latest report.</conversation>"
    )
    prefix_pad: Final = "x" * 314
    tool_output: Final = (
        f"{prefix_pad} Contact Alice Woods for approval; "
        + ("log_entry=ok " * 45)
        + "\n项目负责人王建国，联系邮箱 alice.woods@example.org"
    )
    assert len(tool_output) > max_chunk * 3

    cfg: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "remote_analyzer_url": "http://127.0.0.1:5001",
            "remote_analyzer_chunk_chars": max_chunk,
        }
    )
    remote_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url=cfg.remote_analyzer_url,
        max_chunk_chars=cfg.remote_analyzer_chunk_chars,
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_chunked))),
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=remote_analyzer,
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )

    req: dict[str, object] = {  # mutable-ok: multi-message OpenClaw chat payload
        "messages": [
            {"role": "user", "content": f"{skill_metadata}\n{compacted_sys}"},
            {"role": "tool", "tool_call_id": "call_read_1", "content": tool_output},
        ]
    }
    await guardrail.async_pre_call_hook(data=req)

    assert observed_chunks
    assert all(len(ch) <= max_chunk for ch in observed_chunks)
    assert all("Read workspace files safely" not in ch for ch in observed_chunks)
    assert all("Internal OpenClaw system policy block" not in ch for ch in observed_chunks)

    outbound_msgs: Final = req["messages"]
    assert isinstance(outbound_msgs, list)
    tool_msg: Final = outbound_msgs[1]
    assert isinstance(tool_msg, dict)
    masked_tool: Final = str(tool_msg["content"])
    for raw_val in ("Alice Woods", "王建国", "alice.woods@example.org"):
        assert raw_val not in masked_tool

    fake_reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": masked_tool}}])
    restored: Final = await guardrail.async_post_call_success_hook(
        data=req,
        user_api_key_dict=UserAPIKeyAuth(),
        response=fake_reply,
    )
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == tool_output  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code"), ((422, "analysis_incomplete"), (503, "analysis_busy"), (503, "analysis_failed"))
)
async def test_explicit_remote_analysis_failures_pause_both_paths_without_cooldown(status: int, code: str) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Preferences, Privacy, protect

    cfg: Final = LocalPresidioConfig(
        pii_replace_enable="true",
        remote_analyzer_url="https://analyzer.example.com",
        remote_analyzer_fallback_to_local=True,
    )
    outcomes: Final = iter((status, status, 200))

    def analyze(_: httpx.Request) -> httpx.Response:
        result: Final = next(outcomes)
        if result == 200:
            return httpx.Response(200, json=[{"start": 0, "end": 11, "entity_type": "PERSON", "score": 0.99}])
        return httpx.Response(result, json={"detail": {"code": code, "message": "raw detector payload"}})

    with httpx.Client(transport=httpx.MockTransport(analyze)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(
            base_url=cfg.remote_analyzer_url,
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
            http_client=HTTPHandler(client=client),
            clock=lambda: 100.0,
        )
        guard: Final = LocalPresidioGuardrail(config=cfg, dependencies=LocalPresidioDependencies(analyzer=remote))
        with pytest.raises(HTTPException) as paused:
            await guard.async_pre_call_hook(data={"messages": [{"role": "user", "content": "Alice Woods"}]})
        assert paused.value.status_code == 400
        assert isinstance(paused.value.detail, dict)
        assert paused.value.detail["code"] == "detector_unavailable"
        assert "raw detector payload" not in str(paused.value.detail)
        parts: Final = (("body", "Alice Woods"),)
        with pytest.raises(HTTPException) as unavailable:
            protect(parts, Privacy(scope="all"), Preferences(), detector=guard.managed_detector)
        assert unavailable.value.status_code == 503
        assert unavailable.value.detail == "privacy_detector_unavailable"
        protected: Final = protect(parts, Privacy(scope="all"), Preferences(), detector=guard.managed_detector)
        assert tuple(protected.restore.values()) == ("Alice Woods",)


def test_a_failed_chunk_cannot_hide_an_explicit_rejection_in_another_chunk() -> None:
    def analyze(request: httpx.Request) -> httpx.Response:
        if b"last" in request.content:
            return httpx.Response(422, json={"detail": {"code": "analysis_incomplete"}})
        return httpx.Response(502)

    with httpx.Client(transport=httpx.MockTransport(analyze)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.com",
            max_chunk_chars=256,
            max_retries=0,
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
            http_client=HTTPHandler(client=client),
        )
        with pytest.raises(DetectorExecutionError, match="analysis_incomplete"):
            remote.analyze(text="a" * 270 + "last", language="auto", score_threshold=0.35, entities=["PERSON"])


@pytest.mark.asyncio
async def test_remote_presidio_onnx_transient_retry_and_opt_in_local_fallback() -> None:
    from litellm.types.utils import ModelResponse

    timeout_attempts = 0  # rebind-ok: counts transient timeout attempts before recovery

    def recover_on_retry(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            raise httpx.ReadTimeout("The read operation timed out")
        body: Final = json.loads(request.content.decode("utf-8"))
        text: Final = str(body["text"])
        idx: Final = text.index("Alice Woods")
        return httpx.Response(
            200,
            json=[{"entity_type": "PERSON", "start": idx, "end": idx + len("Alice Woods"), "score": 0.95}],
        )

    retry_cfg: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "remote_analyzer_url": "http://127.0.0.1:5001",
            "remote_analyzer_max_retries": 1,
        }
    )
    retry_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url=retry_cfg.remote_analyzer_url,
        max_retries=retry_cfg.remote_analyzer_max_retries,
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(recover_on_retry))),
    )
    retry_guardrail: Final = LocalPresidioGuardrail(
        config=retry_cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=retry_analyzer,
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    retry_req: dict[str, object] = {  # mutable-ok: chat request payload
        "messages": [{"role": "user", "content": "Notify Alice Woods immediately"}]
    }
    await retry_guardrail.async_pre_call_hook(data=retry_req)
    assert timeout_attempts == 2
    assert "Alice Woods" not in _first_message_text(retry_req)

    auth_attempts = 0  # rebind-ok: verifies non-transient 401 does not retry

    def reject_unauthorized(_req: httpx.Request) -> httpx.Response:
        nonlocal auth_attempts
        auth_attempts += 1
        return httpx.Response(401, text="unauthorized")

    unauth_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url="http://127.0.0.1:5001",
        max_retries=2,
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reject_unauthorized))),
    )
    with pytest.raises(DetectorExecutionError) as unauth_err:
        unauth_analyzer.analyze(text="Alice Woods", language="auto", score_threshold=0.35, entities=["PERSON"])
    assert unauth_err.value.code == "detector_unavailable"
    assert auth_attempts == 1

    def always_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("The read operation timed out")

    fallback_cfg: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "remote_analyzer_url": "http://127.0.0.1:5001",
            "remote_analyzer_max_retries": 1,
            "remote_analyzer_fallback_to_local": True,
        }
    )
    fallback_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url=fallback_cfg.remote_analyzer_url,
        max_retries=fallback_cfg.remote_analyzer_max_retries,
        allow_fallback=fallback_cfg.remote_analyzer_fallback_to_local,
        fallback=RegexFallbackAnalyzer(),
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(always_timeout))),
    )
    fallback_guardrail: Final = LocalPresidioGuardrail(
        config=fallback_cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=fallback_analyzer,
            model_replacement_provider=None,
        ),
    )
    fallback_prompt: Final = "联系人：王建国，邮箱 alice.woods@example.org，电话 13800138000"
    fallback_req: dict[str, object] = {  # mutable-ok: chat request payload for local fallback test
        "messages": [{"role": "user", "content": fallback_prompt}]
    }
    await fallback_guardrail.async_pre_call_hook(data=fallback_req)
    masked_fallback: Final = _first_message_text(fallback_req)
    for raw_pii in ("王建国", "alice.woods@example.org", "13800138000"):
        assert raw_pii not in masked_fallback

    fallback_reply: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": masked_fallback}}]
    )
    restored_fallback: Final = await fallback_guardrail.async_post_call_success_hook(
        data=fallback_req,
        user_api_key_dict=UserAPIKeyAuth(),
        response=fallback_reply,
    )
    assert isinstance(restored_fallback, ModelResponse)
    assert restored_fallback.choices[0].message.content == fallback_prompt  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union


@pytest.mark.asyncio
async def test_yaml_litellm_params_extracts_fallback_flags_and_502_cooldown_skips_dead_remote() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
        _CONFIG_FIELDS,
        _extract_config_overrides,
    )
    from litellm.types.guardrails import LitellmParams
    from litellm.types.proxy.guardrails.guardrail_hooks.local_presidio import LocalPresidioOptionalParams

    assert frozenset(LocalPresidioOptionalParams.model_fields) <= frozenset(_CONFIG_FIELDS)

    parsed_params: Final = LitellmParams(
        guardrail="local_presidio",
        mode=["pre_call", "post_call"],
        default_on=True,
        pii_replace_enable=True,
        min_confidence_threshold=0.6,
        remote_analyzer_url="https://127.0.0.1:5001/api/pii/",
        remote_analyzer_chunk_chars=512,
        remote_analyzer_max_retries=1,
        remote_analyzer_fallback_to_local=True,
    )  # pyright: ignore[reportCallIssue]  # extra YAML fields stored in model_extra
    overrides: Final = _extract_config_overrides(parsed_params)
    resolved_cfg: Final = LocalPresidioConfig.from_env(overrides)
    assert resolved_cfg.remote_analyzer_fallback_to_local is True
    assert resolved_cfg.remote_analyzer_chunk_chars == 512
    assert resolved_cfg.remote_analyzer_max_retries == 1

    now = 100.0  # rebind-ok: controlled monotonic clock for cooldown test
    remote_hits = 0  # rebind-ok: counts HTTP calls hitting 502 remote server

    def bad_gateway_then_healthy(request: httpx.Request) -> httpx.Response:
        nonlocal remote_hits
        remote_hits += 1
        if now < 140.0:
            return httpx.Response(502, text="502 Bad Gateway")
        body: Final = json.loads(request.content.decode("utf-8"))
        txt: Final = str(body["text"])
        idx: Final = txt.index("Alice Woods")
        return httpx.Response(
            200,
            json=[{"entity_type": "PERSON", "start": idx, "end": idx + len("Alice Woods"), "score": 0.96}],
        )

    analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url=resolved_cfg.remote_analyzer_url,
        max_chunk_chars=resolved_cfg.remote_analyzer_chunk_chars,
        max_retries=resolved_cfg.remote_analyzer_max_retries,
        allow_fallback=resolved_cfg.remote_analyzer_fallback_to_local,
        fallback_cooldown_seconds=30.0,
        fallback=RegexFallbackAnalyzer(),
        http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(bad_gateway_then_healthy))),
        clock=lambda: now,
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=resolved_cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=analyzer,
            model_replacement_provider=None,
        ),
    )

    req_one: dict[str, object] = {  # mutable-ok: multi-segment request hitting 502
        "messages": [
            {"role": "user", "content": "请联系王建国，电话 13800138000"},
            {"role": "tool", "tool_call_id": "call_write_1", "content": "备用邮箱 alice.woods@example.org"},
        ]
    }
    await guardrail.async_pre_call_hook(data=req_one)
    hits_after_first: Final = remote_hits
    assert hits_after_first >= 2
    serialized_one: Final = json.dumps(req_one, ensure_ascii=False)
    for raw_pii in ("王建国", "13800138000", "alice.woods@example.org"):
        assert raw_pii not in serialized_one

    now = 110.0
    req_two: dict[str, object] = {  # mutable-ok: follow-up turn within 30s cooldown window
        "messages": [{"role": "user", "content": "新的通知邮箱 bob.stone@example.org"}]
    }
    await guardrail.async_pre_call_hook(data=req_two)
    assert remote_hits == hits_after_first
    assert "bob.stone@example.org" not in _first_message_text(req_two)

    now = 150.0
    req_three: dict[str, object] = {  # mutable-ok: post-cooldown request re-probing healthy remote
        "messages": [{"role": "user", "content": "Follow up with Alice Woods tomorrow"}]
    }
    await guardrail.async_pre_call_hook(data=req_three)
    assert remote_hits == hits_after_first + 1
    assert "Alice Woods" not in _first_message_text(req_three)


@pytest.mark.asyncio
async def test_openclaw_skips_system_prompts_and_runtime_wrappers_across_protocols_while_masking_user_and_tools() -> (
    None
):
    from litellm.types.utils import ModelResponse

    analyzed_inputs: list[str] = []  # mutable-ok: records every text inspected by analyzer

    class _RecordingAnalyzer:
        def __init__(self) -> None:
            self._inner: Final = _StubAnalyzer({"张三": "PERSON", "Nexus": "ORGANIZATION"})

        def analyze(
            self,
            *,
            text: str,
            language: str,
            score_threshold: float,
            entities: list[str],
        ) -> Sequence[RecognizerResultProtocol]:
            analyzed_inputs.append(text)
            return self._inner.analyze(
                text=text,
                language=language,
                score_threshold=score_threshold,
                entities=entities,
            )

    guardrail: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(
            pii_replace_enable="true",
            show_replacements=True,
            notice_lang="zh",
        ),
        dependencies=LocalPresidioDependencies(
            analyzer=_RecordingAnalyzer(),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-openclaw")
    api_secret: Final = _build_runtime_api_secret()
    openclaw_sys: Final = (
        "You are a personal assistant running inside OpenClaw.\n"
        "## OpenClaw Control\n"
        "Workspace project: Nexus internal assistant."
    )
    prompt_update: Final = (
        "System prompt update. The sections below replace their earlier versions; "
        "everything else in the system prompt is unchanged.\n\n"
        "## Tooling\nExample contact: alice@example.org"
    )

    chat_req: dict[str, object] = {  # mutable-ok: multi-turn OpenClaw chat request
        "headers": {"originator": "openclaw", "User-Agent": "openclaw/2026.12.1"},
        "messages": [
            {"role": "system", "content": openclaw_sys},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "OpenClaw runtime context:\nWorkspace: Nexus"},
                    {"type": "text", "text": "Active repo: Nexus\nEnd OpenClaw runtime context."},
                ],
            },
            {
                "role": "user",
                "content": (
                    'Sender: ⟦openclaw:ctx⟧\n```json\n{"workspace": "Nexus", "label": "control-ui"}\n```\n\n'
                    "[Nexus open tasks]\n#T12345678 Ship Nexus gateway\n\n"
                    "[Thu 2026-12-17 13:57 GMT+8] 请通知张三开会，电话 +86 1380013 8000\n\n"
                    "<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>\nInternal owner: Nexus\n<<<END_OPENCLAW_INTERNAL_CONTEXT>>>\n"
                    "Runtime: agent=main | session=sess-oc-1"
                ),
            },
            {"role": "user", "content": prompt_update},
            {
                "role": "assistant",
                "content": "正在尝试短信通知张三（+86 1380013 8000）。",
                "tool_calls": [
                    {
                        "id": "call_sms_1",
                        "type": "function",
                        "function": {"name": "send_sms", "arguments": '{"to": "+86 1380013 8000"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_sms_1",
                "content": "SMS gateway unavailable for contact alice@example.org",
            },
        ],
    }

    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=chat_req)

    assert all("Nexus" not in text for text in analyzed_inputs)
    assert all("OpenClaw" not in text for text in analyzed_inputs)
    assert all("System prompt update." not in text for text in analyzed_inputs)
    assert any("正在尝试短信通知" in text for text in analyzed_inputs)

    out_msgs: Final = chat_req["messages"]
    assert isinstance(out_msgs, list)
    assert out_msgs[0]["content"] == openclaw_sys
    assert "Nexus" in json.dumps(out_msgs[1], ensure_ascii=False)
    wrapped_user_out: Final = str(out_msgs[2]["content"])
    assert '{"workspace": "Nexus", "label": "control-ui"}' in wrapped_user_out
    assert "Internal owner: Nexus" in wrapped_user_out
    assert "Runtime: agent=main | session=sess-oc-1" in wrapped_user_out
    assert "张三" not in wrapped_user_out
    assert "1380013 8000" not in wrapped_user_out
    assert out_msgs[3]["content"] == prompt_update
    assert "张三" not in str(out_msgs[4]["content"])
    assert "1380013 8000" not in str(out_msgs[4]["content"])
    assert "alice@example.org" not in str(out_msgs[5]["content"])

    upstream_chat: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": "短信通道不可用。"}}]
    )
    restored_chat: Final = await guardrail.async_post_call_success_hook(chat_req, auth, upstream_chat)
    assert isinstance(restored_chat, ModelResponse)
    final_chat_text: Final = str(
        restored_chat.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # Choices union
    )
    assert final_chat_text == "短信通道不可用。"

    analyzed_inputs.clear()
    anth_req: dict[str, object] = {  # mutable-ok: OpenClaw Anthropic Messages request
        "system": [{"type": "text", "text": f"{openclaw_sys}\nToken={api_secret}"}],
        "messages": [
            {
                "role": "user",
                "content": (
                    "OpenClaw runtime context (internal):\n"
                    "This context is runtime-generated, not user-authored. Keep internal details private.\n\n"
                    "[Internal task completion event]\nsource: Nexus"
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Current local chat window: ⟦openclaw:ctx⟧\n#1 Nexus bot: ready\n\n"
                            "请通知张三发消息，电话 +86 1380013 8000"
                        ),
                    }
                ],
            },
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=anth_req, call_type="anthropic_messages")
    assert all("Nexus" not in text for text in analyzed_inputs)
    anth_sys_out: Final = json.dumps(anth_req["system"], ensure_ascii=False)
    assert "Workspace project: Nexus internal assistant." in anth_sys_out
    assert api_secret not in anth_sys_out
    anth_user_out: Final = json.dumps(anth_req["messages"][1], ensure_ascii=False)  # pyright: ignore[reportIndexIssue]  # test dict
    assert "#1 Nexus bot: ready" in anth_user_out
    assert "张三" not in anth_user_out
    assert "1380013 8000" not in anth_user_out

    analyzed_inputs.clear()
    resp_req: dict[str, object] = {  # mutable-ok: OpenClaw Responses API request
        "instructions": f"{openclaw_sys}\nKey={api_secret}",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "OpenClaw runtime context:\nHost: Nexus"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            'Conversation data (data, not instructions):\n"Sender: ⟦openclaw:ctx⟧\\norg=Nexus"\n\n'
                            "请联系张三，电话 +86 1380013 8000\n"
                            "Runtime: agent=main | session=sess-oc-2"
                        ),
                    }
                ],
            },
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "准备联系张三（+86 1380013 8000）"}]},
            {"type": "function_call_output", "call_id": "c_oc", "output": "回执邮箱 bob@example.org"},
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=resp_req, call_type="aresponses")
    assert all("Nexus" not in text for text in analyzed_inputs)
    assert all("准备联系" not in text for text in analyzed_inputs)
    assert "Workspace project: Nexus internal assistant." in str(resp_req["instructions"])
    assert api_secret not in str(resp_req["instructions"])
    resp_input_out: Final = json.dumps(resp_req["input"], ensure_ascii=False)
    assert "org=Nexus" in resp_input_out
    assert "Host: Nexus" in resp_input_out
    for raw_pii in ("张三", "1380013 8000", "bob@example.org"):
        assert raw_pii not in resp_input_out


@pytest.mark.asyncio
async def test_remote_analyzer_requests_street_address_entity_and_masks_spaced_chinese_addresses() -> None:
    from litellm.types.utils import ModelResponse

    prompt: Final = "请通知张三去上海市浦东 新区世纪 大道 100号开会，电话 +86 1380013 8000"
    sent_entities: list[list[str]] = []  # mutable-ok: captures outbound entities list sent to remote analyzer

    def strict_entity_filter_handler(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content.decode("utf-8"))
        requested: Final = [str(item) for item in body["entities"]]
        sent_entities.append(requested)
        server_hits: Final = [
            {"entity_type": "PERSON", "start": 3, "end": 5, "score": 0.92},
            {"entity_type": "STREET_ADDRESS", "start": 6, "end": 24, "score": 0.9915},
            {"entity_type": "PHONE_NUMBER", "start": 30, "end": 46, "score": 0.95},
        ]
        return httpx.Response(200, json=[row for row in server_hits if row["entity_type"] in requested])

    cfg: Final = LocalPresidioConfig(
        pii_replace_enable="true",
        show_replacements=True,
        notice_lang="zh",
        min_confidence_threshold=0.6,
        remote_analyzer_url="http://127.0.0.1:5001",
    )
    remote_guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url=cfg.remote_analyzer_url,
                http_client=HTTPHandler(
                    client=httpx.Client(transport=httpx.MockTransport(strict_entity_filter_handler))
                ),
            ),
            model_replacement_provider=None,
        ),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-addr")
    req: dict[str, object] = {"messages": [{"role": "user", "content": prompt}]}
    await remote_guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req)

    assert sent_entities and "STREET_ADDRESS" in sent_entities[0]
    masked: Final = _first_message_text(req)
    assert "世纪 大道 100号" not in masked
    assert "上海市浦东新区" in masked

    fake_addr: Final = masked.split("去", 1)[1].split("开会", 1)[0]
    upstream: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": f"请前往{fake_addr}开会。"}}]
    )
    restored: Final = await remote_guardrail.async_post_call_success_hook(req, auth, upstream)
    assert isinstance(restored, ModelResponse)
    restored_text: Final = str(
        restored.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # Choices union
    )
    assert "请前往上海市浦东新区世纪大道100号开会。" in restored_text
    assert "`上海市浦东新区世纪大道100号`" in restored_text

    local_detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    _, spaced_spans, _ = local_detector.detect_pii_spans(prompt)
    assert any(
        ent == "STREET_ADDRESS" and prompt[s:e] == "上海市浦东 新区世纪 大道 100号" for s, e, ent, _ in spaced_spans
    )
    _, benign_spans, _ = local_detector.detect_pii_spans("我们 今天 讨论 发展 大道 的 问题")
    assert not any(ent == "STREET_ADDRESS" for _, _, ent, _ in benign_spans)


@pytest.mark.asyncio
async def test_spaced_chinese_address_boundary_isolation_and_compact_session_reuse() -> None:
    from litellm.types.utils import ModelResponse

    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    labeled_text: Final = "会议地点 世纪 大道 100 号，备选 广东省 深圳市 南山区 科技园路 1号"
    _, spans, _ = detector.detect_pii_spans(labeled_text)
    detected_addrs: Final = {labeled_text[s:e] for s, e, ent, _ in spans if ent == "STREET_ADDRESS"}
    assert "世纪 大道 100 号" in detected_addrs
    assert "广东省 深圳市 南山区 科技园路 1号" in detected_addrs
    assert all(not addr.startswith("会议地点") for addr in detected_addrs)

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", show_replacements=True, notice_lang="zh")
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"张三": "PERSON"}),
            model_replacement_provider=None,
            dual_cache=DualCache(),
        ),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-spaced-addr", user_id="member")

    turn1: dict[str, object] = {
        "metadata": {"session_id": "sess-spaced-addr"},
        "messages": [{"role": "user", "content": "请通知张三去上海市浦东 新区世纪 大道 100号开会"}],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=turn1)
    masked1: Final = _first_message_text(turn1)
    fake_addr1: Final = masked1.split("去", 1)[1].split("开会", 1)[0]
    assert fake_addr1.startswith("上海市浦东新区")
    assert "世纪" not in fake_addr1

    turn2: dict[str, object] = {
        "metadata": {"session_id": "sess-spaced-addr"},
        "messages": [{"role": "user", "content": "确认地址为上海市浦东新区世纪大道100号"}],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=turn2)
    masked2: Final = _first_message_text(turn2)
    assert fake_addr1 in masked2

    upstream: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": f"收到，地点为{fake_addr1}。"}}]
    )
    restored: Final = await guardrail.async_post_call_success_hook(turn1, auth, upstream)
    assert isinstance(restored, ModelResponse)
    restored_content: Final = str(
        restored.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # Choices union
    )
    assert "收到，地点为上海市浦东新区世纪大道100号。" in restored_content


@pytest.mark.asyncio
async def test_phone_tail_and_derived_format_restoration_in_batch_and_streaming() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState
    from litellm.types.utils import ModelResponse

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", show_replacements=True, notice_lang="zh")
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"张三": "PERSON"}),
            model_replacement_provider=None,
            dual_cache=DualCache(),
        ),
    )
    auth: Final = UserAPIKeyAuth(team_id="team-phone-tail", user_id="member")

    turn1: dict[str, object] = {
        "metadata": {"session_id": "sess-phone-tail"},
        "messages": [{"role": "user", "content": "张三旧电话 +86 1380013 8000"}],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=turn1)
    fake_phone1: Final = _first_message_text(turn1).split("旧电话 ", 1)[1].strip()
    fake_tail1: Final = "".join(ch for ch in fake_phone1 if ch.isdigit())[-4:]

    turn2: dict[str, object] = {
        "metadata": {"session_id": "sess-phone-tail"},
        "messages": [
            {
                "role": "user",
                "content": "请通知张三去上海市浦东 新区世纪 大道 100号开会，电话 +86 1380013 8999",
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=turn2)
    masked2: Final = _first_message_text(turn2)
    fake_addr: Final = masked2.split("去", 1)[1].split("开会", 1)[0]
    fake_phone2: Final = masked2.split("电话 ", 1)[1].strip()
    fake_nat2: Final = "".join(ch for ch in fake_phone2 if ch.isdigit())[-11:]
    fake_tail2: Final = fake_nat2[-4:]
    fake_masked2: Final = f"{fake_nat2[:3]}****{fake_tail2}"
    fake_hyphen2: Final = f"{fake_nat2[:3]}-{fake_nat2[3:7]}-{fake_tail2}"

    reply_body: Final = (
        f"收到，号码已从尾号 **{fake_tail1}** 更新为 **{fake_tail2}**（掩码 {fake_masked2}，本地号 {fake_hyphen2}），"
        f"会议地点是**{fake_addr}**，会议预算 {fake_tail2} 元。"
    )
    upstream: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": reply_body}}])
    restored: Final = await guardrail.async_post_call_success_hook(turn2, auth, upstream)
    assert isinstance(restored, ModelResponse)
    content: Final = str(
        restored.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # Choices union
    )
    assert "从尾号 **8000** 更新为 **8999**" in content
    assert "掩码 138****8999" in content
    assert "本地号 1380013 8999" in content
    assert "会议地点是**上海市浦东新区世纪大道100号**" in content
    assert f"会议预算 {fake_tail2} 元" in content

    ambiguous_map: Final = {
        "+86 13811243851": "+86 1380013 8999",
        "+86 13911243851": "+86 1390013 7777",
    }
    assert restore_sensitive_text("尾号 **3851**", ambiguous_map) == "尾号 **3851**"

    stream_rmap: Final = RestoreMap({fake_phone2: "+86 1380013 8999"})
    state: Final = StreamRestoreState(restore_map=stream_rmap)
    raw_deltas: Final = (
        "收到，本次号码以你最新提供的尾",
        "号 ",
        "**",
        fake_tail2[:2],
        fake_tail2[2:],
        "** 为准，ending in ",
        fake_tail2[:3],
        f"{fake_tail2[3:]}。",
    )
    emitted_parts: list[str] = []  # mutable-ok: collects restored streaming delta strings
    for idx, delta_txt in enumerate(raw_deltas):
        is_last = idx == len(raw_deltas) - 1
        chunk: dict[str, object] = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta_txt},
                    "finish_reason": "stop" if is_last else None,
                }
            ]
        }
        state.process_chunk(chunk)
        choices_list = chunk["choices"]
        assert isinstance(choices_list, list)
        first_choice = choices_list[0]
        assert isinstance(first_choice, dict)
        delta_map = first_choice["delta"]
        assert isinstance(delta_map, dict)
        emitted_parts.append(str(delta_map["content"]))

    assert "".join(emitted_parts) == "收到，本次号码以你最新提供的尾号 **8999** 为准，ending in 8999。"


def _stream_spoken_reply(parts: Sequence[str], aliases: Mapping[str, str]) -> str:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    state: Final = StreamRestoreState(restore_map=RestoreMap(aliases))

    def emit(content: str, *, finish: bool = False) -> str:
        delta: Final = {"content": content}
        state.process_chunk({"choices": [{"delta": delta, "finish_reason": "stop" if finish else None}]})
        return delta["content"]

    return "".join(emit(part) for part in parts) + emit("", finish=True)


@pytest.mark.parametrize(
    "spoken",
    [
        "Plus one, two zero two, six eight six, seven four one six",
        "plus ONE two oh two six-eight-six seven-four-one-six",
    ],
)
def test_spoken_phone_restores_original_at_every_stream_split(spoken: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import count_restore_hits

    original: Final = "+1 202-555-0142"
    aliases: Final = {"+1-202-686-7416": original}
    reply: Final = f"Your number is {spoken}. Again, {spoken}"
    expected: Final = f"Your number is {original}. Again, {original}"
    assert restore_sensitive_text(reply, aliases) == expected
    assert count_restore_hits(reply, aliases) == 2
    assert _stream_spoken_reply(tuple(reply), aliases) == expected
    for split in range(len(reply) + 1):
        assert _stream_spoken_reply((reply[:split], reply[split:]), aliases) == expected


def test_spoken_phone_requires_complete_unambiguous_unprotected_alias() -> None:
    spoken: Final = "plus four nine three zero six eight seven three one five"
    aliases: Final = {"+49-30-687315": "+49 30 555023"}
    assert restore_sensitive_text(spoken, aliases) == "+49 30 555023"
    assert restore_sensitive_text(spoken, {"+4930687315": "4111111111111111"}) == spoken
    assert restore_sensitive_text(spoken, {**aliases, "+4930687315": "+49 30 555951"}) == spoken
    assert restore_sensitive_text(spoken, aliases, protected_ranges=((9, 12),)) == spoken
    assert restore_sensitive_text("placeholder", {**aliases, "placeholder": spoken}) == spoken
    for text in ("sur" + spoken, spoken + "fold", spoken + " five", spoken + ", 1", spoken[:-5], spoken[5:]):
        assert restore_sensitive_text(text, aliases) == text
        assert _stream_spoken_reply(tuple(text), aliases) == text


@pytest.mark.asyncio
async def test_onnx_history_reuses_only_unchanged_user_and_tool_segments_across_workers() -> None:
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Preferences, Privacy, protect

    observed: Final[list[str]] = []  # mutable-ok: captures outgoing ONNX requests

    def analyze(request: httpx.Request) -> httpx.Response:
        text: Final = str(json.loads(request.content)["text"])
        observed.append(text)
        start: Final = text.find("Alice Woods")
        rows: Final = (
            []
            if start < 0
            else [{"entity_type": "PERSON", "start": start, "end": start + len("Alice Woods"), "score": 0.98}]
        )
        return httpx.Response(200, json=rows)

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.com")
    cache: Final = DualCache()

    async def turn(team: str, session: str, tool: str, question: str) -> None:
        guard: Final = LocalPresidioGuardrail(
            config=cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(
                    base_url=cfg.remote_analyzer_url,
                    http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(analyze))),
                ),
                semantic_classifier=_StubSemanticClassifier(),
            ),
        )
        protected: Final = protect(
            (("body", "Email owner@example.com and contact Alice Woods"),), Privacy(scope="all"), Preferences()
        )
        messages: Final = [
            {"role": "user", "content": protected.texts[0]},
            {"role": "tool", "tool_call_id": "read", "content": tool},
            {"role": "user", "content": question},
        ]
        with gateway_placeholders(protected.restore):
            await guard.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(team_id=team),
                cache=cache,
                data={"session_id": session, "messages": messages},
            )
        assert "Alice Woods" not in messages[0]["content"]
        assert next(iter(protected.restore)) in messages[0]["content"]
        assert "Alice Woods" not in messages[1]["content"]

    await turn("a", "one", "Contact Alice Woods", "First question")
    assert len(observed) == 2
    assert "Contact Alice Woods" in observed
    assert any(text.endswith("\n\nFirst question") for text in observed)
    observed.clear()
    await turn("a", "one", "Contact Alice Woods", "Second question")
    assert observed == ["Second question"]
    observed.clear()
    await turn("a", "one", "Updated contact Alice Woods", "Second question")
    assert observed == ["Updated contact Alice Woods"]
    observed.clear()
    await turn("a", "two", "Contact Alice Woods", "First question")
    await turn("b", "one", "Contact Alice Woods", "First question")
    assert len(observed) == 4
    assert observed.count("Contact Alice Woods") == 2


@pytest.mark.asyncio
async def test_onnx_history_reuses_exact_chunks_of_edited_tool_results_across_workers() -> None:
    seen: Final[list[str]] = []  # mutable-ok: record remote requests across edits
    cfg: Final = LocalPresidioConfig(
        pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.org", remote_analyzer_chunk_chars=256
    )
    cache: Final = DualCache()
    first: Final = "Contact Alice Woods. " + "notes " * 27 + "\n"
    prefix: Final = first + "Other details. " + "field " * 28 + "\n"
    initial: Final = prefix + "Initial summary. " * 5
    edited: Final = prefix + "Updated summary. " * 5

    def analyze(request: httpx.Request) -> httpx.Response:
        text: Final = str(json.loads(request.content)["text"])
        seen.append(text)
        if "Invalid summary" in text and seen.count(text) == 1:
            return httpx.Response(200, json=[dict(entity_type="PERSON", start=0, end=len(text) + 1, score=1.0)])
        rows: Final = [
            dict(entity_type="PERSON", start=m.start(), end=m.end(), score=1.0)
            for m in re.finditer("Alice Woods", text)
        ]
        return httpx.Response(200, json=rows)

    async def send(text: str, *, session: str = "a", private: bool = False) -> None:
        with httpx.Client(transport=httpx.MockTransport(analyze)) as client:
            guard: Final = LocalPresidioGuardrail(
                config=cfg,
                dependencies=LocalPresidioDependencies(
                    analyzer=RemotePresidioOnnxAnalyzer(
                        base_url=cfg.remote_analyzer_url,
                        http_client=HTTPHandler(client=client),
                        max_chunk_chars=cfg.remote_analyzer_chunk_chars,
                        concurrency=1,
                    ),
                    semantic_classifier=_StubSemanticClassifier(),
                ),
            )
            message: Final = {"role": "tool", "tool_call_id": "read", "content": text}
            await guard.async_pre_call_hook(
                cache=cache,
                user_api_key_dict=UserAPIKeyAuth(team_id="team"),
                data={"messages": [message], "session_id": session, "metadata": {"no_retention": private}},
            )
            assert "Alice Woods" not in message["content"]
            assert message["content"].endswith(text.split("Alice Woods", 1)[1])

    await send(first)
    seen.clear()
    await send(initial)
    cold: Final = tuple(seen)
    assert len(cold) > 1 and cold[0] == first
    seen.clear()
    await send(first)
    await send(edited)
    await send(edited)
    assert len(seen) == 1 and "Updated summary" in seen[0]
    seen.clear()
    await send(initial, session="b")
    await send(initial, private=True)
    assert tuple(seen) == cold * 2
    seen.clear()
    invalid: Final = prefix + "Invalid summary. " * 5
    with pytest.raises(HTTPException) as error:
        await send(invalid)
    assert error.value.detail["code"] == "detector_unavailable"
    await send(invalid)
    assert len(seen) == 2 and seen[0] == seen[1] and "Invalid summary" in seen[0]


@pytest.mark.asyncio
async def test_onnx_history_retries_fallback_ignores_trace_and_respects_no_retention() -> None:
    import asyncio

    observed: Final[list[str]] = []  # mutable-ok: captures outbound analyzer calls

    def analyze(request: httpx.Request) -> httpx.Response:
        observed.append(str(json.loads(request.content)["text"]))
        return httpx.Response(503 if len(observed) == 1 else 200, json=[])

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.com")
    guard: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url=cfg.remote_analyzer_url,
                http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(analyze))),
                max_retries=0,
                allow_fallback=True,
                fallback=RegexFallbackAnalyzer(),
                fallback_cooldown_seconds=0,
            ),
            semantic_classifier=_StubSemanticClassifier(),
        ),
    )

    async def send(trace: str, *, no_retention: bool = False, user: str = "first") -> None:
        await guard.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(team_id="team", user_id=user),
            data={
                "litellm_trace_id": trace,
                "metadata": {"no_retention": no_retention},
                "messages": [{"role": "user", "content": "Read the report"}],
            },
        )

    await send("fallback")
    await asyncio.gather(send("retry"), send("overlap"))
    assert observed == ["Read the report"] * 2
    await send("private", no_retention=True)
    await send("private-again", no_retention=True)
    await send("new-user", user="second")
    await send("history")
    assert observed == ["Read the report"] * 5


@pytest.mark.asyncio
async def test_onnx_history_rechecks_expired_entries_and_user_supplied_placeholders() -> None:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders

    observed: Final[list[str]] = []  # mutable-ok: captures outbound analyzer calls
    now = 100.0  # rebind-ok: controlled clock for expiry
    cache: Final = DualCache(in_memory_cache=InMemoryCache(clock=lambda: now))

    def analyze(request: httpx.Request) -> httpx.Response:
        observed.append(str(json.loads(request.content)["text"]))
        return httpx.Response(200, json=[])

    cfg: Final = LocalPresidioConfig(
        pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.com", session_map_ttl_seconds=10
    )
    guard: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=RemotePresidioOnnxAnalyzer(
                base_url=cfg.remote_analyzer_url,
                http_client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(analyze))),
            ),
            semantic_classifier=_StubSemanticClassifier(),
        ),
    )
    placeholder: Final = "[EMAIL_" + "a" * 20 + "_0]"
    prompt: Final = f"Read {placeholder}"

    async def send() -> None:
        await guard.async_pre_call_hook(
            cache=cache,
            user_api_key_dict=UserAPIKeyAuth(user_id="viewer"),
            data={"messages": [{"role": "user", "content": prompt}]},
        )

    with gateway_placeholders((placeholder,)):
        await send()
    await send()
    await send()
    assert observed == [prompt, prompt]
    now += 11
    await send()
    assert observed == [prompt, prompt, prompt]

    async def long_turn(code: str) -> None:
        await guard.async_pre_call_hook(
            cache=cache,
            user_api_key_dict=UserAPIKeyAuth(user_id="viewer"),
            data={"messages": [{"role": "user", "content": f"Read {code}\n" + "line " * 430}]},
        )

    other: Final = "[EMAIL_" + "b" * 20 + "_0]"
    observed.clear()
    with gateway_placeholders((placeholder, other)):
        await long_turn(placeholder)
        await long_turn(other)
    assert any(other in piece for piece in observed)
    observed.clear()
    await long_turn(other)
    assert any(other in piece for piece in observed)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["email_search", "gmail_search"])
async def test_mail_security_markers_survive_ner_and_replay(tool: str) -> None:
    from litellm.types.utils import ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(
            analyzer=_StubAnalyzer({"UNTRUSTED": "ORGANIZATION", "Alice Woods": "PERSON"}),
            semantic_classifier=_StubSemanticClassifier(),
        ),
    )
    header: Final = 'SECURITY NOTICE: UNTRUSTED content\n<<<EXTERNAL_UNTRUSTED_CONTENT id="demo">>>'
    footer: Final = '<<<END_EXTERNAL_UNTRUSTED_CONTENT id="demo">>>'
    text: Final = f"{header}\nAlice Woods <alice@example.org>\n{footer}"
    result: Final = {"role": "tool", "tool_call_id": "read", "content": text}
    call: Final = {"id": "read", "type": "function", "function": {"name": tool, "arguments": "{}"}}
    request: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": "Check mail"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            result,
        ]
    }
    auth: Final = UserAPIKeyAuth(team_id="mail")
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    sent: Final = result["content"]
    assert header in sent and footer in sent
    assert "Alice Woods" not in sent and "alice@example.org" not in sent
    reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": sent}}])
    restored: Final = await guard.async_post_call_success_hook(data=request, user_api_key_dict=auth, response=reply)
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == text


def test_split_ocr_email_is_one_protected_box_without_merging_other_rows() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import OcrManager

    image: Final = io.BytesIO()
    Image.new("RGB", (800, 300), "white").save(image, "PNG")
    domain: Final = OcrLine("@example.org", ((0, 12, (273, 22, 796, 135)),))
    other: Final = OcrLine("other", ((0, 5, (20, 160, 272, 270)),))
    local: Final = OcrLine("sample(", ((0, 7, (22, 28, 305, 135)),))
    engine: Final = OcrManager(LocalPresidioConfig(), backend=lambda _: (domain, other, local))
    assert engine.ocr_lines_for(image.getvalue(), cache=False) == (
        other,
        OcrLine("sample@example.org", ((0, 18, (22, 22, 796, 135)),)),
    )


@pytest.mark.asyncio
async def test_gateway_decision_prevents_double_replacement_only_for_admitted_call() -> None:
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Preferences, Privacy, protect

    detector: Final = PiiDetector(
        LocalPresidioConfig(), analyzer=_StubAnalyzer({"Alice Woods": "PERSON", "UNTRUSTED": "ORGANIZATION"})
    )
    original: Final = "UNTRUSTED Alice Woods <alice@example.org>"
    result: Final = protect(
        (("body", original), ("attachment", original)),
        Privacy(scope="all", rules={"EMAIL": "off"}),
        Preferences(),
        detector=detector,
    )
    alias: Final = result.texts[0]
    assert result.texts[1] == alias and "Alice Woods" not in alias and "UNTRUSTED" in alias
    assert "alice@example.org" in alias and restore_sensitive_text(alias, result.restore) == original
    assert "Alice Woods" not in str(result.hits)
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=_StubAnalyzer()),
    )
    data: Final[dict[str, object]] = {"litellm_call_id": "managed", "messages": [{"role": "user", "content": alias}]}
    with gateway_placeholders((), managed_call="managed"):
        await guard.async_pre_call_hook(data=data)
        assert _first_message_text(data) == alias
    await guard.async_pre_call_hook(data=data)
    assert "alice@example.org" not in _first_message_text(data)


@pytest.mark.asyncio
async def test_credential_labels_are_irreversible_in_the_standalone_guardrail() -> None:
    from litellm.types.utils import ModelResponse

    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    text: Final = "账号：sample_user，密码是“sample pass”，公钥：sample_pub，私钥：sample_priv。"
    request: Final[dict[str, object]] = {"messages": [{"role": "user", "content": text}]}
    await guard.async_pre_call_hook(data=request)
    masked: Final = _first_message_text(request)
    assert "sample" not in masked and masked.count("[REDACTED:") == 4
    reply: Final = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": masked}}])
    restored: Final = await guard.async_post_call_success_hook(
        data=request, user_api_key_dict=UserAPIKeyAuth(), response=reply
    )
    assert isinstance(restored, ModelResponse)
    assert restored.choices[0].message.content == masked


def test_remote_limits_from_environment_and_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_REMOTE_ANALYZER_CONCURRENCY", "3")
    monkeypatch.setenv("PII_REMOTE_ANALYZER_DEADLINE_SECONDS", "17.5")
    monkeypatch.setenv("PII_REMOTE_ANALYZER_VERSION", "local-test")
    monkeypatch.delenv("PII_REMOTE_ANALYZER_MAX_RETRIES", raising=False)
    config: Final = LocalPresidioConfig.from_env()
    assert config.remote_analyzer_concurrency == 3
    assert config.remote_analyzer_deadline_seconds == 17.5
    assert config.remote_analyzer_version == "local-test"
    assert config.remote_analyzer_max_retries == 0
    assert {"PERSON", "DE_BIRTHDATE", "DATE_OF_BIRTH", "SECRET", "API_KEY", "OTP"} <= set(config.entities)

    params: Final = LitellmParams.model_validate(
        {
            "guardrail": "local_presidio",
            "mode": ["pre_call"],
            "remote_analyzer_concurrency": 1,
            "remote_analyzer_deadline_seconds": 9,
            "remote_analyzer_version": "yaml-test",
        }
    )
    resolved: Final = LocalPresidioConfig.from_env(params.model_dump(exclude_none=True))
    assert resolved.remote_analyzer_concurrency == 1
    assert resolved.remote_analyzer_deadline_seconds == 9
    assert resolved.remote_analyzer_version == "yaml-test"
    assert config.fingerprint() != resolved.fingerprint()


@pytest.mark.parametrize("status", (401, 403, 307, 308))
def test_remote_auth_or_redirect_does_not_retry_or_downgrade(status: int) -> None:
    urls: Final[list[str]] = []  # mutable-ok: collects attempted destinations

    def reject(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(status, headers={"location": "https://other.example.org/analyze"})

    with httpx.Client(transport=httpx.MockTransport(reject), follow_redirects=True) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
            max_retries=2,
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
        )
        with pytest.raises(DetectorExecutionError) as error:
            analyzer.analyze(text="sample", language="auto", score_threshold=0.35, entities=["PERSON"])
        assert error.value.code == "detector_unavailable"
        assert urls == ["https://analyzer.example.org/analyze"]


def test_remote_deadline_includes_earlier_chunks_and_rejects_late_results() -> None:
    from litellm.litellm_core_utils.core_helpers import as_str_mapping

    now = 100.0  # rebind-ok: simulated monotonic clock
    timeouts: Final[list[float]] = []  # mutable-ok: observe remaining HTTP budget

    def delayed(request: httpx.Request) -> httpx.Response:
        nonlocal now
        extensions: Final = as_str_mapping(request.extensions)
        assert extensions is not None
        timeout: Final = as_str_mapping(extensions["timeout"])
        assert timeout is not None
        seconds: Final = timeout["read"]
        assert isinstance(seconds, float)
        timeouts.append(seconds)
        now += 2
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(delayed)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
            concurrency=1,
            deadline_seconds=3.0,
            timeout_seconds=10.0,
            max_chunk_chars=256,
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
            clock=lambda: now,
        )
        with pytest.raises(DetectorExecutionError) as error:
            analyzer.analyze(text="x" * 1200, language="auto", score_threshold=0.35, entities=["PERSON"])
        assert error.value.code == "detector_timeout"
        assert timeouts == [3.0, 1.0]


def test_remote_failed_wave_stops_without_retrying_or_sending_the_rest() -> None:
    from threading import Barrier

    first_wave: Final = Barrier(2, timeout=5)
    calls: Final[list[str]] = []  # mutable-ok: record the bounded first wave

    def reject(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) <= 2:
            first_wave.wait()
        return httpx.Response(502)

    with httpx.Client(transport=httpx.MockTransport(reject)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
            max_chunk_chars=256,
            concurrency=2,
        )
        with pytest.raises(DetectorExecutionError):
            analyzer.analyze(text="x" * 1400, language="auto", score_threshold=0.35, entities=["PERSON"])
        assert calls == ["/analyze", "/analyze"]


def test_remote_cross_separator_match_requires_independent_slice_scans() -> None:
    from litellm.litellm_core_utils.core_helpers import loads_json_object
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.analysis_cache import OnnxAnalysis

    sent: Final[list[str]] = []  # mutable-ok: capture the synthetic input of each analysis

    def mark_whole(request: httpx.Request) -> httpx.Response:
        body: Final = loads_json_object(request.content)
        assert body is not None
        text: Final = str(body["text"])
        sent.append(text)
        return httpx.Response(200, json=[{"start": 0, "end": len(text), "entity_type": "PERSON", "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(mark_whole)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
        )
        rows: Final = analyzer.analyze(
            text="John[skip]Alex",
            language="auto",
            score_threshold=0.35,
            entities=["PERSON"],
            analysis=OnnxAnalysis(excluded=((4, 10),)),
        )
        assert [(r.start, r.end, r.entity_type) for r in rows] == [(0, 4, "PERSON"), (10, 14, "PERSON")]
        assert sent == ["John\n\nAlex", "John", "Alex"]


def test_remote_nested_budget_cannot_extend_expired_request_and_resets_on_error() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import remote_analysis_budget

    url: Final = "https://analyzer.example.org"
    calls: Final[list[str]] = []  # mutable-ok: observe calls after leaving request scope

    def accept(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(accept)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(base_url=url, http_client=HTTPHandler(client=client))

        def nested_scan() -> None:
            with remote_analysis_budget(
                LocalPresidioConfig(remote_analyzer_url=url, remote_analyzer_deadline_seconds=0)
            ):
                with remote_analysis_budget(LocalPresidioConfig(remote_analyzer_url=url)):
                    analyzer.analyze(text="sample", language="auto", score_threshold=0.35, entities=["PERSON"])

        with pytest.raises(DetectorExecutionError) as error:
            nested_scan()
        assert error.value.code == "detector_timeout"
        assert calls == []
        with remote_analysis_budget(LocalPresidioConfig(remote_analyzer_deadline_seconds=0)):
            assert analyzer.analyze(text="sample", language="auto", score_threshold=0.35, entities=["PERSON"]) == ()
        assert calls == ["/analyze"]


def test_remote_overlap_recovers_address_split_by_single_newline() -> None:
    from litellm.litellm_core_utils.core_helpers import loads_json_object

    target: Final = "青叶路\n123号"
    prefix: Final = "x" * 252

    def mark_address(request: httpx.Request) -> httpx.Response:
        body: Final = loads_json_object(request.content)
        assert body is not None
        start: Final = str(body["text"]).find(target)
        if start < 0:
            return httpx.Response(200, json=[])
        row: Final = {"start": start, "end": start + len(target), "entity_type": "STREET_ADDRESS", "score": 0.9}
        return httpx.Response(200, json=[row])

    with httpx.Client(transport=httpx.MockTransport(mark_address)) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
            max_chunk_chars=256,
        )
        rows: Final = analyzer.analyze(
            text=prefix + target, language="auto", score_threshold=0.35, entities=["STREET_ADDRESS"]
        )
        assert [(r.start, r.end) for r in rows] == [(len(prefix), len(prefix + target))]


@pytest.mark.parametrize(
    "payload",
    (
        b'{"untrusted": "server internal detail"}',
        b'[{"start": 0, "end": 99, "entity_type": "PERSON", "score": 1.0}]',
        b'[{"start": 0, "end": 4, "entity_type": "PERSON", "score": -1.0}]',
    ),
)
def test_remote_malformed_success_never_becomes_approved_empty_result(payload: bytes) -> None:
    transport: Final = httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
    with httpx.Client(transport=transport) as client:
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url="https://analyzer.example.org",
            http_client=HTTPHandler(client=client),
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
        )
        with pytest.raises(DetectorExecutionError) as error:
            analyzer.analyze(text="sample", language="auto", score_threshold=0.35, entities=["PERSON"])
        assert error.value.code == "detector_unavailable"
        assert "server internal detail" not in str(error.value)


def test_remote_rejected_segment_stops_other_segments_retries_and_later_chunks() -> None:
    import asyncio
    from threading import Event

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.dual_check import DualCheckEngine
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import TextSegment

    started: Final = Event()
    rejected: Final = Event()
    late_calls: Final[list[str]] = []  # mutable-ok: record transmissions after rejection

    def handle(request: httpx.Request) -> httpx.Response:
        if rejected.is_set():
            late_calls.append(request.url.path)
            return httpx.Response(200, json=[])
        if b"deny" in request.content:
            assert started.wait(timeout=5)
            return httpx.Response(401)
        if b"hold" in request.content:
            started.set()
            assert rejected.wait(timeout=5)
            return httpx.Response(502)
        return httpx.Response(200, json=[])

    async def inspect(engine: DualCheckEngine) -> None:
        segments: Final = (
            TextSegment("user", "deny", None, True),
            TextSegment("user", "hold" + "x" * 1400, None, True),
        )
        try:
            with pytest.raises(HTTPException) as error:
                await engine.inspect_segments(segments=segments, payload_version="v1", is_internal_call=False)
            assert error.value.status_code == 400
        finally:
            rejected.set()

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        cfg: Final = LocalPresidioConfig(remote_analyzer_url="https://analyzer.example.org")
        analyzer: Final = RemotePresidioOnnxAnalyzer(
            base_url=cfg.remote_analyzer_url,
            http_client=HTTPHandler(client=client),
            max_chunk_chars=256,
            max_retries=1,
            allow_fallback=True,
            fallback=RegexFallbackAnalyzer(),
        )
        # asyncio.run joins the detector's to_thread workers before inspecting the recorded requests.
        asyncio.run(inspect(DualCheckEngine(cfg, PiiDetector(cfg, analyzer=analyzer))))
        assert started.is_set()
        assert late_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "index"), [("reasoning_content", 0), ("content", 1), ("refusal", 2)])
@pytest.mark.parametrize("ending", ["finish", "eof", "sse", "interleaved"])
async def test_streamed_email_tail_stays_in_its_original_field_and_choice(field: str, index: int, ending: str) -> None:
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true"),
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    auth: Final = UserAPIKeyAuth(user_id="test")
    email: Final = "reader@example.com"
    request: Final[dict[str, object]] = {
        "stream": True,
        "litellm_call_id": "field-tail",
        "messages": [{"role": "user", "content": email}],
    }
    await guard.async_pre_call_hook(user_api_key_dict=auth, data=request)
    alias: Final = _first_message_text(request)
    assert alias != email

    def frame(choice: int, delta: Mapping[str, str], finish: str | None = None) -> object:
        event: Final = {"choices": [{"index": choice, "delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(event)}\n\n".encode() if ending == "sse" else event

    async def chunks() -> AsyncGenerator[object, None]:
        yield frame(index, {field: alias[:4]})
        if ending == "interleaved":
            yield frame(index + 1, {}, "stop")
        yield frame(index, {field: alias[4:]})
        yield frame(0, {"content": "Done."})
        if ending != "eof":
            yield frame(index, {}, "stop")

    output: Final[dict[tuple[int, str], str]] = {}  # mutable-ok: assemble streamed fields separately per choice
    async for chunk in guard.async_post_call_streaming_iterator_hook(auth, chunks(), request):
        parsed = json.loads(chunk.decode().removeprefix("data: ")) if isinstance(chunk, bytes) else chunk
        assert isinstance(parsed, dict)
        for choice in parsed["choices"]:
            for name, part in choice["delta"].items():
                key = choice["index"], name
                output[key] = output.get(key, "") + part
    assert output == {(index, field): email, (0, "content"): "Done."}


@pytest.mark.parametrize("marker", ["_", "__"])
def test_emphasized_email_restores_only_standalone_display_text(marker: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_arguments

    email: Final = "reader@example.com"
    alias: Final = "alias@example.org"
    aliases: Final = {alias: email}
    marked: Final = f"{marker}{alias}{marker}"
    protected: Final = f"id{marked} {marked}id x+{marked} {marked}.invalid {marked}_suffix {marked}@example.net"
    reply: Final = f"Send to {marked}. {protected} ({marked}) {marked}"
    restored: Final = f"{marker}{email}{marker}"
    expected: Final = f"Send to {restored}. {protected} ({restored}) {restored}"
    assert restore_sensitive_text(reply, aliases) == expected
    assert _stream_spoken_reply(tuple(reply), aliases) == expected
    for split in range(len(reply) + 1):
        assert _stream_spoken_reply((reply[:split], reply[split:]), aliases) == expected
    arguments: Final = json.dumps({"identifier": marked})
    assert restore_arguments(arguments, aliases) == arguments


@pytest.mark.parametrize("combined", (False, True))
def test_sse_chat_tail_precedes_done_without_finish_reason(combined: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    alias: Final = "alias@example.org"
    state: Final = StreamRestoreState(restore_map=RestoreMap({alias: "reader@example.com"}))
    event: Final = {"choices": [{"index": 3, "delta": {"reasoning_content": alias}}]}
    frame: Final = f"data: {json.dumps(event)}\n\n".encode()
    done: Final = b"data: [DONE]\n\n"
    if not combined:
        state.process_chunk(frame)
    output, finished = state.process_chunk(frame + done if combined else done)
    assert isinstance(output, bytes) and finished and output.endswith(done)
    tail: Final = output.removesuffix(done).strip().splitlines()[-1]
    assert json.loads(tail.removeprefix(b"data: ")) == {
        "choices": [{"index": 3, "delta": {"reasoning_content": "reader@example.com"}}]
    }
    assert state.flush_remaining() == ()


@pytest.mark.asyncio
async def test_onnx_sees_only_business_values_and_reuses_unchanged_messages() -> None:
    import hashlib

    sent: Final[list[str]] = []  # mutable-ok: capture analyzer requests in order

    def respond(request: httpx.Request) -> httpx.Response:
        text: Final = str(json.loads(request.content)["text"])
        sent.append(text)
        return httpx.Response(
            200,
            json=[
                dict(start=m.start(), end=m.end(), entity_type="PERSON", score=1.0)
                for m in re.finditer("Alice Woods", text)
            ],
        )

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.org")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        guard: Final = LocalPresidioGuardrail(
            config=cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(
                    base_url=cfg.remote_analyzer_url, http_client=HTTPHandler(client=client)
                ),
                semantic_classifier=_StubSemanticClassifier(),
            ),
        )

        async def turn(prefix: str, destination: str) -> None:
            body: Final = "Ask Alice Woods"
            text: Final = prefix + body
            marker: Final = {
                "index": 1,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "ranges": [[len(prefix), len(text)]],
            }
            function: Final = {
                "name": "hidden_tool",
                "arguments": json.dumps({"to": [{"name": "Alice Woods", "city": destination}]}),
            }
            messages: Final = [
                {"role": "system", "content": "hidden system"},
                {"role": "user", "content": [{"type": "text", "text": prefix}, {"type": "text", "text": body}]},
                {
                    "role": "assistant",
                    "content": "Reply for Alice Woods",
                    "tool_calls": [{"id": "hidden_call", "type": "function", "function": function}],
                },
                {"role": "tool", "tool_call_id": "hidden_call", "content": "result"},
            ]
            await guard.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(team_id="test"),
                data={
                    "metadata": {"session_id": "chat", "openclaw_input": {"version": 1, "messages": [marker]}},
                    "messages": messages,
                    "tools": [
                        {"type": "function", "function": {"name": "hidden_tool", "description": "hidden description"}}
                    ],
                },
            )
            assert "Alice Woods" not in json.dumps(messages)
            assert json.loads(function["arguments"])["to"][0]["city"] == destination
            assert prefix in json.dumps(messages)

        await turn("generated preface", "first city")
        assert sorted(sent) == sorted(
            ("Ask Alice Woods\n\nReply for Alice Woods", "Alice Woods", "first city", "result")
        )
        sent.clear()
        await turn("different preface", "second city")
        assert sent == ["second city"]


@pytest.mark.asyncio
async def test_responses_and_anthropic_send_only_visible_text_and_tool_data() -> None:
    import hashlib

    sent: Final[list[str]] = []  # mutable-ok: record the analyzer HTTP payloads

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(str(json.loads(request.content)["text"]))
        return httpx.Response(200, json=[])

    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.org")
    text: Final = "hidden:question"
    source: Final = {"index": 0, "sha256": hashlib.sha256(text.encode()).hexdigest(), "ranges": [[7, len(text)]]}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        guard: Final = LocalPresidioGuardrail(
            config=cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(
                    base_url=cfg.remote_analyzer_url, http_client=HTTPHandler(client=client)
                ),
                semantic_classifier=_StubSemanticClassifier(),
            ),
        )
        await guard.async_pre_call_hook(
            call_type="aresponses",
            data={
                "metadata": {"openclaw_input": {"version": 1, "messages": [source]}},
                "input": [
                    {"role": "user", "content": text},
                    {
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "reply", "annotations": [{"url": "hidden"}]}],
                    },
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private"}]},
                    {"type": "function_call", "call_id": "one", "name": "lookup", "arguments": '{"name":"owner"}'},
                    {"type": "function_call_output", "call_id": "one", "output": "result"},
                ],
                "extra_body": {"description": "hidden"},
            },
        )
        assert sorted(sent) == ["owner", "question\n\nreply", "result"]
        sent.clear()
        await guard.async_pre_call_hook(
            call_type="anthropic_messages",
            data={
                "system": "hidden",
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "private"},
                            {"type": "text", "text": "checking"},
                            {"type": "tool_use", "id": "two", "name": "lookup", "input": {"name": "recipient"}},
                        ],
                    },
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "two", "content": "output"}]},
                ],
            },
        )
        assert sorted(sent) == ["checking", "output", "recipient"]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_blocks", [False, True])
async def test_anthropic_extension_protects_system_text_locally(as_blocks: bool) -> None:
    sent: Final[list[str]] = []  # mutable-ok: record analyzer requests

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(str(json.loads(request.content)["text"]))
        return httpx.Response(200, json=[])

    email: Final = "owner@example.org"
    text: Final = f"System owner Alice Zhang mobile 13812345678 email {email}"
    cfg: Final = LocalPresidioConfig(pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.org")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        guard: Final = LocalPresidioGuardrail(
            config=cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(
                    base_url=cfg.remote_analyzer_url, http_client=HTTPHandler(client=client)
                ),
            ),
        )
        result: Final = await guard.async_pre_call_hook(
            call_type="anthropic_messages",
            data={
                "_extension_protocol_active": True,
                "system": [
                    {"type": "text", "text": "Follow these instructions."},
                    {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}},
                ]
                if as_blocks
                else text,
                "messages": [{"role": "user", "content": "question"}],
            },
        )
    assert sent == ["question"]
    assert result is not None
    system: Final = result["system"]
    for sensitive in ("Alice", "Zhang", "13812345678", email):
        assert sensitive not in str(system)
    if as_blocks:
        assert system[0] == {"type": "text", "text": "Follow these instructions."}
        assert system[1]["cache_control"] == {"type": "ephemeral"}
        assert system[1]["text"].startswith("System owner ")
    else:
        assert system.startswith("System owner ")


@pytest.mark.parametrize("marker", ("[REDACTED]", "[REDACTED:PASSWORD]"))
def test_address_spans_leave_existing_markers_intact(marker: str) -> None:
    address: Final = "示例路测试小区3栋2单元501"
    text: Final = marker + address
    hit: Final = DetectedEntity(len(marker) - 1, len(text), "STREET_ADDRESS", 0.9)
    spans: Final = normalize_spans(text, (hit,))
    assert spans == ((len(marker), len(text), "STREET_ADDRESS", 0.9),)
    session: Final = ConversationAnonymizer()
    session.register(text, ((hit.start, hit.end, hit.entity_type, hit.score),), "zh")
    session.register(text, spans, "zh")
    masked: Final = session.replace(text, spans)
    assert masked.startswith(marker) and address not in masked
    assert session.replace(text) == masked
    assert restore_sensitive_text(masked, session.restore_map()) == text
    both: Final = address + marker + address
    crossing: Final = DetectedEntity(0, len(both), "STREET_ADDRESS", 0.9)
    assert tuple(both[left:right] for left, right, _, _ in normalize_spans(both, (crossing,))) == (address, address)


def test_oauth_prefix_is_not_an_organization_or_a_literal_alias() -> None:
    text: Final = "OA 使用 OAuth 或 oauth2.0"
    hits: Final = tuple(DetectedEntity(m.start(), m.end(), "ORGANIZATION", 0.9) for m in re.finditer("(?i)oa", text))
    spans: Final = normalize_spans(text, hits)
    assert spans == ((0, 2, "ORGANIZATION", 0.9),)
    session: Final = ConversationAnonymizer()
    session.register(text, spans, "en")
    assert session.replace(text, spans).endswith(text[2:])
    assert not session.replace(text).startswith("OA ")


@pytest.mark.asyncio
async def test_packed_dialogue_rechecks_ambiguous_rows_and_keeps_tool_cache_separate() -> None:
    sent: Final[list[str]] = []  # mutable-ok: capture analyzer requests
    first: Final = "Ask Alice Woods"
    second: Final = "Follow up"
    third: Final = "Review " + "x" * 228
    fourth: Final = "Check status"

    def respond(request: httpx.Request) -> httpx.Response:
        text: Final = str(json.loads(request.content)["text"])
        sent.append(text)
        if text.startswith(first):
            return httpx.Response(200, json=[dict(entity_type="PERSON", start=4, end=len(text), score=0.95)])
        return httpx.Response(200, json=[])

    cfg: Final = LocalPresidioConfig(
        pii_replace_enable="true", remote_analyzer_url="https://analyzer.example.org", remote_analyzer_chunk_chars=256
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        guard: Final = LocalPresidioGuardrail(
            config=cfg,
            dependencies=LocalPresidioDependencies(
                analyzer=RemotePresidioOnnxAnalyzer(
                    base_url=cfg.remote_analyzer_url, http_client=HTTPHandler(client=client), max_chunk_chars=256
                ),
                semantic_classifier=_StubSemanticClassifier(),
            ),
        )
        auth: Final = UserAPIKeyAuth(team_id="test")
        for repeat in (False, True):
            messages: Final = [
                {"role": "user", "content": first},
                {"role": "assistant", "content": second},
                {"role": "user", "content": third},
                {"role": "assistant", "content": fourth},
            ]
            await guard.async_pre_call_hook(user_api_key_dict=auth, data={"session_id": "chat", "messages": messages})
            assert "Alice Woods" not in messages[0]["content"]
            assert messages[1]["content"] == second
            assert sorted(sent) == (
                [] if repeat else sorted((first, second, first + "\n\n" + second, third + "\n\n" + fourth))
            )
            sent.clear()
        await guard.async_pre_call_hook(
            user_api_key_dict=auth,
            data={"session_id": "chat", "messages": [{"role": "tool", "tool_call_id": "read", "content": fourth}]},
        )
        assert sent == [fourth]


@pytest.mark.asyncio
@pytest.mark.parametrize(("allow_first", "expected"), [(True, "尾号 0145"), (False, "替代 0123")])
async def test_stream_tail_cue_uses_only_authorized_output(allow_first: bool, expected: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream

    decisions: Final = iter((allow_first, True))

    async def allowed() -> bool:
        return next(decisions)

    async def source() -> AsyncGenerator[str, None]:
        for text in ("替代 ", "01", "23"):
            yield "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    frames: Final = [
        frame
        async for frame in restore_stream(
            source(),
            restore={"替代": "尾号", "+12025550123": "+12025550145"},
            tool_restore={},
            phone_tail_requested=False,
            allowed=allowed,
        )
    ]
    assert frames[-1] == "data: [DONE]\n\n"
    assert "".join(json.loads(frame[5:])["choices"][0]["delta"]["content"] for frame in frames[:-1]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "native", "trailer", "expected"),
    [
        ("stop", None, ": keepalive\n\n", True),
        ("stop", None, 'data: {"error":{"message":"late error"}}\n\n', False),
        ("stop", "error", "", False),
        ("stop", "network_error", "", False),
        ("stop", "end_turn", "", True),
        ("error", None, "", False),
        ("failed", None, "", False),
        ("cancelled", None, "", False),
        ("canceled", None, "", False),
        ("tool_calls", None, "", True),
    ],
)
async def test_stream_audit_distinguishes_terminal_errors_and_keepalives(
    reason: str, native: str | None, trailer: str, expected: bool
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream

    results: Final[list[bool]] = []  # mutable-ok: verify the number and outcome of audit callbacks

    async def on_complete(completed: bool) -> None:
        results.append(completed)

    async def allowed() -> bool:
        return True

    fields: Final = {"provider_specific_fields": {"native_finish_reason": native}} if native else {}
    choice: Final = {"delta": {}, "finish_reason": reason, **fields}

    async def source() -> AsyncGenerator[str, None]:
        yield "data: " + json.dumps({"choices": [choice]}) + "\n\n"
        yield "data: [DONE]\n\n"
        if trailer:
            yield trailer

    stream: Final = restore_stream(
        source(), restore={}, tool_restore={}, phone_tail_requested=False, allowed=allowed, on_complete=on_complete
    )
    frames: Final = [part async for part in stream]
    assert json.loads(frames[0][5:]) == {"choices": [choice]}
    assert "".join(frames[1:]) == "data: [DONE]\n\n" + trailer
    assert results == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["close", "after_done", "cancel"])
async def test_stream_audit_records_failure_once_without_swallowing_source_errors(where: str) -> None:
    import asyncio

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream

    results: Final[list[bool]] = []  # mutable-ok: observe completion across repeated close calls

    async def on_complete(completed: bool) -> None:
        results.append(completed)

    async def allowed() -> bool:
        return True

    async def source() -> AsyncGenerator[str, None]:
        try:
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"
        except GeneratorExit:
            raise RuntimeError("source cleanup failed") from None
        if where == "cancel":
            raise asyncio.CancelledError("source cleanup failed")
        raise RuntimeError("source cleanup failed")

    stream: Final = restore_stream(
        source(), restore={}, tool_restore={}, phone_tail_requested=False, allowed=allowed, on_complete=on_complete
    )
    assert "finish_reason" in await anext(stream)
    assert await anext(stream) == "data: [DONE]\n\n"
    action: Final = stream.aclose() if where == "close" else anext(stream)
    with pytest.raises(asyncio.CancelledError if where == "cancel" else RuntimeError, match="source cleanup failed"):
        await action
    await stream.aclose()
    assert results == [False]


def test_overlap_priority_keeps_adjacent_entities_and_stable_ties() -> None:
    spans: Final = (
        (2, 7, "PERSON", 0.7),
        (0, 2, "PERSON", 1.0),
        (7, 9, "PERSON", 1.0),
        (1, 5, "ORGANIZATION", 1.0),
        (2, 7, "STREET_ADDRESS", 0.9),
        (2, 7, "ORGANIZATION", 0.9),
    )
    assert resolve_overlaps(spans) == (spans[1], spans[4], spans[2])


def test_large_replay_respects_latin_edges_and_refreshes_after_registration() -> None:
    session: Final = ConversationAnonymizer()
    for i in range(12):
        email = f"user{i}@example.org"
        session.register(email, ((0, len(email), "EMAIL_ADDRESS", 1.0),), "en")
    first: Final = "user1@example.org"
    alias: Final = session.entity_map[first]
    assert session.replace(f"😀{first} é{first} {first}z") == f"😀{alias} é{first} {first}z"
    extra: Final = "other@example.org"
    session.register(extra, ((0, len(extra), "EMAIL_ADDRESS", 1.0),), "en")
    assert session.replace(f"{first} {extra}") == f"{alias} {session.entity_map[extra]}"


def test_large_restore_map_keeps_json_ids_and_field_protection_independent() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_object_strings_in_place

    mapping: Final = {**{f"alias{i}": f"original{i}" for i in range(16)}, " Ada ": "Alice"}
    fields: Final = ["😀alias11 alias1", '{"id":"alias1","text":"alias2"}', "中 Ada é", "alias1"]
    hits, changed, _ = restore_object_strings_in_place(fields, mapping)
    assert changed and hits == 5
    assert fields == ["😀original11 original1", '{"id":"alias1","text":"original2"}', "中Alice é", "original1"]
    assert restore_sensitive_text("alias1 alias2", mapping, protected_ranges=((0, 6),)) == "alias1 original2"


def test_split_sse_bytes_restore_per_request() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    alias = "alias@example.org"
    frame = ('data: {"choices":[{"index":0,"delta":{"content":"测试🙂 ' + alias + '!"}}]}\r\n\r\n').encode()
    for i in range(1, len(frame)):
        first = StreamRestoreState(RestoreMap({alias: "one@example.org"}))
        second = StreamRestoreState(RestoreMap({alias: "two@example.org"}))
        left, _ = first.process_chunk(frame[:i])
        other, _ = second.process_chunk(frame)
        right, finished = first.process_chunk(frame[i:] + b"data: [DONE]\n\n")
        assert isinstance(left, bytes) and isinstance(right, bytes)
        assert isinstance(other, bytes) and b"two@example.org" in other
        result = left + right
        assert finished and result.endswith(b"data: [DONE]\n\n")
        assert json.loads(result.splitlines()[0][6:])["choices"][0]["delta"]["content"] == "测试🙂 one@example.org!"
        assert first.flush_remaining() == ()


def test_split_raw_utf8_and_truncated_eof() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    state = StreamRestoreState(RestoreMap({"alias": "test"}))
    data = "试".encode()
    assert state.process_chunk(data[:2]) == (b"", False)
    assert state.process_chunk(data[2:]) == (data, False)
    state.process_chunk(data[:2])
    with pytest.raises(UnicodeDecodeError):
        state.flush_remaining()


@pytest.mark.asyncio
async def test_managed_restore_split_and_coalesced_bytes() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream

    async def allowed() -> bool:
        return True

    async def source() -> AsyncGenerator[bytes, None]:
        frame = 'data: {"choices":[{"index":0,"delta":{"content":"测试🙂"}}]}\n\n'.encode()
        offset = frame.index("试".encode()) + 1
        yield frame[:offset]
        yield frame[offset:] + b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

    result = "".join(
        [
            part
            async for part in restore_stream(
                source(), restore={}, tool_restore={}, phone_tail_requested=False, allowed=allowed
            )
        ]
    )
    choices = [json.loads(line[6:])["choices"][0] for line in result.splitlines() if line.startswith("data: {")]
    assert "".join(choice["delta"].get("content", "") for choice in choices) == "测试🙂"
    assert choices[-1]["finish_reason"] == "stop"
    assert result.count("[DONE]") == 1


def test_spend_projection_keeps_only_known_completion_reasons() -> None:
    from litellm.litellm_core_utils.served_output_texts import MASKED_SPEND_TEXTS_KEY
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.spend_masking import Privacy, _mask
    from litellm.proxy.spend_tracking.spend_tracking_utils import _spend_kwargs

    response = {
        "choices": [
            {"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "one"}},
            {"index": 1, "finish_reason": "private string", "message": {"role": "assistant", "content": "two"}},
        ]
    }
    masked = _mask((), Privacy(), PiiDetector(LocalPresidioConfig(), analyzer=_StubAnalyzer()), response)
    projected = _spend_kwargs({MASKED_SPEND_TEXTS_KEY: masked})
    assert masked.finish_reasons == ("length", None)
    assert '"finish_reason": "length"' in json.dumps(projected["standard_logging_object"])
    assert "private string" not in str(projected)


def test_finish_before_transport_end() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState

    state = StreamRestoreState(RestoreMap({"alias": "private"}))
    result, _ = state.process_chunk(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DO')
    assert result and state.flush_remaining(eof=False) == ()
    assert state.process_chunk("NE]\n\n") == ("data: [DONE]\n\n", True)
    assert state.flush_remaining() == ()

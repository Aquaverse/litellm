from __future__ import annotations

import base64
import io
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

import custom_presidio
from litellm.caching.caching import DualCache
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import redact_image_bytes
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    DetectedEntity,
    OcrLine,
    RecognizerResultProtocol,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
    PiiDetector,
    RegexFallbackAnalyzer,
    RemotePresidioOnnxAnalyzer,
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


def _first_message_text(data: Mapping[str, object]) -> str:
    messages: Final = data["messages"]
    assert isinstance(messages, list)
    first: Final = messages[0]
    assert isinstance(first, dict)
    content: Final = first["content"]
    assert isinstance(content, str)
    return content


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

    model_reply: dict[str, object] = {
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
    log_copy: dict[str, object] = {
        "choices": [{"finish_reason": "stop", "message": {"content": f"Logged {fake_person}"}}]
    }

    await guardrail.async_post_call_success_hook(req, auth, model_reply)  # pyright: ignore[reportArgumentType]  # dict response payload test
    _, restored_log = await guardrail.async_logging_hook(req, log_copy, "acompletion")

    reply_choices: Final = model_reply["choices"]
    assert isinstance(reply_choices, list)
    reply_msg: Final = reply_choices[0]["message"]
    assert reply_msg["content"] == "Drafting email for Alice Woods (alice.w@company.com)."
    assert fake_email in reply_msg["tool_calls"][0]["function"]["arguments"]

    assert isinstance(restored_log, dict)
    log_choices: Final = restored_log["choices"]
    assert isinstance(log_choices, list)
    assert log_choices[0]["message"]["content"] == "Logged Alice Woods"


@pytest.mark.asyncio
async def test_streaming_iterator_restores_split_tokens_respects_word_boundaries_and_appends_notice() -> None:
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
    assert f"Hi John Doe, compound {fake_first}ine stays untouched, phone 13800138000." in full_output
    assert "Privacy protection log" in full_output
    assert "`John Doe`" in full_output
    assert guardrail.stream_restore_map_for_request(req) == {}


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

    tenant_a: Final = UserAPIKeyAuth(team_id="tenant-a")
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
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Verify number 13800138000 against screenshot"},
                    {"type": "image_url", "image_url": {"url": b64_url}},
                ],
            }
        ]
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
async def test_remote_presidio_onnx_analyzer_auto_mixed_script_and_fallback(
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
    observed_calls: list[tuple[str, str, str]] = []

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
        fallback=RegexFallbackAnalyzer(),
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=remote_analyzer, model_replacement_provider=None),
    )
    req: dict[str, object] = {"messages": [{"role": "user", "content": prompt}]}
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
    await guardrail.async_post_call_success_hook(data=req, user_api_key_dict=UserAPIKeyAuth(), response=fake_reply)
    assert fake_reply.choices[0].message.content == prompt  # pyright: ignore[reportAttributeAccessIssue]  # StreamingChoices union

    failing_http: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="unavailable")))
    )
    fallback_analyzer: Final = RemotePresidioOnnxAnalyzer(
        base_url="http://127.0.0.1:5001",
        api_key=runtime_token,
        http_client=failing_http,
        fallback=RegexFallbackAnalyzer(),
    )
    fallback_guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(analyzer=fallback_analyzer, model_replacement_provider=None),
    )
    fallback_req: dict[str, object] = {"messages": [{"role": "user", "content": "备用手机号 13800138000"}]}
    await fallback_guardrail.async_pre_call_hook(data=fallback_req)
    fb_msgs: Final = fallback_req["messages"]
    assert isinstance(fb_msgs, list)
    fb_first: Final = fb_msgs[0]
    assert isinstance(fb_first, dict)
    assert "13800138000" not in str(fb_first["content"])

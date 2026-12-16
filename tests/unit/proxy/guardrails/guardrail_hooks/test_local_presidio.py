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

    assert req["standard_callback_dynamic_params"] == {"turn_off_message_logging": True}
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
    serialized_resp_req: Final = json.dumps(resp_req, ensure_ascii=False)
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
    serialized_anth: Final = json.dumps(anth_req, ensure_ascii=False)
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
    with pytest.raises(HTTPException) as low_exc:
        await low_conf_guardrail.async_pre_call_hook(data={"messages": [{"role": "user", "content": "Alice Woods"}]})
    assert low_exc.value.status_code == 400
    assert isinstance(low_exc.value.detail, dict)
    assert low_exc.value.detail["code"] == "low_confidence_detection"
    assert low_exc.value.detail["status"] == "paused"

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
            analyzer=_ScoredAnalyzer((DetectedEntity(start=8, end=19, entity_type="PERSON", score=0.45),)),
            semantic_classifier=_StubSemanticClassifier(),
            model_replacement_provider=None,
        ),
    )
    with pytest.raises(HTTPException) as rule_low_exc:
        await standalone_low_g.async_pre_call_hook(
            data={"messages": [{"role": "user", "content": "Contact Alice Woods"}]}
        )
    assert rule_low_exc.value.status_code == 400
    assert isinstance(rule_low_exc.value.detail, dict)
    assert rule_low_exc.value.detail["code"] == "low_confidence_detection"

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

    api_key_dummy: Final = "-".join(("unit", "router", "key"))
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

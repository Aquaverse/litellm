from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import pytest
from fastapi import HTTPException
from PIL import Image

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    OcrLine,
    RecognizerResultProtocol,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import StreamRestoreState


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
        found: Final[list[RecognizerResultProtocol]] = list(  # mutable-ok: appends synthetic NER hits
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
            cursor = 0  # rebind-ok: searches next occurrence of phrase in text
            while (pos := text.find(phrase, cursor)) >= 0:
                found.append(_StubResult(pos, pos + len(phrase), entity_type, 0.96))
                cursor = pos + len(phrase)
        return tuple(found)


class _RoutingOcrBackend:
    def __init__(self, *, leak_on_rescan: bool = False, blank_scan: bool = False) -> None:
        self._leak_on_rescan: Final = leak_on_rescan
        self._blank_scan: Final = blank_scan
        self.calls: Final[list[tuple[int, int]]] = []  # mutable-ok: records OCR invocations

    def __call__(self, image: Image.Image) -> Sequence[OcrLine]:
        self.calls.append(image.size)
        if self._blank_scan:
            return ()
        if image.size[0] <= 300:
            return (
                OcrLine(
                    "Signed Alice Vance",
                    (
                        (0, 6, (10.0, 20.0, 75.0, 45.0)),
                        (7, 18, (80.0, 20.0, 190.0, 45.0)),
                    ),
                ),
            )
        if self._leak_on_rescan:
            return (OcrLine("Rescanned residual Alice Vance", ((0, 30, (10.0, 10.0, 250.0, 35.0)),)),)
        return (OcrLine("Sanitized document page", ((0, 23, (10.0, 10.0, 200.0, 35.0)),)),)


def _assemble_pdf(objects: Sequence[tuple[int, bytes]], *, extra_trailer: bytes = b"") -> bytes:
    out: Final = bytearray(b"%PDF-1.4\n")
    offsets: Final[dict[int, int]] = {}  # mutable-ok: xref byte offsets
    for obj_id, body in objects:
        offsets[obj_id] = len(out)
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos: Final = len(out)
    max_id: Final = max(obj_id for obj_id, _ in objects)
    out.extend(f"xref\n0 {max_id + 1}\n0000000000 65535 f \n".encode("ascii"))
    for idx in range(1, max_id + 1):
        out.extend(f"{offsets.get(idx, 0):010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {max_id + 1} /Root 1 0 R {extra_trailer.decode('ascii')}>>\n".encode("ascii"))
    out.extend(f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def _build_multilayer_synthetic_pdf(
    *,
    encrypted: bool = False,
    embedded_file: bool = False,
    javascript: bool = False,
    page_count: int = 2,
    include_xobject_image: bool = True,
) -> bytes:
    xmp_stream: Final = (
        b"<?xpacket begin=''?><x:xmpmeta><rdf:Description>"
        b"<dc:creator>Alice Vance</dc:creator>"
        b"</rdf:Description></x:xmpmeta>"
    )
    info_body: Final = b"<< /Author (Alice Vance) /Title (Private Brief Alice Vance) >>"
    p1_stream: Final = (
        b"BT /F1 12 Tf 72 720 Td "
        b"(Client Alice Vance email alice@example.com on 2026-04-12 amount $15000) Tj "
        b"3 Tr (Hidden note Alice Vance mobile +491701234567) Tj ET"
    )
    rgb_pixels: Final = bytes([240, 240, 240] * (200 * 80))
    page_refs: Final = " ".join(f"{3 + i} 0 R" for i in range(page_count))
    catalog_extra: Final = b"/Names << /EmbeddedFiles << /Names [(secret.txt) 99 0 R] >> >> " if embedded_file else b""
    js_action: Final = b"/OpenAction << /S /JavaScript /JS (app.alert('x')) >> " if javascript else b""
    objs: Final[list[tuple[int, bytes]]] = [  # mutable-ok: builds multi-object PDF fixture
        (1, b"<< /Type /Catalog /Pages 2 0 R /Metadata 9 0 R " + catalog_extra + js_action + b">>"),
        (2, f"<< /Type /Pages /Kids [{page_refs}] /Count {page_count} >>".encode("ascii")),
    ]
    next_id = 3 + page_count
    annot_id: Final = next_id
    p1_c_id: Final = next_id + 1
    img_id: Final = next_id + 2
    p2_c_id: Final = next_id + 3
    info_id: Final = next_id + 4

    for idx in range(page_count):
        obj_id = 3 + idx
        if idx == 0:
            objs.append(
                (
                    obj_id,
                    f"<< /Type /Page /Parent 2 0 R /Annots [{annot_id} 0 R] /Contents {p1_c_id} 0 R >>".encode("ascii"),
                )
            )
        elif idx == 1 and include_xobject_image:
            objs.append(
                (
                    obj_id,
                    f"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im0 {img_id} 0 R >> >> "
                    f"/Contents {p2_c_id} 0 R >>".encode("ascii"),
                )
            )
        else:
            objs.append(
                (
                    obj_id,
                    f"<< /Type /Page /Parent 2 0 R /Contents {p2_c_id} 0 R >>".encode("ascii"),
                )
            )

    objs.append((annot_id, b"<< /Type /Annot /Subtype /Text /Contents (Annotation Alice Vance) >>"))
    objs.append((p1_c_id, f"<< /Length {len(p1_stream)} >>\nstream\n".encode("ascii") + p1_stream + b"\nendstream"))
    if include_xobject_image:
        objs.append(
            (
                img_id,
                f"<< /Type /XObject /Subtype /Image /Width 200 /Height 80 /ColorSpace /DeviceRGB "
                f"/BitsPerComponent 8 /Length {len(rgb_pixels)} >>\nstream\n".encode("ascii")
                + rgb_pixels
                + b"\nendstream",
            )
        )
        draw_op = b"q 200 0 0 80 0 0 cm /Im0 Do Q"
        objs.append((p2_c_id, f"<< /Length {len(draw_op)} >>\nstream\n".encode("ascii") + draw_op + b"\nendstream"))
    else:
        plain_p2 = b"BT (Plain page two Alice Vance) Tj ET"
        objs.append((p2_c_id, f"<< /Length {len(plain_p2)} >>\nstream\n".encode("ascii") + plain_p2 + b"\nendstream"))
    objs.append(
        (
            9,
            f"<< /Type /Metadata /Subtype /XML /Length {len(xmp_stream)} >>\nstream\n".encode("ascii")
            + xmp_stream
            + b"\nendstream",
        )
    )
    objs.append((info_id, info_body))
    if encrypted:
        objs.append((info_id + 1, b"<< /Filter /Standard /V 2 /R 3 >>"))
        return _assemble_pdf(objs, extra_trailer=f"/Info {info_id} 0 R /Encrypt {info_id + 1} 0 R ".encode("ascii"))
    return _assemble_pdf(objs, extra_trailer=f"/Info {info_id} 0 R ".encode("ascii"))


def _make_wave1_guardrail(
    *,
    overrides: Mapping[str, object] | None = None,
    ner_phrases: Mapping[str, str] | None = None,
    ocr_backend: _RoutingOcrBackend | None = None,
) -> LocalPresidioGuardrail:
    base: Final[dict[str, object]] = {  # mutable-ok: test config fixture dict
        "pii_replace_enable": "true",
        "show_replacements": False,
        "audit_fail_closed": False,
        "retain_business_payload_in_logs": False,
        "pdf_min_ocr_chars": 5,
    }
    if overrides:
        base.update(overrides)
    cfg: Final = LocalPresidioConfig.from_env(base)
    deps: Final = LocalPresidioDependencies(
        analyzer=_StubAnalyzer(ner_phrases or {"Alice Vance": "PERSON", "Bob Miller": "PERSON"}),
        ocr_backend=ocr_backend,
    )
    return LocalPresidioGuardrail(config=cfg, dependencies=deps)


@pytest.mark.asyncio
async def test_tiered_policy_blocks_unauthorized_relaxations_and_forbidden_recipients() -> None:
    tenant_baseline: Final = {
        "version": "tenant-2026.1",
        "level_actions": {"L3": "pseudonymize", "L4": "delete"},
        "local_only": True,
        "allow_ui_restore": False,
        "forbidden_recipients": ["untrusted-cloud"],
    }
    guardrail: Final = _make_wave1_guardrail()
    user: Final = UserAPIKeyAuth(api_key="test-key")

    for bad_override, expected_frag in (
        ({"level_actions": {"L3": "allow_raw"}}, "L3_RESTRICTED"),
        ({"level_actions": {"L4": "pseudonymize"}}, "L4 execution secret"),
        ({"rules": [{"category": "API_KEY", "action": "allow_raw"}]}, "L4 execution secret"),
        ({"rules": [{"category": "OTP", "action": "pseudonymize"}]}, "L4 execution secret"),
        ({"rules": [{"category": "SECRET", "action": "partial_mask"}]}, "L4 execution secret"),
        ({"local_only": False}, "LocalOnly"),
        ({"allow_ui_restore": True}, "UI restoration"),
        ({"confirm_risk_bypass": True}, "Personal risk confirmation"),
    ):
        payload: dict[str, object] = {  # mutable-ok: guardrail hook contract
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello Alice Vance"}],
            "metadata": {
                "tenant_privacy_policy": tenant_baseline,
                "request_privacy_policy": bad_override,
            },
        }
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(user_api_key_dict=user, data=payload)
        assert exc_info.value.status_code == 403
        detail = exc_info.value.detail
        assert isinstance(detail, dict)
        assert detail["decision_state"] == "paused"
        assert detail["policy_version"].startswith("v1-default:")
        assert expected_frag in detail["reason"]

    forbidden_payload: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello Alice Vance"}],
        "metadata": {
            "tenant_privacy_policy": tenant_baseline,
            "recipient": "untrusted-cloud",
        },
    }
    with pytest.raises(HTTPException) as forbidden_exc:
        await guardrail.async_pre_call_hook(user_api_key_dict=user, data=forbidden_payload)
    assert forbidden_exc.value.status_code == 403
    assert forbidden_exc.value.detail["decision_state"] == "paused"


@pytest.mark.asyncio
async def test_tiered_policy_action_matrix_and_restore_map_hygiene() -> None:
    guardrail: Final = _make_wave1_guardrail(
        ner_phrases={"Alice Vance": "PERSON", "Berlin HQ Strasse 9": "STREET_ADDRESS"},
    )
    user: Final = UserAPIKeyAuth(api_key="test-key")
    payload: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-matrix-1",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Contact Alice Vance at alice@example.com born 1990-05-14 "
                    "visiting Berlin HQ Strasse 9 with phone +491701234567 and secret code alpha-99"
                ),
            }
        ],
        "metadata": {
            "tenant_privacy_policy": {
                "version": "tenant-mat",
                "custom_categories": [{"category": "DEAL_CODE", "level": "L3", "keywords": ["alpha-99"]}],
                "rules": [
                    {"category": "PERSON", "action": "pseudonymize"},
                    {"category": "EMAIL_ADDRESS", "action": "partial_mask"},
                    {"category": "DE_BIRTHDATE", "action": "generalize"},
                    {"category": "STREET_ADDRESS", "action": "generalize"},
                    {"category": "DEAL_CODE", "action": "delete"},
                    {"category": "PHONE_NUMBER", "action": "allow_raw", "allowed_recipients": ["private-eu"]},
                ],
                "raw_exceptions": [
                    {
                        "categories": ["PHONE_NUMBER"],
                        "authorized_recipients": ["private-eu"],
                        "permitted_action": "allow_raw",
                    }
                ],
            },
            "recipient": "private-eu",
            "request_privacy_policy": {
                "version": "req-mat",
                "rules": [{"category": "PHONE_NUMBER", "action": "allow_raw", "allowed_recipients": ["private-eu"]}],
            },
        },
    }

    sanitized: Final = await guardrail.async_pre_call_hook(user_api_key_dict=user, data=payload)
    assert isinstance(sanitized, dict)
    msgs = sanitized["messages"]
    assert isinstance(msgs, list)
    outbound_text: Final = msgs[0]["content"]
    assert "Alice Vance" not in outbound_text
    assert "alice@example.com" not in outbound_text
    assert "a***@example.com" in outbound_text
    assert "[REMOVED:DEAL_CODE]" in outbound_text
    assert "alpha-99" not in outbound_text
    assert "+491701234567" in outbound_text

    restore_map, _, _ = guardrail._state_store.pop_client_restore_map(sanitized)
    assert restore_map is not None
    stored_originals: Final = set(restore_map.values())
    assert "Alice Vance" in stored_originals
    assert "alice@example.com" not in stored_originals
    assert "alpha-99" not in stored_originals
    assert "+491701234567" not in stored_originals

    meta_receipt: Final = sanitized["metadata"]["_privacy_receipt"]
    assert meta_receipt["decision_state"] == "allow_transformed"
    assert "pseudonymize:PERSON" in meta_receipt["applied_actions"]
    assert "partial_mask:EMAIL_ADDRESS" in meta_receipt["applied_actions"]
    assert "delete:DEAL_CODE" in meta_receipt["applied_actions"]


@pytest.mark.asyncio
async def test_portfolio_aggregation_task_fidelity_and_router_fallback_recheck() -> None:
    guardrail: Final = _make_wave1_guardrail()
    user: Final = UserAPIKeyAuth(api_key="test-key")

    portfolio_rows: Final = [
        {"holder": "Alice Vance", "sector": "tech", "currency": "USD", "quantity": 10, "market_value": 100.25},
        {"holder": "Bob Miller", "sector": "tech", "currency": "USD", "quantity": 5, "market_value": 50.50},
    ]
    agg_payload: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Analyze sector allocation"}],
        "extra_body": {"holdings": list(portfolio_rows)},
        "metadata": {
            "tenant_privacy_policy": {
                "version": "tenant-port",
                "min_aggregation_group_size": 2,
                "rules": [{"category": "HOLDINGS", "action": "aggregate"}],
            }
        },
    }
    agg_out: Final = await guardrail.async_pre_call_hook(user_api_key_dict=user, data=agg_payload)
    assert isinstance(agg_out, dict)
    agg_rows: Final = agg_out["extra_body"]["holdings"]
    assert len(agg_rows) == 1
    assert agg_rows[0]["record_count"] == 2
    assert agg_rows[0]["quantity"] == 15
    assert agg_rows[0]["market_value"] == pytest.approx(150.75)
    assert "holder" not in agg_rows[0]

    small_bucket_payload: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Analyze"}],
        "extra_body": {"holdings": [portfolio_rows[0]]},
        "metadata": {
            "tenant_privacy_policy": {
                "version": "tenant-port",
                "min_aggregation_group_size": 2,
                "rules": [{"category": "HOLDINGS", "action": "aggregate"}],
            }
        },
    }
    with pytest.raises(HTTPException) as small_exc:
        await guardrail.async_pre_call_hook(user_api_key_dict=user, data=small_bucket_payload)
    assert small_exc.value.status_code == 400
    assert small_exc.value.detail["decision_state"] == "paused"
    assert "extra_body.holdings" in small_exc.value.detail["field_paths"]

    private_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "private-model",
        "messages": [{"role": "user", "content": "Check Alice Vance"}],
        "metadata": {
            "recipient": "private-vllm",
            "tenant_privacy_policy": {
                "version": "tenant-fallback",
                "forbidden_recipients": ["cloud-openai"],
            },
        },
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=private_req)

    upstream_calls: Final[list[str]] = []  # mutable-ok: verifies 0 fallback upstream HTTP calls

    async def invoke_fallback(dep_kwargs: dict[str, object]) -> None:  # mutable-ok: simulates deployment hook boundary
        await guardrail.async_pre_call_deployment_hook(dep_kwargs, None)
        upstream_calls.append(str(dep_kwargs.get("recipient_id")))

    fallback_kwargs: dict[str, object] = {  # mutable-ok: simulated Router fallback deployment kwargs
        "model": "cloud-gpt",
        "recipient_id": "cloud-openai",
        "messages": private_req["messages"],
        "metadata": private_req["metadata"],
    }
    with pytest.raises(HTTPException) as fallback_exc:
        await invoke_fallback(fallback_kwargs)
    assert fallback_exc.value.status_code == 403
    assert upstream_calls == []


@pytest.mark.asyncio
async def test_tristate_receipts_and_independent_ui_tool_restore_gates() -> None:
    guardrail: Final = _make_wave1_guardrail()
    user: Final = UserAPIKeyAuth(api_key="test-key")

    clean_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-raw",
        "messages": [{"role": "user", "content": "Summarize quarterly product adoption metrics."}],
        "metadata": {
            "tenant_privacy_policy": {"version": "tenant-r1"},
        },
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=clean_req)
    clean_resp: dict[str, object] = {  # mutable-ok: mock upstream response
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Adoption increased steadily."}}]
    }
    raw_out: Final = await guardrail.async_post_call_success_hook(clean_req, user, clean_resp)  # type: ignore[arg-type]
    assert isinstance(raw_out, dict)
    assert raw_out["privacy_receipt"]["decision_state"] == "allow_raw"

    no_ui_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-noui",
        "messages": [{"role": "user", "content": "Review account for Alice Vance"}],
        "metadata": {
            "tenant_privacy_policy": {
                "version": "tenant-noui",
                "allow_ui_restore": False,
                "allow_tool_restore": True,
            }
        },
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=no_ui_req)
    sanitized_content: Final = str(no_ui_req["messages"][0]["content"])
    surrogate: Final = sanitized_content.removeprefix("Review account for ").strip()
    assert surrogate != "Alice Vance"

    cand_keys: Final = guardrail._state_store.candidate_restore_keys(no_ui_req, create=False)
    rmap_check: Final = next(
        guardrail._state_store._restore_maps[k] for k in cand_keys if k in guardrail._state_store._restore_maps
    )
    assert rmap_check.allow_tool_restore is True
    assert rmap_check.allow_ui_restore is False

    mock_model_resp: dict[str, object] = {  # mutable-ok: mock upstream response
        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Verified {surrogate}."}}]
    }
    suppressed_out: Final = await guardrail.async_post_call_success_hook(
        no_ui_req,
        user,
        mock_model_resp,  # type: ignore[arg-type]
    )
    assert isinstance(suppressed_out, dict)
    assert surrogate in suppressed_out["choices"][0]["message"]["content"]
    assert "Alice Vance" not in suppressed_out["choices"][0]["message"]["content"]
    assert suppressed_out["privacy_receipt"]["decision_state"] == "allow_transformed"
    assert suppressed_out["privacy_receipt"]["ui_restore_authorized"] is False
    assert suppressed_out["privacy_receipt"]["tool_restore_authorized"] is True

    stream_state: Final = StreamRestoreState(rmap_check)
    chunk_out, finished = stream_state.process_chunk(
        {"choices": [{"index": 0, "delta": {"content": f"Hi {surrogate}"}, "finish_reason": "stop"}]}
    )
    assert finished is True
    assert isinstance(chunk_out, dict)
    assert surrogate in chunk_out["choices"][0]["delta"]["content"]
    assert "Alice Vance" not in chunk_out["choices"][0]["delta"]["content"]


@pytest.mark.asyncio
async def test_pdf_mode_a_sanitizes_across_chat_responses_and_anthropic() -> None:
    pdf_bytes: Final = _build_multilayer_synthetic_pdf()
    b64_pdf: Final = base64.b64encode(pdf_bytes).decode("ascii")
    ocr: Final = _RoutingOcrBackend()
    guardrail: Final = _make_wave1_guardrail(
        overrides={"pdf_output_mode": "text"},
        ocr_backend=ocr,
    )
    user: Final = UserAPIKeyAuth(api_key="test-key")

    chat_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-pdf-a",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize contract for Alice Vance"},
                    {
                        "type": "file",
                        "file": {
                            "filename": "Alice Vance Contract.pdf",
                            "file_data": f"data:application/pdf;base64,{b64_pdf}",
                        },
                    },
                ],
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=chat_req)
    chat_parts: Final = chat_req["messages"][0]["content"]
    assert chat_parts[1]["type"] == "text"
    rendered_chat: Final = str(chat_parts[1]["text"])
    assert "Alice Vance" not in rendered_chat
    assert "alice@example.com" not in rendered_chat
    assert "+491701234567" not in rendered_chat
    assert "Signed " in rendered_chat
    assert "Annotation " in rendered_chat
    prompt_text: Final = str(chat_parts[0]["text"])
    prompt_surrogate: Final = prompt_text.removeprefix("Summarize contract for ").strip()
    assert prompt_surrogate in rendered_chat

    responses_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-pdf-resp",
        "input": [
            {
                "type": "input_file",
                "filename": "Alice Vance Contract.pdf",
                "file_data": f"data:application/pdf;base64,{b64_pdf}",
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=responses_req)
    resp_item: Final = responses_req["input"][0]
    assert resp_item["type"] == "input_text"
    assert "Alice Vance" not in str(resp_item["text"])

    anthropic_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "claude-3-5-sonnet",
        "session_id": "sess-pdf-anth",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "title": "Alice Vance Contract.pdf",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": b64_pdf,
                        },
                    }
                ],
            }
        ],
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=anthropic_req)
    anth_block: Final = anthropic_req["messages"][0]["content"][0]
    assert anth_block["type"] == "text"
    assert "Alice Vance" not in str(anth_block["text"])


@pytest.mark.asyncio
async def test_pdf_mode_b_flattens_bitmap_pdf_without_metadata_or_text_ops() -> None:
    pdf_bytes: Final = _build_multilayer_synthetic_pdf()
    b64_pdf: Final = base64.b64encode(pdf_bytes).decode("ascii")
    ocr: Final = _RoutingOcrBackend()
    guardrail: Final = _make_wave1_guardrail(
        overrides={"pdf_output_mode": "flattened_pdf"},
        ocr_backend=ocr,
    )
    user: Final = UserAPIKeyAuth(api_key="test-key")

    req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "session_id": "sess-pdf-b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "filename": "Alice Vance Contract.pdf",
                            "file_data": f"data:application/pdf;base64,{b64_pdf}",
                        },
                    }
                ],
            }
        ],
        "metadata": {"tenant_privacy_policy": {"version": "tenant-pdfb"}},
    }
    await guardrail.async_pre_call_hook(user_api_key_dict=user, data=req)
    file_part: Final = req["messages"][0]["content"][0]["file"]
    assert "Alice Vance" not in file_part["filename"]
    out_b64: Final = str(file_part["file_data"]).split("base64,", 1)[1]
    out_pdf: Final = base64.b64decode(out_b64)
    assert out_pdf.startswith(b"%PDF-1.4")
    assert b"/DCTDecode" in out_pdf
    assert b"/Info" not in out_pdf
    assert b"xmpmeta" not in out_pdf
    assert b" Tj" not in out_pdf
    assert b" TJ" not in out_pdf
    assert b"Alice Vance" not in out_pdf
    assert b"alice@example.com" not in out_pdf
    assert any(w > 300 for w, _ in ocr.calls)
    assert req["metadata"]["_privacy_receipt"]["decision_state"] == "allow_transformed"
    assert "pdf_sanitize" in req["metadata"]["_privacy_receipt"]["applied_actions"]


@pytest.mark.asyncio
async def test_pdf_and_multimodal_fail_closed_hazards() -> None:
    user: Final = UserAPIKeyAuth(api_key="test-key")
    normal_ocr: Final = _RoutingOcrBackend()
    base_guardrail: Final = _make_wave1_guardrail(
        overrides={"pdf_output_mode": "flattened_pdf", "pdf_max_pages": 2},
        ocr_backend=normal_ocr,
    )

    encrypted_b64: Final = base64.b64encode(_build_multilayer_synthetic_pdf(encrypted=True)).decode("ascii")
    corrupt_b64: Final = base64.b64encode(b"not-a-pdf-payload").decode("ascii")
    overlimit_b64: Final = base64.b64encode(_build_multilayer_synthetic_pdf(page_count=3)).decode("ascii")
    embedded_b64: Final = base64.b64encode(_build_multilayer_synthetic_pdf(embedded_file=True)).decode("ascii")
    js_b64: Final = base64.b64encode(_build_multilayer_synthetic_pdf(javascript=True)).decode("ascii")

    cases: Final = (
        (
            {
                "type": "file",
                "file": {"filename": "e.pdf", "file_data": f"data:application/pdf;base64,{encrypted_b64}"},
            },
            "encrypted_pdf",
        ),
        (
            {"type": "file", "file": {"filename": "c.pdf", "file_data": f"data:application/pdf;base64,{corrupt_b64}"}},
            "corrupted_pdf",
        ),
        (
            {
                "type": "file",
                "file": {"filename": "p.pdf", "file_data": f"data:application/pdf;base64,{overlimit_b64}"},
            },
            "pdf_page_limit_exceeded",
        ),
        (
            {"type": "file", "file": {"filename": "f.pdf", "file_data": f"data:application/pdf;base64,{embedded_b64}"}},
            "pdf_embedded_attachment_blocked",
        ),
        (
            {"type": "file", "file": {"filename": "j.pdf", "file_data": f"data:application/pdf;base64,{js_b64}"}},
            "pdf_embedded_attachment_blocked",
        ),
        ({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}, "unsupported_modality"),
        ({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}, "unsupported_modality"),
        (
            {"type": "file", "file": {"filename": "bundle.zip", "mime_type": "application/zip", "file_data": "AAAA"}},
            "unsupported_modality",
        ),
    )

    for bad_part, expected_code in cases:
        req: dict[str, object] = {  # mutable-ok: guardrail hook contract
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": [bad_part]}],
        }
        with pytest.raises(HTTPException) as exc_info:
            await base_guardrail.async_pre_call_hook(user_api_key_dict=user, data=req)
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail["code"] == expected_code

    blank_guardrail: Final = _make_wave1_guardrail(
        overrides={"pdf_output_mode": "text"},
        ocr_backend=_RoutingOcrBackend(blank_scan=True),
    )
    img_only_pdf: Final = _build_multilayer_synthetic_pdf(page_count=2, include_xobject_image=True)
    scan_only_no_text: Final = img_only_pdf.replace(
        b"(Client Alice Vance email alice@example.com on 2026-04-12 amount $15000) Tj "
        b"3 Tr (Hidden note Alice Vance mobile +491701234567) Tj",
        b" ",
    )
    scan_b64: Final = base64.b64encode(scan_only_no_text).decode("ascii")
    blank_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"filename": "scan.pdf", "file_data": f"data:application/pdf;base64,{scan_b64}"},
                    }
                ],
            }
        ],
    }
    with pytest.raises(HTTPException) as blank_exc:
        await blank_guardrail.async_pre_call_hook(user_api_key_dict=user, data=blank_req)
    assert blank_exc.value.status_code == 400
    assert blank_exc.value.detail["code"] == "pdf_ocr_incomplete"

    leak_guardrail: Final = _make_wave1_guardrail(
        overrides={"pdf_output_mode": "flattened_pdf"},
        ocr_backend=_RoutingOcrBackend(leak_on_rescan=True),
    )
    good_b64: Final = base64.b64encode(_build_multilayer_synthetic_pdf()).decode("ascii")
    leak_req: dict[str, object] = {  # mutable-ok: guardrail hook contract
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"filename": "ok.pdf", "file_data": f"data:application/pdf;base64,{good_b64}"},
                    }
                ],
            }
        ],
    }
    with pytest.raises(HTTPException) as leak_exc:
        await leak_guardrail.async_pre_call_hook(user_api_key_dict=user, data=leak_req)
    assert leak_exc.value.status_code == 400
    assert leak_exc.value.detail["code"] == "pdf_residual_detected"


@pytest.mark.asyncio
async def test_spaced_longer_block_cannot_be_hidden_by_shorter_match_or_ner() -> None:
    guardrail: Final = _make_wave1_guardrail(ner_phrases={"星 辰": "PERSON"})
    with pytest.raises(HTTPException, match="paused"):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            data={
                "model": "test",
                "messages": [{"role": "user", "content": "星 辰　计\u200b划预算"}],
                "metadata": {
                    "tenant_privacy_policy": {
                        "version": "demo",
                        "custom_categories": [
                            {"category": "PROJECT", "level": "L3", "keywords": ["星辰计划"]},
                            {"category": "BUDGET", "level": "L3", "keywords": ["星辰计划预算"]},
                        ],
                        "rules": [
                            {"category": "PROJECT", "action": "pseudonymize"},
                            {"category": "BUDGET", "action": "pause"},
                        ],
                    }
                },
            },
        )


@pytest.mark.parametrize(("ui", "tools"), [(False, True), (True, False), (True, True)])
def test_chat_tools_only_restore_complete_argument_values_under_the_tool_policy(ui: bool, tools: bool) -> None:
    import json

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RestoreMap
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_response

    alias: Final = "contact@example.org"
    raw: Final = r'Quoted "name" \folder'
    mapping: Final = RestoreMap(
        {alias: raw, "13600009876": "13500001234"}, allow_ui_restore=ui, allow_tool_restore=tools, notice="notice"
    )
    args: Final = json.dumps({alias: [alias, "last four digits 9876"]}).replace("@", r"\u0040")
    expected: Final = {alias: [raw if tools else alias, "last four digits 9876"]}
    function: Final = {"name": "lookup", "arguments": args}
    message: Final = {"content": alias, "tool_calls": [{"id": alias, "function": function}]}
    restore_response({"choices": [{"message": message}]}, mapping, "test")
    assert message["content"] == (raw if ui else alias)
    assert message["tool_calls"][0]["id"] == alias
    assert json.loads(function["arguments"]) == expected

    state: Final = StreamRestoreState(mapping)
    split: Final = args.rindex(r"\u0040") + 3
    pieces: Final[list[str]] = []  # mutable-ok: reconstruct wire arguments from two fragments and a finish event
    for fragment, finish in ((args[:split], None), (args[split:], None), ("", "tool_calls")):
        calls = [{"index": 0, "function": {"arguments": fragment}}] if fragment else []
        chunk, _ = state.process_chunk(
            {"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": finish}]}
        )
        assert isinstance(chunk, dict)
        delta = chunk["choices"][0]["delta"]
        assert not delta.get("content")
        pieces.extend(call["function"]["arguments"] for call in delta["tool_calls"])
    assert json.loads("".join(pieces)) == expected
    assert not state.flush_remaining()

"""Managed text chat protection, input validation and opt-in behavior."""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableSequence
from typing import Final

import pytest
from fastapi import HTTPException
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from pydantic import ValidationError

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.askpepio import gateway_runtime
from litellm.proxy.management_endpoints.askpepio.gateway_files import File as GatewayFile
from litellm.proxy.management_endpoints.askpepio.gateway_policy import (
    Catalog,
    Keyword,
    ModelRule,
    Preferences,
    Privacy,
    Source,
    protect,
)
from litellm.proxy.management_endpoints.askpepio.gateway_providers import ProviderProfile, ProviderProfiles
from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Chat, _Checked, check_route, enabled
from litellm.proxy.management_endpoints.askpepio.store import PrismaAskPepioStore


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


def test_privacy_block_reports_distinct_sources_and_categories_including_overlaps() -> None:
    from litellm.proxy.common_request_processing import proxy_exception_from_http_exception

    policy: Final = Privacy(
        rules={"EMAIL": "block"},
        keywords=(Keyword(rule_id="internal", term="restricted", action="block"),),
    )
    protected: Final = protect(
        (("body", "restricted@example.org restricted@example.org"), ("attachment", "restricted")),
        policy,
        Preferences(),
    )
    failure: Final = proxy_exception_from_http_exception(protected.block_error(), {})
    assert failure.to_dict() == {
        "code": "privacy_blocked",
        "type": "permission_error",
        "message": "privacy_blocked",
        "param": None,
        "provider_specific_fields": {
            "privacy_block": {
                "reasons": [
                    {"source": "body", "category": "EMAIL"},
                    {"source": "body", "category": "TERM"},
                    {"source": "attachment", "category": "TERM"},
                ],
            }
        },
    }


def test_per_agent_choice_cannot_weaken_org_mask_or_credential_block() -> None:
    keyword: Final = Keyword(rule_id="term", term="ORION", action="replace")
    policy: Final = Privacy(scope="user", rules={"TERM": "mask", "SECRET": "block"}, keywords=(keyword,))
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


@pytest.mark.asyncio
async def test_subscription_catalog_and_admission_share_the_matching_api_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decimal import Decimal

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import router_model, router_models

    model: Final = "gpt-6.3-astra"
    router: Final = Router(
        model_list=[
            {"model_name": "subscription", "litellm_params": {"model": f"chatgpt/{model}"}},
            {"model_name": "api", "litellm_params": {"model": f"openai/{model}"}},
            {"model_name": f"custom/{model}", "litellm_params": {"model": "chatgpt/unknown-test-model"}},
            {"model_name": "pool", "litellm_params": {"model": f"chatgpt/{model}"}},
            {"model_name": "pool", "litellm_params": {"model": "chatgpt/gpt-6-luna"}},
            {"model_name": "mixed", "litellm_params": {"model": f"chatgpt/{model}"}},
            {"model_name": "mixed", "litellm_params": {"model": f"openai/{model}"}},
            {
                "model_name": "free",
                "litellm_params": {"model": "chatgpt/gpt-6-luna"},
                "model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    fx: Final = Decimal("6.85")
    subscription, api, unknown, pool, mixed, free = await router_models(
        ("subscription", "api", f"custom/{model}", "pool", "mixed", "free"), fx
    )
    rate: Final = subscription.rate
    assert rate is not None and api.rate is not None
    assert (rate.input_price, rate.output_price) == (api.rate.input_price, api.rate.output_price)
    assert rate.provider == "chatgpt" and rate.source == "openai_api"
    assert rate == router_model("subscription", fx).rate
    assert rate.price(400, 180) == api.rate.price(400, 180) > 0
    assert api.rate.source is None
    assert all(item.rate is None for item in (unknown, pool, mixed))
    assert free.rate is not None and free.rate.source is None and free.rate.price(100, 100) == 0


@pytest.mark.asyncio
async def test_subscription_pools_fill_missing_rates_only_when_deployments_agree_with_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decimal import Decimal

    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import router_model, router_models

    model: Final = "gpt-6.3-astra"
    pools: Final = {
        "cache-only": {"cache_read_input_token_cost": 1e-7},
        "api-base": {"base_model": model},
        "free-override": {"input_cost_per_token": 0, "output_cost_per_token": 0},
        "custom-override": {"input_cost_per_token": 2e-6, "output_cost_per_token": 3e-6},
    }
    router: Final = Router(
        model_list=[
            {"model_name": "api", "litellm_params": {"model": f"openai/{model}"}},
            *(
                {
                    "model_name": group,
                    "litellm_params": {"model": f"chatgpt/{model}"},
                    "model_info": {"id": f"{group}-{index}", **(override if index == 0 else {})},
                }
                for group, override in pools.items()
                for index in range(3)
            ),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    fx: Final = Decimal("7.2")
    api, cache, base, free, custom = await router_models(("api", *pools), fx)
    assert api.rate is not None
    for group in (cache, base):
        rate: Final = group.rate
        assert rate is not None and rate.source == "openai_api"
        assert (rate.input_price, rate.output_price) == (api.rate.input_price, api.rate.output_price)
        assert rate == router_model(group.model, fx).rate
    assert free.rate is None and custom.rate is None


@pytest.mark.parametrize("value", ["0", "-1", "NaN", "Infinity", "invalid", "0.0000001"])
def test_invalid_conversion_is_not_silently_applied(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_providers import usd_cny_rate

    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", value)
    with pytest.raises(HTTPException, match="invalid_usd_cny_rate"):
        usd_cny_rate()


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


def _docx_file(boundary: str, *paragraphs: tuple[str, ...], properties: str = "") -> GatewayFile:
    import base64
    import io
    import zipfile

    body: Final = "".join(
        f"<w:p>{properties}<w:r>" + boundary.join(f"<w:t>{text}</w:t>" for text in row) + "</w:r></w:p>"
        for row in paragraphs
    )
    buf: Final = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as doc:
        doc.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>",
        )
    return GatewayFile(filename="orders.docx", file_data=base64.b64encode(buf.getvalue()).decode())


def _docx_turn(file: GatewayFile) -> Mapping[str, object]:
    return {"role": "user", "content": [{"type": "file", "file": file.model_dump()}]}


@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
def test_docx_extract_preserves_quantity_and_date_separators(boundary: str, separator: str) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_files import extract

    fields: Final = ("订单 B7 数量（套）", "24", "2027-01-04")
    file: Final = _docx_file(boundary, fields, ("批次 B7",))
    assert extract(file) == "orders.docx\n" + separator.join(fields) + "\n批次 B7"


def test_docx_style_tab_stops_and_plain_run_changes_do_not_break_words() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_files import extract

    style: Final = '<w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>'
    file: Final = _docx_file("</w:r><w:r>", ("批", "次 B7，数量 2", "4 套"), properties=style)
    assert extract(file) == "orders.docx\n批次 B7，数量 24 套"


@pytest.mark.parametrize("boundary", ["<w:tab/>", "<w:br/>", "<w:cr/>", "</w:r><w:r>"])
@pytest.mark.parametrize(
    ("fields", "category"),
    [
        (("星辰", "计划"), "TERM"),
        (("登录账", "号：demo-user"), "ACCOUNT"),
        (("密", "码：demo-only"), "SECRET"),
        (("shift08@", "example.invalid"), "EMAIL"),
    ],
)
def test_docx_split_protected_fields_still_block_the_whole_request(
    boundary: str, fields: tuple[str, ...], category: str
) -> None:
    policy: Final = Privacy(
        scope="all",
        rules={"EMAIL": "block"},
        keywords=(Keyword(rule_id="k", term="星辰计划", match="exact", action="block"),),
    )
    file: Final = _docx_file(boundary, ("批次 B7",), fields)
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert checked.protected.blocked and not checked.messages and not checked.protected.restore
    assert checked.protected.block_reasons == (("attachment", category),)


@pytest.mark.parametrize("boundary", ["<w:tab/>", "<w:br/>", "<w:cr/>"])
@pytest.mark.parametrize("fields", [("星辰", "计划"), ("密", "码：demo-only")])
def test_docx_masked_terms_and_passwords_cannot_resurface_across_breaks(boundary: str, fields: tuple[str, ...]) -> None:
    policy: Final = Privacy(
        scope="all",
        rules={"SECRET": "mask"},
        keywords=(Keyword(rule_id="k", term="星辰计划", match="exact", action="mask"),),
    )
    file: Final = _docx_file(boundary, fields, ("批次 B7",))
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(m.content for m in checked.messages) == ("orders.docx\n[REDACTED]\n批次 B7",)
    assert not checked.protected.restore


@pytest.mark.asyncio
@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
@pytest.mark.parametrize(
    ("label", "secret", "field", "prompt"),
    [
        ("API  Key：\u2009", "TestOnlySignal", "业务状态 待部署", "只写业务状态。"),
        ("access token:\u3000", "PhantomMarker", "维护时长 45 分钟", "只写维护时长，保留单位。"),
        ("API Key: ", "TestOnlySignal", "部署状态 待部署", "只写部署状态。"),
        ("access token: ", "PhantomMarker", "时长 45 分钟", "只写时长，保留单位。"),
    ],
    ids=["api-spaced", "token-wide", "api", "token"],
)
async def test_docx_credential_mask_preserves_the_following_labeled_business_field(
    boundary: str, separator: str, label: str, secret: str, field: str, prompt: str
) -> None:
    file: Final = _docx_file(boundary, (label + secret, field))
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    result: Final = await _policy_preview(policy, body=prompt, file=file)
    parts: Final = [{"type": "text", "text": prompt}, {"type": "file", "file": file.model_dump()}]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": parts}]}
    checked: Final = _checked_wire(policy, body)
    assert result["texts"] == checked.protected.texts
    question, document = checked.protected.texts
    assert question == prompt and secret not in document
    assert document.startswith("orders.docx\n") and document.endswith("[REDACTED]" + separator + field)
    assert not checked.protected.restore and not checked.protected.tool_restore
    outbound: Final = _workflow_after_l4(checked)
    assert secret not in str(outbound) and outbound[1].endswith(separator + field)
    blocked: Final = _checked_wire(Privacy(scope="all"), body)
    assert blocked.protected.blocked and not blocked.messages


@pytest.mark.parametrize("boundary", ["<w:tab/>", "<w:br/>", "<w:cr/>"])
@pytest.mark.parametrize(
    "parts",
    [
        ("API  Key：\u2009TestOnly", "Signal"),
        ("access token:\u3000Phantom", "Marker"),
        ("API  Key：\u2009TestOnlySignal", "password=PhantomMarker"),
        ("API", "Key: TestOnlySignal"),
    ],
)
def test_docx_credential_mask_never_exposes_continuations_or_adjacent_credentials(
    boundary: str, parts: tuple[str, ...]
) -> None:
    file: Final = _docx_file(boundary, parts, ("批次 B7",))
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert not checked.protected.restore and not checked.protected.tool_restore
    for stage in (checked.protected.texts, _workflow_after_l4(checked)):
        assert "批次 B7" in stage[0]
        assert all(fragment not in stage[0] for fragment in ("TestOnly", "Signal", "Phantom", "Marker"))


@pytest.mark.parametrize("boundary", ["<w:tab/>", "<w:br/>", "<w:cr/>"])
def test_docx_visible_field_boundary_cannot_hide_a_credential_after_an_order_code(boundary: str) -> None:
    file: Final = _docx_file(boundary, ("B7", "password=demo-only"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert checked.protected.blocked and not checked.messages and not checked.protected.restore
    assert checked.protected.block_reasons == (("attachment", "SECRET"),)


@pytest.mark.parametrize("boundary", ["<w:tab/>", "<w:br/>", "<w:cr/>"])
def test_docx_split_email_gets_one_reversible_alias_without_a_body(boundary: str) -> None:
    file: Final = _docx_file(boundary, ("shift08@", "example.invalid"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(checked.protected.restore.values()) == ("shift08@example.invalid",)
    alias: Final = next(iter(checked.protected.restore))
    assert alias and "shift08" not in alias
    assert tuple(m.content for m in checked.messages) == (f"orders.docx\n{alias}",)


@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
@pytest.mark.parametrize("contact", [("shift08@example.invalid",), ("shift08@", "example.invalid")])
def test_docx_order_fields_stay_separate_from_protected_contacts_in_history(
    boundary: str, separator: str, contact: tuple[str, ...]
) -> None:
    email: Final = "shift08@example.invalid"
    file: Final = _docx_file(boundary, ("批次 B7", *contact, "24 套", "2027-01-04"), ("shift08@", "example.invalid"))
    turns: Final = [
        _docx_turn(file),
        {"role": "assistant", "content": "24 套"},
        {"role": "user", "content": f"请复核 {email} 的订单。"},
    ]
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": turns})
    assert tuple(checked.protected.restore.values()) == (email,)
    alias: Final = next(iter(checked.protected.restore))
    row: Final = separator.join(("批次 B7", alias, "24 套", "2027-01-04"))
    assert tuple(m.content for m in checked.messages) == (
        f"orders.docx\n{row}\n{alias}",
        "24 套",
        f"请复核 {alias} 的订单。",
    )
    assert {h.source for h in checked.protected.hits} == {"attachment", "body"}


@pytest.mark.parametrize("contact", [("shift08@example.invalid",), ("shift08@", "example.invalid")])
def test_docx_contact_column_cannot_absorb_previous_or_updated_order_values(contact: tuple[str, ...]) -> None:
    file: Final = _docx_file("<w:tab/>", ("批次 B7", "18", "2027-01-01", *contact, "24", "2027-01-04"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(checked.protected.restore.values()) == ("shift08@example.invalid",)
    alias: Final = next(iter(checked.protected.restore))
    assert tuple(m.content for m in checked.messages) == (
        f"orders.docx\n批次 B7\t18\t2027-01-01\t{alias}\t24\t2027-01-04",
    )


@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
def test_docx_adjacent_folded_mailboxes_retain_their_own_domains(boundary: str, separator: str) -> None:
    file: Final = _docx_file(boundary, ("A@", "example.invalid", "shift08@", "example.invalid", "24 套"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(checked.protected.restore.values()) == ("A@example.invalid", "shift08@example.invalid")
    first, second = checked.protected.restore
    assert tuple(m.content for m in checked.messages) == (f"orders.docx\n{first}{separator}{second}{separator}24 套",)


@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
def test_docx_incomplete_field_cannot_consume_a_neighboring_mailbox(boundary: str, separator: str) -> None:
    file: Final = _docx_file(boundary, ("order@", "first.last@example.invalid", "24 套"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(checked.protected.restore.values()) == ("first.last@example.invalid",)
    alias: Final = next(iter(checked.protected.restore))
    assert tuple(m.content for m in checked.messages) == (f"orders.docx\norder@{separator}{alias}{separator}24 套",)


def test_docx_embedded_notice_removal_preserves_the_offsets_of_later_layout_breaks() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import build_replacement_notice

    notice: Final = build_replacement_notice({"prior@example.invalid": "alias@example.invalid"}, "zh")
    file: Final = _docx_file("<w:tab/>", ("批次 B7" + notice,), ("数量", "24", "2027-01-04"))
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert not checked.protected.restore
    assert tuple(m.content for m in checked.messages) == ("orders.docx\n批次 B7\n数量\t24\t2027-01-04",)
    secret: Final = _docx_file("<w:tab/>", ("批次 B7" + notice,), ("密", "码：demo-only"))
    blocked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(secret)]})
    assert blocked.protected.blocked and not blocked.messages


def test_docx_compact_checks_do_not_join_independent_paragraphs() -> None:
    file: Final = _docx_file("<w:tab/>", ("星辰",), ("计划",), ("数量（套）", "24", "2027-01-04"))
    policy: Final = Privacy(keywords=(Keyword(rule_id="k", term="星辰计划", match="exact", action="block"),))
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert tuple(m.content for m in checked.messages) == ("orders.docx\n星辰\n计划\n数量（套）\t24\t2027-01-04",)
    assert not checked.protected.hits


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (("星辰", "计划"), ()),
        (("B7", "password=demo-only"), ()),
        (("shift08@", "example.invalid"), ("", "orders.docx\n[REDACTED]")),
        (("数量（套）", "24", "2027-01-04"), ("", "orders.docx\n数量（套）\t24\t2027-01-04")),
    ],
)
async def test_docx_file_preview_checks_both_layouts_and_returns_only_visible_fields(
    fields: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    from types import SimpleNamespace

    from litellm.proxy.management_endpoints.askpepio.gateway_api import Example, preview

    async def require(scope: str) -> None:
        assert scope == "gateway.privacy.test"

    async def query(sql: str, org: str, key: str) -> tuple[Mapping[str, object], ...]:
        assert "AskPepio_GatewayRevision" in sql and (org, key) == ("org", "privacy")
        policy: Final = Privacy(
            scope="all",
            rules={"EMAIL": "mask"},
            keywords=(Keyword(rule_id="k", term="星辰计划", match="exact", action="block"),),
        )
        return ({"version": 7, "payload": policy.model_dump()},)

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=query)))
    admin: Final = SimpleNamespace(org="org", require=require, store=store)
    result: Final = await preview(admin, Example(file=_docx_file("<w:tab/>", fields)))
    assert (result["version"], result["blocked"], result["texts"]) == (7, not expected, expected)


@pytest.mark.parametrize(("boundary", "separator"), [("<w:tab/>", "\t"), ("<w:br/>", "\n"), ("<w:cr/>", "\n")])
def test_docx_credentials_in_either_layout_are_hidden_from_all_analyzer_inputs(
    monkeypatch: pytest.MonkeyPatch, boundary: str, separator: str
) -> None:
    import json

    import httpx

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
        PiiDetector,
        RemotePresidioOnnxAnalyzer,
    )

    sent: Final[list[str]] = []  # mutable-ok: record analyzer inputs from both views

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["text"])
        return httpx.Response(200, json=[])

    file: Final = _docx_file(
        boundary,
        ("pass", "word=synthetic-joined-only"),
        ("B7", "password=synthetic-visible-only"),
        ("库存盘点", "24 套"),
    )
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    url: Final = "https://analyzer.example.org"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(base_url=url, http_client=HTTPHandler(client=client), max_retries=0)
        detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=url), analyzer=remote)
        monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
        checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert all(marker not in sample for sample in sent for marker in ("synthetic", "joined-only", "visible-only"))
    assert any(f"库存盘点{separator}24 套" in sample for sample in sent)
    assert any("库存盘点24 套" in sample for sample in sent)
    assert not checked.protected.restore
    assert tuple(m.content for m in checked.messages) == (
        f"orders.docx\n[REDACTED]\nB7{separator}[REDACTED]\n库存盘点{separator}24 套",
    )


@pytest.mark.parametrize(
    ("missing_page", "blank_pages", "error"),
    [
        (1, (), "no_image_text"),
        (2, (), "no_image_text"),
        (None, (), None),
        (None, (1,), None),
        (None, (2,), None),
        (None, (1, 2), "empty_or_oversize_attachment"),
    ],
)
def test_pdf_page_with_no_readable_content_cannot_drop_order_updates(
    monkeypatch: pytest.MonkeyPatch, missing_page: int | None, blank_pages: tuple[int, ...], error: str | None
) -> None:
    import base64
    import io

    from PIL import Image, ImageDraw

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    first: Final = "" if 1 in blank_pages else "Batch B7, 18 sets, 2027-01-02"
    last: Final = "" if 2 in blank_pages else "Batch B7, 24 sets, 2027-01-04"
    pages: Final = (Image.new("RGB", (360, 100), "white"), Image.new("RGB", (360, 100), "white"))
    for page, text in zip(pages, (first, last), strict=True):
        ImageDraw.Draw(page).text((20, 40), text, fill="black")
    buf: Final = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=[pages[1]], resolution=144)
    file: Final = gateway_files.File(filename="orders.pdf", file_data=base64.b64encode(buf.getvalue()).decode())
    scans: Final = iter(
        (OcrLine(text, ()),) if text and number != missing_page else () for number, text in enumerate((first, last), 1)
    )
    ocr: Final = gateway_files.LocalOCR(lambda _: next(scans))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    if error is not None:
        with pytest.raises(HTTPException, match=error) as exc:
            gateway_files.extract(file)
        assert exc.value.status_code == 422
    else:
        assert gateway_files.extract(file) == f"orders.pdf\n{first}\n\n{last}"


def _scanned_document(monkeypatch: pytest.MonkeyPatch, kind: str, lines: tuple[str, ...]) -> GatewayFile:
    import base64
    import io
    import zipfile

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    order: Final = "批次 B7，24 套"
    png: Final = base64.b64decode(_picture_url().partition(",")[2])
    scans: Final = iter(lines * 2)
    engine: Final = gateway_files.LocalOCR(lambda _: (OcrLine(next(scans), ()),))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: engine)
    if kind == "pdf":
        pages: Final = tuple((png, order if i == 0 else "") for i in range(len(lines)))
        monkeypatch.setattr(gateway_files, "render_pdf", lambda raw, limit: pages)
        return GatewayFile(filename="orders.pdf", file_data=base64.b64encode(b"pdf").decode())
    buf: Final = io.BytesIO(base64.b64decode(_docx_file("", (order,)).file_data))
    with zipfile.ZipFile(buf, "a") as doc:
        for index in range(len(lines)):
            doc.writestr(f"word/media/note{index}.png", png)
    return GatewayFile(filename="orders.docx", file_data=base64.b64encode(buf.getvalue()).decode())


async def _policy_preview(
    policy: Privacy, *, body: str = "", attachment: str = "", file: GatewayFile | None = None
) -> Mapping[str, object]:
    from types import SimpleNamespace

    from litellm.proxy.management_endpoints.askpepio.gateway_api import Example, preview

    async def require(scope: str) -> None:
        assert scope == "gateway.privacy.test"

    async def query(sql: str, org: str, key: str) -> tuple[Mapping[str, object], ...]:
        assert "AskPepio_GatewayRevision" in sql and (org, key) == ("org", "privacy")
        return ({"version": 7, "payload": policy.model_dump()},)

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=query)))
    admin: Final = SimpleNamespace(org="org", require=require, store=store)
    return await preview(admin, Example(body=body, attachment=attachment, file=file))


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["all", "attachments"])
@pytest.mark.parametrize("mode", ["mask", "block"])
@pytest.mark.parametrize("label", ["User_Name:", "登录凭据："])
@pytest.mark.parametrize("upload", [True, False])
async def test_policy_preview_uses_the_same_login_context_as_managed_messages(
    scope: str, mode: str, label: str, upload: bool
) -> None:
    value: Final = "Sample-OPS-42"
    record: Final = f"Account={value}；Status=待复核"
    part: Final = _text_file(record)
    file: Final = GatewayFile.model_validate(part["file"]) if upload else None
    policy: Final = Privacy.model_validate({"scope": scope, "rules": {"ACCOUNT": mode}})
    result: Final = await _policy_preview(policy, body=label, attachment="" if upload else record, file=file)
    content: Final = [{"type": "text", "text": label}, part]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    checked: Final = _checked_wire(policy, body)
    assert result["blocked"] == checked.protected.blocked == (mode == "block")
    assert result["hits"] == checked.protected.hits
    assert not checked.protected.restore and not checked.protected.tool_restore
    if mode == "block":
        assert result["texts"] == () and not checked.messages
        return
    masked: Final = record.replace(value, "[REDACTED]")
    assert result["texts"] == (label, "note.txt\n" + masked if upload else masked)
    assert checked.protected.texts == (label, "note.txt\n" + masked)


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["body", "attachment", "metadata"])
async def test_policy_preview_keeps_empty_slots_and_workflow_accounts(position: str) -> None:
    record: Final = "Account=Sample-OPS-42；Status=待复核"
    body: Final = record if position == "body" else "Author=QA" if position == "metadata" else ""
    attachment: Final = "" if position == "body" else record
    result: Final = await _policy_preview(Privacy(scope="all"), body=body, attachment=attachment)
    texts: Final = result["texts"]
    assert not result["blocked"] and isinstance(texts, tuple) and len(texts) == 2
    assert texts[1] == "" if position == "body" else texts[0] == body
    assert "Sample-OPS-42" not in str(texts) and "[REDACTED]" not in str(texts) and "待复核" in str(texts)


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("short", [False, True])
def test_image_ocr_credential_echoes_keep_only_unrelated_short_codes(before: bool, short: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ScanContext
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import protect as protect_fields

    value: Final = "B7" if short else "-".join(("synthetic", "invalid", "marker"))
    marked: Final = f"密 码：{value}"
    pair: Final = (value, marked) if before else (marked, value)
    text: Final = "\n".join(("订单 24 套", *pair))
    result: Final = protect_fields(
        (("attachment", text),),
        Privacy(scope="all", rules={"SECRET": "mask"}),
        Preferences(),
        context=ScanContext(ocr_fields=range(1)),
    )
    assert not result.blocked and not result.restore and not result.tool_restore
    assert "订单 24 套" in result.texts[0] and marked not in result.texts[0]
    assert result.texts[0].count(value) == int(short)
    assert result.texts[0].count("[REDACTED]") == (1 if short else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("ocr_labeled", [True, False])
@pytest.mark.parametrize("case", ["same-page", "separate-pages", "short-code"])
async def test_pdf_text_and_ocr_credential_echoes_are_bounded_to_one_page(
    monkeypatch: pytest.MonkeyPatch, ocr_labeled: bool, case: str
) -> None:
    import base64
    import json

    import httpx

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
        PiiDetector,
        RemotePresidioOnnxAnalyzer,
    )
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    value: Final = "B7" if case == "short-code" else "-".join(("synthetic", "invalid", "marker"))
    marked: Final = f"密 码：{value}"
    layer, image = (value, marked) if ocr_labeled else (marked, value)
    png: Final = base64.b64decode(_picture_url().partition(",")[2])
    order: Final = "订单核对 24 套"
    first: Final = (png, f"{order}\n{layer}")
    separate: Final = case == "separate-pages"
    pages: Final = (first, (png, "")) if separate else (first,)
    scans: Final = iter((("", image) if separate else (image,)) * 2)
    engine: Final = gateway_files.LocalOCR(lambda _: (OcrLine(next(scans), ()),))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: engine)
    monkeypatch.setattr(gateway_files, "render_pdf", lambda raw, limit: pages)
    file: Final = GatewayFile(filename="orders.pdf", file_data=base64.b64encode(b"pdf").decode())
    sent: Final[list[str]] = []  # mutable-ok: capture synthetic analyzer inputs

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["text"])
        return httpx.Response(200, json=[])

    policy: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    url: Final = "https://analyzer.example.invalid"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(base_url=url, http_client=HTTPHandler(client=client), max_retries=0)
        detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=url), analyzer=remote)
        monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
        result: Final = await _policy_preview(policy, file=file)
        checked: Final = _checked_wire(policy, {"model": "demo", "messages": [_docx_turn(file)]})
    assert not result["blocked"] and not checked.protected.restore and not checked.protected.tool_restore
    assert any(order in sample for sample in sent)
    if case == "same-page":
        assert all(value not in sample for sample in sent)
    for stage in (str(result["texts"]), str(_workflow_after_l4(checked))):
        assert order in stage and "[REDACTED]" in stage and marked not in stage
        assert stage.count(value) == (0 if case == "same-page" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["pdf", "docx"])
@pytest.mark.parametrize("label", ["密 码", "API K E Y"])
@pytest.mark.parametrize("mode", ["mask", "block"])
async def test_scanned_document_credentials_match_preview_and_history(
    monkeypatch: pytest.MonkeyPatch, kind: str, label: str, mode: str
) -> None:
    value: Final = "-".join(("synthetic", "invalid", "marker"))
    file: Final = _scanned_document(monkeypatch, kind, (f"{label}：{value}",))
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"SECRET": mode}})

    result: Final = await _policy_preview(policy, file=file)
    turns: Final = [_docx_turn(file), {"role": "assistant", "content": "收到"}, {"role": "user", "content": "核对数量"}]
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": turns})
    assert result["blocked"] == checked.protected.blocked == (mode == "block")
    assert value not in str(result["texts"]) and value not in str(checked.protected.texts)
    assert not checked.protected.restore and not checked.protected.tool_restore
    if mode == "block":
        assert not result["texts"] and not checked.messages
        return
    for stage in (str(result["texts"]), str(_workflow_after_l4(checked))):
        assert "批次 B7，24 套" in stage and "[REDACTED]" in stage and value not in stage


@pytest.mark.parametrize("kind", ["pdf", "docx"])
@pytest.mark.parametrize("lines", [("密", "码：订单 B7"), ("密 码\n\n批次 B7",), ("账号数量：24",)])
def test_scanned_document_credentials_do_not_join_separate_pages_or_headers(
    monkeypatch: pytest.MonkeyPatch, kind: str, lines: tuple[str, ...]
) -> None:
    file: Final = _scanned_document(monkeypatch, kind, lines)
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": [_docx_turn(file)]})
    assert not checked.protected.blocked and not checked.protected.restore
    visible: Final = str(checked.messages[0].content)
    assert "批次 B7，24 套" in visible and all(line in visible for line in lines)


@pytest.mark.parametrize("image_first", [True, False])
def test_scanned_document_credentials_survive_same_name_and_text_with_different_sources(
    monkeypatch: pytest.MonkeyPatch, image_first: bool
) -> None:
    import base64
    import io
    import zipfile

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    label: Final = "密 码：synthetic-invalid-marker"
    png: Final = base64.b64decode(_picture_url().partition(",")[2])

    def document(*rows: tuple[str, ...]) -> GatewayFile:
        buf: Final = io.BytesIO(base64.b64decode(_docx_file("", ("title",), *rows).file_data))
        with zipfile.ZipFile(buf, "a") as doc:
            doc.writestr("word/media/note.png", png)
        return GatewayFile(filename="orders.docx", file_data=base64.b64encode(buf.getvalue()).decode())

    images: Final = (f"{label}\nfooter", "footer")
    scans: Final = iter(images if image_first else images[::-1])
    engine: Final = gateway_files.LocalOCR(lambda _: (OcrLine(next(scans), ()),))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: engine)
    files: Final = (document(), document((label,)))
    parts: Final = [{"type": "file", "file": f.model_dump()} for f in (files if image_first else files[::-1])]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": parts}]}
    checked: Final = _checked_wire(Privacy(scope="all"), body)
    assert checked.protected.blocked and not checked.messages and not checked.protected.restore


def test_pdf_page_with_text_layer_remains_readable_when_ocr_returns_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    from litellm.proxy.management_endpoints.askpepio import gateway_files

    layer: Final = "Batch B7, 24 sets, 2027-01-04"
    png: Final = base64.b64decode(_picture_url(text=layer).partition(",")[2])
    ocr: Final = gateway_files.LocalOCR(lambda _: ())
    monkeypatch.setattr(gateway_files, "render_pdf", lambda raw, limit: ((png, layer),))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    file: Final = gateway_files.File(filename="orders.pdf", file_data=base64.b64encode(b"pdf").decode())
    assert gateway_files.extract(file) == f"orders.pdf\n{layer}"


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
    result, messages, _ = protect_chat(
        chat.messages, None, ("body",), Privacy(rules={"SECRET": "block"}), Preferences()
    )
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


@pytest.mark.asyncio
async def test_older_policy_writers_cannot_silently_drop_identifier_blocks() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import publish
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import Revision

    class Store:
        async def query_raw(self, query: str, *args: object) -> tuple[Mapping[str, object], ...]:
            if query.startswith("SELECT version,payload"):
                rule: Final = {"rule_id": "a", "prefix": "EMP-", "digits": 3}
                return ({"version": 1, "payload": {"identifiers": [rule]}},)
            return ()

    op: Final = Revision(operation_id="publish", expected_version=1)
    with pytest.raises(HTTPException, match="missing_identifier_settings"):
        await publish(Store(), "org", "privacy", "admin", op, Privacy())
    saved: Final = await publish(Store(), "org", "privacy", "admin", op, Privacy(identifiers=()))
    assert saved.version == 2 and saved.payload["identifiers"] == []


@pytest.mark.parametrize("distribute", (True, False))
def test_identifier_blocks_are_enforced_without_client_help(distribute: bool) -> None:
    policy: Final = Privacy.model_validate(
        {
            "rules": {"TERM": "off", "SECRET": "off", "ACCOUNT": "off", "PUBLIC_KEY": "off", "PRIVATE_KEY": "off"},
            "identifiers": [
                {"rule_id": "staff", "prefix": "EMP-", "digits": 4, "client_enabled": distribute},
                {"rule_id": "old", "prefix": "OLD-", "digits": 4, "enabled": False},
            ],
        }
    )
    assert policy.requires_attachment_scan(Preferences())
    assert not protect((("body", "OLD-0001 emp-1111 EMP-222 EMP-12345"),), policy, Preferences()).blocked
    denied: Final = protect((("body", "hello"), ("attachment", "员工EMP-0123。")), policy, Preferences())
    assert denied.blocked and not denied.texts and not denied.restore
    assert [(hit.source, hit.rule_id, hit.action) for hit in denied.hits] == [("attachment", "staff", "block")]
    assert protect((("body", "EMP-0123"),), policy, Preferences()).blocked


@pytest.mark.parametrize(
    "bad",
    [
        {"client_categories": ["EMAIL", "EMAIL"]},
        {"client_categories": ["PERSON"]},
        {"keywords": [{"rule_id": "k", "term": "sensitive", "client_enabled": "true"}]},
        {"identifiers": [{"rule_id": "a", "prefix": ".*", "digits": 1}]},
        {"identifiers": [{"rule_id": "a", "prefix": "ABC", "digits": 33}]},
        {"identifiers": [{"rule_id": "a", "prefix": "ABC", "digits": True}]},
        {"identifiers": [{"rule_id": "a", "prefix": "ABC", "digits": 3}] * 2},
    ],
)
def test_client_distribution_rejects_ambiguous_or_invalid_configuration(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Privacy.model_validate(bad)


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


@pytest.mark.parametrize(("key", "value"), (("password", "synthetic"), ("短信验证码", int("437" + "126"))))
def test_structured_secret_is_blocked_or_masked_without_shifting_following_values(key: str, value: str | int) -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    call: Final = {
        "id": "one",
        "type": "function",
        "function": {
            "name": "demo",
            "arguments": json.dumps({"params": {key: value, "visible": "after"}, "limit": 3}),
        },
    }
    message: Final = Message.model_validate({"role": "assistant", "content": "", "tool_calls": [call]})
    denied, _, _ = protect_chat((message,), None, ("body",), Privacy(rules={"SECRET": "block"}), Preferences())
    assert denied.blocked
    masked, messages, _ = protect_chat(
        (message,), None, ("body",), Privacy(scope="all", rules={"SECRET": "replace"}), Preferences()
    )
    assert not masked.restore and messages[0].tool_calls
    assert json.loads(messages[0].tool_calls[0].function.arguments) == {
        "params": {key: "[REDACTED]", "visible": "after"},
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
        "gateway.providers.write",
        "gateway.audit.read",
        "cost.read",
        "budget.read",
        "budget.write",
    }
    export: Final = member.model_copy(update={"setup_scopes": ("cost.read", "cost.export"), "setup_extended": True})
    assert export.allowed_scopes(grant) == frozenset(grant.scopes) | {"cost.read", "cost.export"}
    revoked: Final = member.model_copy(update={"setup_scopes": (), "setup_extended": True})
    assert revoked.allowed_scopes(grant) == frozenset(grant.scopes)
    assert member.allowed_scopes(grant.model_copy(update={"scopes": ("usage.read",)})) == {"usage.read"}


def _provider_profile(**changes: str) -> ProviderProfile:
    return ProviderProfile.model_validate(
        {
            "id": "f8cb3bcc-14a5-437d-b8a7-fcfb7e5bac87",
            "source": "openai",
            "name": "OpenAI",
            "protocol": "openai",
            "endpoint": "https://example.org/v1",
            "credential": "ORG_KEY",
            **changes,
        }
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint", "http://example.org"),
        ("endpoint", "https://user@example.org"),
        ("endpoint", "https://example.org?q=1"),
        ("endpoint", "https://example.org/#abc"),
        ("endpoint", "https://example.org:65539"),
        ("credential", "not an environment name"),
        ("credential", "9START"),
        ("protocol", "other"),
        ("name", "  "),
    ],
)
def test_provider_profiles_accept_only_https_bases_and_references(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        _provider_profile(**{field: value})


def test_provider_profile_keys_and_display_names_are_unique() -> None:
    first: Final = _provider_profile()
    second: Final = _provider_profile(id="aed6f684-8896-48eb-b580-3b322e8516f8", name="Second", source="gemini")
    profiles: Final = ProviderProfiles(items=(first, second))
    assert ProviderProfiles.model_validate_json(profiles.model_dump_json()) == profiles
    for other in (second.model_copy(update={"name": "OPENAI"}), second.model_copy(update={"source": "openai"}), first):
        with pytest.raises(ValidationError):
            ProviderProfiles(items=(first, other))


def test_provider_limits_require_all_possible_routes() -> None:
    catalog: Final = Catalog(
        default="demo", models=(ModelRule(model="demo", name="Demo"),), member_providers={"alice": ("one",)}
    )
    assert catalog.permits_providers("alice", ("one",))
    assert not catalog.permits_providers("alice", ("one", "two"))
    assert not catalog.permits_providers("alice", ())
    assert catalog.permits_providers("bob", ("two",))


def test_employee_search_preserves_exact_drilldown_and_matches_request_fields() -> None:
    from datetime import datetime, timedelta, timezone

    from litellm.proxy.management_endpoints.askpepio.gateway_api import filters
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Entry, Snapshot

    start: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end: Final = start + timedelta(days=1)
    entry: Final = Entry(
        org_id="org",
        member_id="member",
        instance_id="instance",
        call_id="call",
        agent_id=None,
        run_id=None,
        request_id="reference",
        model="demo",
        created_at=start,
        status="settled",
        amount=10,
        reserved=0,
        snapshot=Snapshot(rate=None, model_name="Demo", catalog_version=1),
        audit={},
        usage=None,
    )
    assert filters(start, end, q="employee", matching_members=("member",)).matches(entry)
    assert not filters(start, end, q="employee", matching_members=("other",)).matches(entry)
    assert filters(start, end, q="ReFerence", matching_members=("other",)).matches(entry)
    assert not filters(start, end, q="employee", matching_members=("member",), model="other").matches(entry)
    assert not filters(start, end, q="employee", matching_members=("member",), member_id="other").matches(entry)

    assert filters(start, end, q="machine", matching_instances=("instance",)).matches(entry, audit=True)
    assert not filters(start, end, q="machine", matching_instances=("other",)).matches(entry, audit=True)
    assert not filters(start, end, q="gateway").matches(entry, audit=True)
    assert filters(start, end, q="gateway").matches(entry)


@pytest.mark.parametrize(
    ("outcome", "sources", "expected"),
    (
        ("replaced", ("body", "attachment"), "body_and_attachments"),
        ("replaced", ("attachment",), "attachments_only"),
        ("replaced", ("body",), "body_only"),
        ("blocked", ("attachment",), "unmasked"),
        ("no_match", (), "unmasked"),
    ),
)
def test_request_filter_matches_displayed_redaction_not_configured_policy(
    outcome: str, sources: tuple[str, ...], expected: str
) -> None:
    from datetime import datetime, timedelta, timezone

    from litellm.proxy.management_endpoints.askpepio import gateway_reports
    from litellm.proxy.management_endpoints.askpepio.gateway_api import filters
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Entry, Snapshot

    start: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end: Final = start + timedelta(days=1)
    row: Final = Entry(
        org_id="org",
        member_id="member",
        instance_id="instance",
        call_id="call",
        agent_id=None,
        run_id=None,
        request_id="reference",
        model="demo",
        created_at=start,
        status="settled",
        amount=10,
        reserved=0,
        snapshot=Snapshot(rate=None, model_name="Demo", catalog_version=1),
        audit={"outcome": outcome, "scope": "all", "sources": sources},
        usage=None,
    )
    assert gateway_reports.audit(row)["redaction"] == expected
    assert filters(start, end, status=expected).matches(row, audit=True)
    assert filters(start, end, status="replaced").matches(row, audit=True) == (outcome == "replaced")
    assert filters(start, end, status="unmasked").matches(row, audit=True) == (outcome != "replaced")


@pytest.mark.parametrize(
    ("category", "value"),
    [
        ("EMAIL", "test@example.org"),
        ("PHONE", "138 0000 1234"),
        ("PERSON", "联系王小明"),
        ("ID", "110101199001011234"),
        ("CARD", "411111111111111111"),
        ("ADDRESS", "地址：北京市海淀区测试路123号"),
        ("IP", "192.168.0.8"),
        ("TERM", "星辰计划"),
        ("SECRET", "password=" + "sample"),
    ],
)
def test_published_actions_cover_body_and_attachment(category: str, value: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    def policy(action: str) -> Privacy:
        return Privacy.model_validate(
            {
                "scope": "attachments",
                "rules": {category: action},
                "keywords": [{"rule_id": "k", "term": "星辰计划"}],
            }
        )

    prefs: Final = Preferences()
    items: Final = (("body", value), ("attachment", value))
    assert protect(items, policy("off"), prefs).texts == (value, value)
    assert protect((("body", value),), policy("block"), prefs).blocked
    masked: Final = protect(items, policy("mask"), prefs)
    assert masked.texts[0] == value and "[REDACTED]" in masked.texts[1] and not masked.restore
    result: Final = protect(items, policy("replace"), prefs)
    assert result.texts[0] == value and result.texts[1] != value
    assert [(hit.source, hit.category) for hit in result.hits] == [("attachment", category)]
    if category == "SECRET":
        assert result.texts[1] == "[REDACTED]" and not result.restore
    else:
        assert "[" not in result.texts[1]
        assert restore_sensitive_text(result.texts[1], result.restore) == value


@pytest.mark.parametrize("on", [True, False])
def test_client_choice_only_controls_optional_parts(on: bool) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import PrivacyRules

    msg: Final = {"role": "user", "content": "sample@example.org"}
    chat: Final = Chat.model_validate({"model": "m", "messages": [msg], "metadata": {"pii_replace": on}})
    prefs: Final = chat.preferences(Preferences(body_opt_in=not on, attachment_opt_in=not on))
    policy: Final = Privacy(scope="user", rules={"EMAIL": "mask"}, members={"m": PrivacyRules(scope="attachments")})
    email: Final = msg["content"]
    result: Final = protect((("body", email), ("attachment", email)), policy.for_member("m"), prefs)
    assert result.texts == ("[REDACTED]" if on else email, "[REDACTED]")
    assert not result.restore
    assert protect((("body", email),), Privacy(scope="all"), prefs).texts[0] != email
    assert protect((("body", email),), Privacy(rules={"EMAIL": "block"}), prefs).blocked


@pytest.mark.parametrize(
    "choices",
    [
        {"pii_replace_body": False},
        {"pii_replace_attachment": False},
        {"pii_replace_body": 0, "pii_replace_attachment": False},
        {"pii_replace_body": False, "pii_replace_attachment": "false"},
    ],
)
def test_incomplete_or_non_boolean_choices_keep_the_legacy_preference(choices: Mapping[str, object]) -> None:
    message: Final = {"role": "user", "content": "test"}
    saved: Final = Preferences(body_opt_in=True)
    chat: Final = Chat.model_validate({"model": "m", "messages": [message], "metadata": choices})
    assert chat.preferences(saved) == saved
    fallback: Final = chat.model_copy(update={"metadata": {"pii_replace": True, **choices}})
    assert fallback.preferences(saved) == Preferences(body_opt_in=True, attachment_opt_in=True)


@pytest.mark.parametrize(
    "scope, body, attachment, expected_body, expected_attachment",
    [
        ("user", False, False, False, False),
        ("user", True, False, True, False),
        ("user", False, True, False, True),
        ("user", True, True, True, True),
        ("attachments", False, False, False, True),
        ("attachments", True, False, True, True),
        ("all", False, True, True, True),
    ],
)
def test_independent_chat_choices_cover_native_and_inline_files(
    scope: str, body: bool, attachment: bool, expected_body: bool, expected_attachment: bool
) -> None:
    import base64
    import hashlib

    prefix: Final = "prepared@example.org\n\n"
    caption: Final = "body@example.org and last@example.org"
    text: Final = prefix + caption + '\n\n<file name="note.txt" mime="text/plain">inline@example.org</file>'
    entry: Final = {
        "index": 0,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ranges": [[len(prefix), len(prefix + caption)]],
    }
    metadata: Final = {
        "pii_replace": True,
        "pii_replace_body": body,
        "pii_replace_attachment": attachment,
        "openclaw_input": {"version": 1, "messages": [entry]},
    }
    file: Final = {"filename": "note.txt", "file_data": base64.b64encode(b"native@example.org").decode()}
    parts: Final = [{"type": "text", "text": text}, {"type": "file", "file": file}]
    request: Final = {"model": "m", "metadata": metadata, "messages": [{"role": "user", "content": parts}]}
    result: Final = _checked_wire(Privacy.model_validate({"scope": scope}), request).protected
    assert result.allow_message_logging is expected_body
    assert set(result.restore.values()) == (
        ({"body@example.org", "last@example.org"} if expected_body else set())
        | ({"inline@example.org", "native@example.org"} if expected_attachment else set())
        | ({"prepared@example.org"} if scope == "all" else set())
    )
    assert not result.blocked


@pytest.mark.parametrize("end_tag", ["</file>", ""])
@pytest.mark.parametrize("body_only", [True, False])
def test_direct_file_markup_cannot_change_the_scope_of_following_text_or_attachments(
    end_tag: str, body_only: bool
) -> None:
    import hashlib

    direct: Final = f'Example <file name="x">quoted@example.org{end_tag}\ncontact@example.org'
    attached: Final = '<file name="note.txt" mime="text/plain">inside@example.org</file>'
    text: Final = direct + "\n\n" + attached
    entry: Final = {"index": 0, "sha256": hashlib.sha256(text.encode()).hexdigest(), "ranges": [[0, len(direct)]]}
    metadata: Final = {
        "pii_replace": True,
        "pii_replace_body": body_only,
        "pii_replace_attachment": not body_only,
        "openclaw_input": {"version": 1, "messages": [entry]},
    }
    request: Final = {"model": "m", "metadata": metadata, "messages": [{"role": "user", "content": text}]}
    result: Final = _checked_wire(Privacy(), request).protected
    assert set(result.restore.values()) == (
        {"quoted@example.org", "contact@example.org"} if body_only else {"inside@example.org"}
    )
    assert {hit.source for hit in result.hits} == ({"body"} if body_only else {"attachment"})
    word: Final = Keyword(rule_id="stop", term="inside" if body_only else "quoted", action="block")
    assert _checked_wire(Privacy(keywords=(word,)), request).protected.blocked


@pytest.mark.parametrize("marker", [{}, {"openclaw_input": {"version": 1, "messages": [{"index": 0}]}}])
def test_unverified_open_tag_cannot_disable_body_protection(marker: Mapping[str, object]) -> None:
    metadata: Final = {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False, **marker}
    text: Final = '<file name="note.txt">inside@example.org</file>\n<file name="x">contact@example.org'
    request: Final = {"model": "m", "metadata": metadata, "messages": [{"role": "user", "content": text}]}
    result: Final = _checked_wire(Privacy(), request).protected
    assert set(result.restore.values()) == {"contact@example.org"}


def test_body_only_choice_keeps_mandatory_inline_checks_without_applying_optional_masks() -> None:
    metadata: Final = {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False}
    text: Final = 'body@example.org\n<file name="inside.txt">inside@example.org ORION</file>'
    request: Final = {"model": "m", "metadata": metadata, "messages": [{"role": "user", "content": text}]}
    word: Final = Keyword(rule_id="term", term="ORION", mandatory=True, action="mask")
    policy: Final = Privacy(rules={"EMAIL": "mask"}, keywords=(word,))
    result: Final = _checked_wire(policy, request).protected
    assert result.texts == ('[REDACTED]\n<file name="inside.txt">inside@example.org [REDACTED]</file>',)
    blocked: Final = Privacy(keywords=(word.model_copy(update={"action": "block"}),))
    assert _checked_wire(blocked, request).protected.blocked


def test_inline_files_respect_the_attachment_choice_without_any_mandatory_scans() -> None:
    metadata: Final = {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False}
    credential: Final = "password=" + "sample"
    files: Final = f'<file name="a.txt">{credential}</file>\n<file name="b.txt">inside@example.org</file>'
    text: Final = credential + "\n" + files + "\noutside@example.org"
    request: Final = {"model": "m", "metadata": metadata, "messages": [{"role": "user", "content": text}]}
    policy: Final = Privacy(
        rules={"SECRET": "mask", "ACCOUNT": "mask", "PUBLIC_KEY": "mask", "PRIVATE_KEY": "mask", "EMAIL": "mask"}
    )
    result: Final = _checked_wire(policy, request).protected
    assert result.texts == ("[REDACTED]\n" + files + "\n[REDACTED]",)
    assert _checked_wire(Privacy(), request).protected.blocked


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("prefix", ["function-call-", "function-call--", "call_"])
def test_numeric_tool_call_references_survive_without_exempting_identical_values(prefix: str, on: bool) -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    digits: Final = "7" * 19
    reference: Final = prefix + digits
    function: Final = {"name": "lookup", "arguments": json.dumps({"value": reference})}
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": on},
        "messages": [
            {"role": "user", "content": reference},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": reference, "type": "function", "function": function}],
            },
            {"role": "tool", "tool_call_id": reference, "content": reference},
        ],
    }
    fields, _ = expand(json.dumps(body).encode())
    chat: Final = Chat.model_validate(fields)
    prefs: Final = chat.preferences(Preferences(body_opt_in=not on))
    result, messages, _ = protect_chat(chat.messages, None, ("body",) * 3, Privacy(), prefs)
    assert not result.blocked and messages[1].tool_calls
    call: Final = messages[1].tool_calls[0]
    assert call.id == messages[2].tool_call_id == reference
    assert messages[0].content == messages[2].content == json.loads(call.function.arguments)["value"]
    if on:
        assert digits not in messages[0].content
    else:
        assert messages[0].content == reference
    assert [(hit.category, hit.action, hit.count) for hit in result.hits] == ([("CARD", "replace", 3)] if on else [])


@pytest.mark.parametrize(
    ("policy", "result_source"),
    [
        (Privacy(rules={"CARD": "block"}), "body"),
        (Privacy(rules={"CARD": "mask"}), "body"),
        (Privacy(scope="all"), "body"),
        (Privacy(scope="attachments"), "attachment"),
        (Privacy(keywords=(Keyword(rule_id="reserved", term="function-call-", action="block"),)), "body"),
    ],
)
def test_numeric_call_ids_still_enforce_enterprise_rules(policy: Privacy, result_source: Source) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import protect_chat

    reference: Final = "function-call-" + "7" * 19
    call: Final = {"id": reference, "type": "function", "function": {"name": "exec", "arguments": "{}"}}
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "messages": [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": reference, "content": "ok"},
            ],
        }
    )
    result, messages, _ = protect_chat(
        chat.messages, None, ("body", result_source), policy, Preferences(body_opt_in=True)
    )
    assert result.blocked and not messages


@pytest.mark.parametrize("space", ["", " "])
def test_opted_in_chinese_mail_request_round_trips_only_the_contact_details(space: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    email: Final = "user12345678@gamil.com"
    phone: Final = "12400001111"
    prompt: Final = f"请给{space}{email}{space}发邮件，让他尽快联系我的手机号，{phone}"
    result: Final = protect((("body", prompt),), Privacy(scope="user"), Preferences(body_opt_in=True))
    aliases: Final = {raw: alias for alias, raw in result.restore.items()}
    assert set(aliases) == {email, phone}
    assert result.texts == (prompt.replace(email, aliases[email]).replace(phone, aliases[phone]),)
    assert aliases[email].endswith("@gamil.com") and email not in result.texts[0] and phone not in result.texts[0]
    reply: Final = f"收件人是 **{aliases[email]}**，联系电话是 {aliases[phone]}。"
    assert restore_sensitive_text(reply, result.restore) == f"收件人是 **{email}**，联系电话是 {phone}。"


def test_chinese_followup_keeps_the_instruction_out_of_the_recipient_and_notice() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    first: Final = "first@example.org"
    second: Final = "Vivian@example.org"
    messages: Final = (
        Message(role="user", content=f"写一封邮件给{first}"),
        Message(role="assistant", content=f"收件人：{first}"),
        Message(role="user", content=f"让他通知{second}，一同参加"),
    )
    result, sent, _ = protect_chat(
        messages,
        None,
        ("body",) * 3,
        Privacy(),
        Preferences(body_opt_in=True),
        metadata={"pii_show_replacements": True},
    )
    assert tuple(result.restore.values()) == (first, second)
    original, added = result.restore
    assert sent[-1].content == f"让他通知{added}，一同参加"
    assert result.privacy_notice == {
        "replacements": [{"source": "body", "type": "EMAIL", "original": second, "surrogate": added}]
    }
    assert restore_sensitive_text(f"收件人：{original}、{added}", result.restore) == f"收件人：{first}、{second}"


def test_wrapped_recipients_preserve_chinese_instructions_and_stay_out_of_spend_logs() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import gateway_detector, mask_spend_texts

    text: Final = "让他通知first@\nexample.org以及second.name@\u00a0\r\n\texample.org核实 8 件"
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == ("first@example.org", "second.name@example.org")
    first, second = result.restore
    assert result.texts == (f"让他通知{first}以及{second}核实 8 件",)
    assert mask_spend_texts((text,), Privacy(), gateway_detector()) == ("让他通知[REDACTED]以及[REDACTED]核实 8 件",)


def test_overlapping_term_cannot_survive_in_the_domain_of_an_email_alias() -> None:
    policy: Final = Privacy(scope="all", keywords=(Keyword(term="example.org", rule_id="domain"),))
    result: Final = protect((("body", "one@example.org"),), policy, Preferences())
    assert result.texts == ("[REDACTED]",) and not result.restore


@pytest.mark.parametrize("name", ["王小明", "Alice Woods"])
def test_name_only_line_in_attachment_is_detected_without_remote_ner(name: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    sample: Final = "report.txt\n" + name
    policy: Final = Privacy(scope="attachments", rules={"PERSON": "block"})
    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    result: Final = protect((("attachment", sample),), policy, Preferences(), detector=detector)
    assert result.blocked and result.hits[0].category == "PERSON"


def _picture_url(fmt: str = "PNG", text: str = "sample@example.org") -> str:
    import base64
    import io

    from PIL import Image, ImageDraw

    image: Final = Image.new("RGB", (320, 100), "white")
    draw: Final = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 25, 25), "blue")
    draw.text((40, 55), text, fill="red")
    buf: Final = io.BytesIO()
    image.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _checked_wire(policy: Privacy, body: Mapping[str, object], *, attachment_opt_in: bool = False) -> _Checked:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Identity, Settings

    fields, layout = expand(json.dumps(body).encode())
    access: Final = gateway_runtime._Access(
        Identity(member_id="alice", instance_id="device"),
        None,
        Settings(version=1, payload=policy.model_dump()),
        Settings(payload={"attachment_opt_in": attachment_opt_in}),
    )
    return gateway_runtime._check(Chat.model_validate(fields), layout, access)


def _checked_image(policy: Privacy, parts: list[dict[str, object]], *, opted: bool = False) -> _Checked:
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": opted},
        "messages": [{"role": "user", "name": "owner", "content": parts}],
    }
    return _checked_wire(policy, body, attachment_opt_in=not opted)


@pytest.mark.parametrize(
    "policy",
    [
        Privacy(rules={"SECRET": "replace", "ACCOUNT": "replace", "PUBLIC_KEY": "replace", "PRIVATE_KEY": "replace"}),
        Privacy(rules={"SECRET": "mask", "ACCOUNT": "mask", "PUBLIC_KEY": "mask", "PRIVATE_KEY": "mask"}),
        Privacy(
            rules={"SECRET": "off", "ACCOUNT": "off", "PUBLIC_KEY": "off", "PRIVATE_KEY": "off"},
            keywords=(Keyword(rule_id="disabled", term="example", action="block", enabled=False),),
        ),
    ],
)
def test_opt_out_forwards_original_images_in_order_without_ocr(
    monkeypatch: pytest.MonkeyPatch, policy: Privacy
) -> None:
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    def unexpected_ocr() -> gateway_files.LocalOCR:
        pytest.fail("Image passthrough must not initialize OCR")

    monkeypatch.setattr(gateway_files, "local_ocr", unexpected_ocr)
    parts: Final[list[dict[str, object]]] = [
        {"type": "image_url", "image_url": {"url": _picture_url(), "detail": "high"}},
        {"type": "text", "text": "sample@example.org"},
        {"type": "image_url", "image_url": {"url": _picture_url("JPEG"), "detail": "low"}},
    ]
    result: Final = _checked_image(policy, parts)
    assert [m.model_dump(mode="json", exclude_none=True) for m in result.messages] == [
        {"role": "user", "name": "owner", "content": parts}
    ]
    assert result.image_tokens > 0 and not result.protected.hits and not result.protected.restore


@pytest.mark.parametrize(
    "scope, opted, action", [("user", True, "replace"), ("attachments", False, "mask"), ("all", False, "replace")]
)
def test_image_and_body_share_policy_and_only_sensitive_pixels_change(
    monkeypatch: pytest.MonkeyPatch, scope: str, opted: bool, action: str
) -> None:
    import base64
    import io

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    email: Final = "sample@example.org"
    lines: Final = (OcrLine("public", [(0, 6, (40, 10, 80, 25))]), OcrLine(email, [(0, len(email), (40, 50, 250, 72))]))
    ocr: Final = gateway_files.LocalOCR(lambda _: lines)
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    policy: Final = Privacy.model_validate({"scope": scope, "rules": {"EMAIL": action, "SECRET": "off"}})
    url: Final = _picture_url()
    result: Final = _checked_image(
        policy,
        [
            {"type": "text", "text": email},
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
        ],
        opted=opted,
    )
    message: Final = result.messages[0].model_dump(mode="json", exclude_none=True)
    text, picture = message["content"]
    assert len(result.messages) == 1 and picture["type"] == "image_url" and picture["image_url"]["detail"] == "high"
    assert "public" not in str(message)
    assert ("attachment", action) in {(h.source, h.action) for h in result.protected.hits}
    if action == "mask":
        assert text["text"] == email and not result.protected.restore
    else:
        assert text["text"] != email and result.protected.restore == {text["text"]: email}
    with Image.open(io.BytesIO(base64.b64decode(picture["image_url"]["url"].split(",")[1]))) as rendered:
        assert rendered.size == (320, 100) and rendered.getpixel((10, 10)) == (0, 0, 255)
        assert not any(r > g for r, g, _ in rendered.convert("RGB").getdata())


@pytest.mark.parametrize("rule", ["default_secret", "explicit_secret", "category", "keyword", "mandatory"])
def test_image_enforcement_when_client_opts_out(monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    rules: Final = {
        "default_secret": Privacy(),
        "explicit_secret": Privacy(rules={"SECRET": "block"}),
        "category": Privacy(rules={"SECRET": "off", "EMAIL": "block"}),
        "keyword": Privacy(rules={"SECRET": "off"}, keywords=(Keyword(rule_id="k", term="sample", action="block"),)),
        "mandatory": Privacy(
            rules={"SECRET": "off"}, keywords=(Keyword(rule_id="k", term="sample", mandatory=True, action="mask"),)
        ),
    }
    text: Final = "password=demo" if rule in {"default_secret", "explicit_secret"} else "sample@example.org"
    ocr: Final = gateway_files.LocalOCR(lambda _: (OcrLine(text, [(0, len(text), (40, 50, 250, 72))]),))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    data: Final = _picture_url().split(",")[1]
    result: Final = _checked_image(rules[rule], [{"type": "file", "file": {"filename": "pic.png", "file_data": data}}])
    if rule == "mandatory":
        assert not result.protected.blocked and result.protected.hits[0].action == "mask"
        assert result.messages and data not in result.messages[0].model_dump_json()
    else:
        assert result.protected.blocked and not result.messages and not result.protected.restore


@pytest.mark.parametrize("failure", ["ocr", "bounds"])
def test_required_image_scan_never_exposes_original_on_failure(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    def backend(_: object) -> tuple[OcrLine, ...]:
        if failure == "ocr":
            raise RuntimeError("unavailable")
        return (OcrLine("sample@example.org", ()),)

    monkeypatch.setattr(gateway_files, "local_ocr", lambda: gateway_files.LocalOCR(backend))
    with pytest.raises(HTTPException, match="local_ocr_unavailable" if failure == "ocr" else "image_redaction_failed"):
        _checked_image(Privacy(scope="all"), [{"type": "image_url", "image_url": {"url": _picture_url()}}])


@pytest.mark.asyncio
@pytest.mark.parametrize("forced", [True, False])
async def test_managed_image_reaches_the_model_with_only_the_required_ocr_passes(
    monkeypatch: pytest.MonkeyPatch, forced: bool
) -> None:
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
        LocalPresidioConfig,
        LocalPresidioDependencies,
        LocalPresidioGuardrail,
    )
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    scans: Final[list[int]] = []  # mutable-ok: count OCR invocations for this request

    def read(_: object) -> tuple[OcrLine, ...]:
        scans.append(1)
        return (OcrLine("public", [(0, 6, (40, 50, 100, 72))]),)

    monkeypatch.setattr(gateway_files, "local_ocr", lambda: gateway_files.LocalOCR(read))
    picture: Final[dict[str, object]] = {
        "type": "image_url",
        "image_url": {"url": _picture_url(text="public"), "detail": "auto"},
    }
    policy: Final = Privacy(
        scope="attachments" if forced else "user",
        rules={"ACCOUNT": "replace", "SECRET": "replace", "PUBLIC_KEY": "replace", "PRIVATE_KEY": "replace"},
    )
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False},
        "messages": [{"role": "user", "name": "owner", "content": [picture]}],
    }
    checked: Final = _checked_wire(policy, body, attachment_opt_in=True)
    data: Final[dict[str, object]] = {
        "litellm_call_id": "admitted",
        "messages": [m.model_dump(mode="json", exclude_none=True) for m in checked.messages],
    }
    guard: Final = LocalPresidioGuardrail(
        config=LocalPresidioConfig(pii_replace_enable="true", non_text_policy="redact"),
        dependencies=LocalPresidioDependencies(ocr_backend=read),
    )
    with gateway_placeholders((), managed_call="admitted"):
        await guard.async_pre_call_hook(data=data)
    assert scans == ([1] if forced else [])
    assert data["messages"] == [{"role": "user", "name": "owner", "content": [picture]}]


def _admission_store(
    changed: str | None,
    events: MutableSequence[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    optional_privacy: bool = False,
    fault: str | None = None,
    stored: Mapping[str, object] | None = None,
    blocks: MutableSequence[Mapping[str, object]] | None = None,
) -> PrismaAskPepioStore:
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from litellm import Router
    from litellm.litellm_core_utils.token_counter import token_counter
    from litellm.proxy import proxy_server

    endpoint: Final = "https://example.org/v1"
    deployment: Final = {
        "model_name": "demo",
        "litellm_params": {"model": "openai/demo", "api_base": endpoint, "api_key": "local"},
        "model_info": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[deployment]))
    monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "1")
    settings: Final[Mapping[str, object]] = {
        "privacy": {"scope": "user" if optional_privacy else "all", "rules": {"EMAIL": "mask"}},
        "preferences": {},
        "models": {
            "default": "demo",
            "models": [{"model": "demo", "name": "Demo", "provider_id": "p", "code": "demo"}],
        },
        "providers": {
            "items": [
                {
                    "provider_id": "p",
                    "name": "test",
                    "protocol": "openai",
                    "endpoint": endpoint,
                    "credential": "TEST_REF",
                }
            ]
        },
        **(stored or {}),
    }

    from prisma.errors import RawQueryError, TransactionExpiredError

    def lock_error() -> RawQueryError:
        return RawQueryError({"user_facing_error": {"meta": {"code": "55P03", "message": "busy"}}})

    async def execute(sql: str) -> int:
        assert sql.startswith("SET LOCAL lock_timeout")
        return 0

    async def query(sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        if "FOR UPDATE" in sql:
            events.append("lock")
            if fault == "busy" or (fault == "transient" and events.count("lock") == 1):
                raise lock_error()
            if fault == "other":
                raise RawQueryError({"user_facing_error": {"meta": {"code": "42P01", "message": "other"}}})
            return ()
        if "LiteLLM_SpendLogs" in sql:
            events.append("reconcile")
            return ()
        if "AskPepio_InstanceKeyBinding" in sql:
            owner: Final = {"member_id": "alice", "instance_id": "pc"}
            if changed == "identity" and "lock" in events:
                return ()
            return ({**owner, "source": {**owner, "agent_id": "agent", "request_id": "req"}},)
        if "AskPepio_GatewayRevision" in sql:
            resource: Final = "preferences" if str(args[1]).startswith("agent/") else str(args[1])
            if resource == "budgets":
                events.append("budget")
                return ()
            version: Final = 2 if resource == changed and "lock" in events else 1
            return ({"version": version, "payload": settings[resource]},)
        assert 'INSERT INTO "AskPepio_GatewayCall"' in sql
        if args[8] == "blocked":
            import json

            audit: Final = json.loads(str(args[11]))
            assert args[9] == 0 and audit["reason"] == "privacy_blocked" and audit["outbound_attempts"] == []
            if blocks is not None:
                blocks.append(audit)
            events.append(f"blocked:{args[0]}")
            return ({"call_id": args[0]},)
        if args[8] == "denied":
            import json

            assert args[0] == args[6] and args[9] == 0
            reason: Final = "managed_admission_busy" if fault == "busy" else "privacy_detector_unavailable"
            assert json.loads(str(args[11])) == {
                "reason": "invalid_privacy_settings" if stored else reason,
                "outbound_attempts": [],
            }
            events.append(f"denied:{args[6]}")
            return ({"call_id": args[0]},)
        events.append("record")
        if fault == "audit_lock":
            raise lock_error()
        if fault == "expired":
            raise TransactionExpiredError("expired")
        expected: Final = "mail@example.org" if optional_privacy else "[REDACTED]"
        assert args[8:10] == ("pending", 8 + 12 + token_counter(model="demo", text=expected) + 2 * 10)
        return ({"call_id": args[0]},)

    @asynccontextmanager
    async def transaction() -> AsyncIterator[SimpleNamespace]:
        events.append("begin")
        if changed == "pricing":
            monkeypatch.setenv("ASKPEPIO_USD_CNY_RATE", "2")
        try:
            yield SimpleNamespace(query_raw=query, execute_raw=execute)
        except (RawQueryError, TransactionExpiredError):
            events.append("rollback")
            raise
        events.append("commit")

    return PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=query, tx=transaction)))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["png", "pdf"])
@pytest.mark.parametrize("mixed", [True, False])
async def test_vision_credential_admission_commits_a_block_before_returning_an_id(
    monkeypatch: pytest.MonkeyPatch, kind: str, mixed: bool
) -> None:
    import base64
    import io
    import json

    import respx
    from PIL import Image

    import litellm
    from litellm.proxy.common_request_processing import proxy_exception_from_http_exception
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import attachment_vision, vision_pixels
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.guardrail import (
        LocalPresidioDependencies,
        LocalPresidioGuardrail,
    )
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
    from litellm.proxy.management_endpoints.askpepio.gateway_files import expand

    config: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": True,
            "non_text_policy": "redact",
            "attachment_vision": {
                "enabled": True,
                "base_url": "http://127.0.0.1:8093/v1",
                "api_key": "<API_KEY>",
                "endpoint_scope": "internal",
            },
        }
    )
    deps: Final = LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer())
    monkeypatch.setattr(litellm, "callbacks", [LocalPresidioGuardrail(config=config, dependencies=deps)])
    secret: Final = "-".join(("synthetic", "invalid", "marker"))
    scan: Final = vision_pixels.Scan(f"密 码：{secret}", ())
    monkeypatch.setattr(attachment_vision, "recognize", lambda *_: scan)
    events: Final[list[str]] = []  # mutable-ok: capture admission transaction boundaries
    blocks: Final[list[Mapping[str, object]]] = []  # mutable-ok: collect rejected ledger inserts
    policy: Final = {"scope": "all", "rules": {"EMAIL": "block", "SECRET": "mask"}}
    store: Final = _admission_store(None, events, monkeypatch, stored={"privacy": policy}, blocks=blocks)
    picture: Final = _picture_url()
    if kind == "pdf":
        pytest.importorskip("pypdfium2")
        buf = io.BytesIO()
        with Image.open(io.BytesIO(base64.b64decode(picture.partition(",")[2]))) as image:
            image.convert("RGB").save(buf, format="PDF")
        part = {
            "type": "file",
            "file": {"filename": "orders.pdf", "file_data": base64.b64encode(buf.getvalue()).decode()},
        }
    else:
        part = {"type": "image_url", "image_url": {"url": picture}}
    email: Final = "demo@example.org"
    parts: Final = [{"type": "text", "text": email if mixed else "核验附件"}, part]
    body: Final = {"model": "demo", "max_tokens": 10, "messages": [{"role": "user", "content": parts}]}
    fields, layout = expand(json.dumps(body).encode())
    with respx.mock as receiver, pytest.raises(HTTPException, match="privacy_blocked") as denied:
        await gateway_runtime.admit(store, "org", "bound", Chat.model_validate(fields), "context", layout=layout)
    assert denied.value.status_code == 403 and not receiver.calls
    failure: Final = proxy_exception_from_http_exception(denied.value, {})
    assert failure.headers and events[-2:] == [f"blocked:{failure.headers['X-Request-ID']}", "commit"]
    reasons: Final = [
        *([{"source": "body", "category": "EMAIL"}] if mixed else []),
        {"source": "attachment", "category": "SECRET"},
    ]
    assert failure.provider_specific_fields == {"privacy_block": {"reasons": reasons}}
    assert len(blocks) == 1 and blocks[0]["outcome"] == "blocked" and blocks[0]["count"] == len(reasons)
    assert email not in str(blocks) and secret not in str(blocks) and picture not in str(blocks)


@pytest.mark.asyncio
async def test_blocked_request_id_identifies_zero_dispatches_without_losing_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_request_processing import proxy_exception_from_http_exception

    events: Final[list[str]] = []  # mutable-ok: capture the committed call ID
    store: Final = _admission_store(None, events, monkeypatch, stored={"privacy": {"rules": {"EMAIL": "block"}}})
    chat: Final = Chat.model_validate(
        {"model": "demo", "max_tokens": 10, "messages": [{"role": "user", "content": "mail@example.invalid"}]}
    )
    with pytest.raises(HTTPException) as error:
        await gateway_runtime.admit(store, "org", "bound", chat, "context")
    failure: Final = proxy_exception_from_http_exception(error.value, {})
    assert failure.headers and events[-2:] == [f"blocked:{failure.headers['X-Request-ID']}", "commit"]
    assert error.value.status_code == 403
    assert failure.to_dict()["provider_specific_fields"] == {
        "privacy_block": {"reasons": [{"source": "body", "category": "EMAIL"}]}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_dispatch_audit_is_scoped_content_free_and_independent_of_spend(
    caplog: pytest.LogCaptureFixture, failure: bool
) -> None:
    import json
    from types import SimpleNamespace

    from litellm.llms.openai.chat_attempts import ChatAttempt

    writes: Final[list[tuple[object, ...]]] = []  # mutable-ok: observe the isolated audit write

    async def query(sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        assert 'UPDATE "AskPepio_GatewayCall" SET audit=jsonb_set' in sql
        assert "WHERE org_id=$1 AND call_id=$2" in sql and "usage" not in sql and "reserved" not in sql
        writes.append(args)
        if failure:
            raise RuntimeError("sensitive database detail")
        return ({"call_id": "call"},)

    store: Final = PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=query)))
    managed: Final = gateway_runtime.Managed("call", "demo", (), {"redacted": "private value"}, store, "bound", None)
    starts: Final = "2026-01-01T00:00:00+00:00"
    await managed.record_attempts("org", (ChatAttempt("retry", starts, 504), ChatAttempt("final", starts, 200)))
    assert len(writes) == 1 and writes[0][:2] == ("org", "call")
    assert json.loads(str(writes[0][2])) == [
        {"attempt_id": "retry", "started_at": starts, "http_status": 504},
        {"attempt_id": "final", "started_at": starts, "http_status": 200},
    ]
    assert ("event=managed_dispatch_audit_failed call_id=call" in caplog.text) == failure
    assert "sensitive database detail" not in caplog.text and "private value" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        {"privacy": {"scope": "invalid@example.invalid"}},
        {"privacy": {"members": {"alice": {"rules": {"EMAIL": "invalid@example.invalid"}}}}},
        {"preferences": {"body_opt_in": "invalid@example.invalid"}},
        {"privacy": ["invalid@example.invalid"]},
        {"preferences": "invalid@example.invalid"},
        {"preferences": None},
    ],
    ids=["scope", "member-rule", "preference", "policy-array", "preference-string", "preference-null"],
)
async def test_invalid_stored_privacy_settings_deny_without_reservation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stored: Mapping[str, object]
) -> None:
    from fastapi import Request

    events: Final[list[str]] = []  # mutable-ok: observe the only ledger write for this request
    store: Final = _admission_store(None, events, monkeypatch, stored=stored)
    monkeypatch.setattr(gateway_runtime, "runtime_store", lambda: store)
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    auth: Final = UserAPIKeyAuth(org_id="org", api_key="bound", metadata={"askpepio_instance_id": "pc"})
    raw: Final = (
        b'{"model":"demo","metadata":{"pii_replace":false},'
        b'"messages":[{"role":"user","content":"user@example.invalid"}]}'
    )

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw}

    request: Final = Request({"type": "http", "headers": [(b"x-askpepio-context", b"context")]}, receive)
    with pytest.raises(HTTPException) as error:
        await gateway_runtime.prepare(request, auth)
    assert (error.value.status_code, error.value.detail) == (403, "invalid_privacy_settings")
    assert error.value.headers and error.value.headers["X-Request-ID"]
    assert events == [f"denied:{error.value.headers['X-Request-ID']}"]
    assert gateway_runtime.current(request) is None
    assert "@example.invalid" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [None, "privacy", "identity"])
async def test_lock_recovery_revalidates_before_reserving_once(
    monkeypatch: pytest.MonkeyPatch, changed: str | None
) -> None:
    events: Final[list[str]] = []  # mutable-ok: transaction event log for one request
    store: Final = _admission_store(changed, events, monkeypatch, fault="transient")
    chat: Final = Chat.model_validate(
        {"model": "demo", "max_tokens": 10, "messages": [{"role": "user", "content": "mail@example.org"}]}
    )
    locked: Final = ["begin", "lock", "rollback", "begin", "lock"]
    if changed:
        with pytest.raises(HTTPException) as exc:
            await gateway_runtime.admit(store, "org", "bound", chat, "context")
        assert exc.value.status_code == (403 if changed == "identity" else 409)
        assert events == locked
        return
    result: Final = await gateway_runtime.admit(store, "org", "bound", chat, "context")
    assert result.messages[0].content == "[REDACTED]"
    assert events == [*locked, "reconcile", "budget", "record", "commit"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["busy", "audit_lock", "expired", "other"])
async def test_admission_timeouts_fail_closed_without_replaying_writes(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from fastapi import Request
    from prisma.errors import RawQueryError

    events: Final[list[str]] = []  # mutable-ok: transaction event log for one request
    store: Final = _admission_store(None, events, monkeypatch, fault=fault)
    monkeypatch.setattr(gateway_runtime, "runtime_store", lambda: store)
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    auth: Final = UserAPIKeyAuth(org_id="org", api_key="bound", metadata={"askpepio_instance_id": "pc"})
    raw: Final = b'{"model":"demo","max_tokens":10,"messages":[{"role":"user","content":"mail@example.org"}]}'

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw}

    request: Final = Request({"type": "http", "headers": []}, receive)
    if fault == "other":
        with pytest.raises(RawQueryError, match="other"):
            await gateway_runtime.prepare(request, auth)
        assert events == ["begin", "lock", "rollback"]
        return
    with pytest.raises(HTTPException) as error:
        await gateway_runtime.prepare(request, auth)
    assert error.value.status_code == 503 and error.value.headers and error.value.headers["X-Request-ID"]
    assert gateway_runtime.current(request) is None
    if fault == "busy":
        assert error.value.detail == "managed_admission_busy"
        assert events == ["begin", "lock", "rollback"] * 2 + [f"denied:{error.value.headers['X-Request-ID']}"]
        return
    assert error.value.detail == "managed_admission_timeout"
    assert events == ["begin", "lock", "reconcile", "budget", "record", "rollback"]


@pytest.mark.asyncio
async def test_detector_timeout_is_traceable_and_retry_keeps_input(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from fastapi import Request

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import (
        PiiDetector,
        RemotePresidioOnnxAnalyzer,
    )

    events: Final[list[str]] = []  # mutable-ok: capture the order of detection and admission
    store: Final = _admission_store(None, events, monkeypatch)
    monkeypatch.setattr(gateway_runtime, "runtime_store", lambda: store)
    monkeypatch.setenv("ASKPEPIO_GATEWAY_V2_ENABLED", "1")
    auth: Final = UserAPIKeyAuth(org_id="org", api_key="bound", metadata={"askpepio_instance_id": "pc"})
    raw: Final = b'{"model":"demo","max_tokens":10,"messages":[{"role":"user","content":"mail@example.org"}]}'

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw}

    request: Final = Request({"type": "http", "headers": []}, receive)

    def respond(req: httpx.Request) -> httpx.Response:
        assert b"mail@example.org" in req.content
        events.append("scan")
        if events.count("scan") == 1:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(200, json=[])

    url: Final = "https://analyzer.example.org"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        remote: Final = RemotePresidioOnnxAnalyzer(base_url=url, http_client=HTTPHandler(client=client), max_retries=0)
        detector: Final = PiiDetector(LocalPresidioConfig(remote_analyzer_url=url), analyzer=remote)
        monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
        with pytest.raises(HTTPException) as error:
            await gateway_runtime.prepare(request, auth)
        assert (error.value.status_code, error.value.detail) == (503, "privacy_detector_unavailable")
        assert error.value.headers and events == ["scan", f"denied:{error.value.headers['X-Request-ID']}"]
        assert gateway_runtime.current(request) is None
        admitted: Final = await gateway_runtime.prepare(request, auth)
        assert admitted and admitted.messages[0].content == "[REDACTED]"
        assert events.count("scan") == 2 and events.count("record") == 1


@pytest.mark.asyncio
async def test_managed_admission_attaches_detector_usage_after_request_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import secrets

    import respx

    import litellm
    from litellm.integrations.custom_guardrail import guardrail_log_entries
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import LocalPresidioConfig, LocalPresidioGuardrail

    endpoint: Final = "https://detector.example.org/v1"
    route: Final = {
        "enabled": True,
        "allow_external_text": True,
        "base_url": endpoint,
        "model": "private-detector",
        "api_key": secrets.token_hex(),
    }
    guard: Final = LocalPresidioGuardrail(config=LocalPresidioConfig.from_env({"text_llm": route}))
    monkeypatch.setattr(litellm, "callbacks", [guard])
    chat: Final = Chat.model_validate(
        {"model": "demo", "max_tokens": 10, "messages": [{"role": "user", "content": "mail@example.org"}]}
    )
    store: Final = _admission_store(None, [], monkeypatch)
    with respx.mock as provider:
        provider.post(endpoint + "/chat/completions").respond(
            json={
                "model": "private-detector",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"items":[["EMAIL","mail@example.org"]]}'}}
                ],
                "usage": {"total_tokens": 17},
            }
        )
        admitted: Final = await gateway_runtime.admit(store, "org", "bound", chat, "context")
    data: Final = dict(admitted.sanitized())
    admitted.publish_detector_metrics(data)
    (entry,) = guardrail_log_entries(data)
    assert entry["detection_method"] == "llm:private-detector"
    assert (entry["guardrail_usage"] or {})["llm_total_tokens"] == 17
    assert "mail@example.org" not in str(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [None, "privacy", "models", "providers", "preferences", "identity", "pricing"])
async def test_admission_checks_protected_text_before_lock_and_rejects_stale_settings(
    changed: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Sequence

    from litellm.litellm_core_utils.token_counter import token_counter
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import RecognizerResultProtocol
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    events: Final[list[str]] = []  # mutable-ok: observe worker and database ordering for one admission
    store: Final = _admission_store(changed, events, monkeypatch)

    class Analyzer:
        def analyze(
            self, *, text: str, language: str, score_threshold: float, entities: Sequence[str]
        ) -> Sequence[RecognizerResultProtocol]:
            events.append("pii")
            return RegexFallbackAnalyzer().analyze(
                text=text, language=language, score_threshold=score_threshold, entities=list(entities)
            )

    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=Analyzer())

    def count(*, model: str, text: str) -> int:
        events.append("tokens")
        assert text == "[REDACTED]"
        return token_counter(model=model, text=text)

    monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
    monkeypatch.setattr(gateway_runtime, "token_counter", count)

    chat: Final = Chat.model_validate(
        {"model": "demo", "max_tokens": 10, "messages": [{"role": "user", "content": "mail@example.org"}]}
    )
    if changed:
        with pytest.raises(HTTPException) as error:
            await gateway_runtime.admit(store, "org", "bound", chat, "context")
        expected: Final = (
            (403, "invalid_instance_or_context") if changed == "identity" else (409, "managed_policy_changed")
        )
        assert (error.value.status_code, error.value.detail) == expected
        assert events == ["pii", "tokens", "begin", "lock"]
        return
    managed: Final = await gateway_runtime.admit(store, "org", "bound", chat, "context")
    assert managed.messages[0].content == "[REDACTED]"
    assert events == ["pii", "tokens", "begin", "lock", "reconcile", "budget", "record", "commit"]


def _text_file(text: str) -> Mapping[str, object]:
    import base64

    return {"type": "file", "file": {"filename": "note.txt", "file_data": base64.b64encode(text.encode()).decode()}}


@pytest.mark.parametrize("fold", ["\n", " \r\n\t", "\u00a0\n\t", "\u202f\r\n\u3000", "\r", "\u2028"])
@pytest.mark.parametrize("swap", [True, False])
def test_folded_email_keeps_one_alias_in_files_body_and_history(fold: str, swap: bool) -> None:
    _assert_email_replay("@" + fold, swap)


@pytest.mark.parametrize("separator", [" @", "@ ", " @ ", "\t@\u00a0", "\u202f@\u3000", " @ \r\n\t"])
@pytest.mark.parametrize("swap", [True, False])
def test_spaced_email_keeps_one_alias_in_files_body_and_history(separator: str, swap: bool) -> None:
    _assert_email_replay(separator, swap)


def _assert_email_replay(separator: str, swap: bool) -> None:
    email: Final = "shift08@example.invalid"
    folded: Final = email.replace("@", separator)
    first, second = (email, folded) if swap else (folded, email)
    quantities: Final = "甲班开工 82 件，转乙班 19 件。乙班完成 11 件。"
    content: Final = [
        {"type": "text", "text": f"{quantities}交班联系 {first}。只写乙班还有多少件待办。"},
        _text_file(second),
    ]
    user: Final = {"role": "user", "content": content}
    again: Final = {"role": "user", "content": f"复核 {folded} 和 {email} 的交班记录。"}
    for turns in ([user], [user, {"role": "assistant", "content": "8 件"}, again]):
        checked = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": turns})
        result = checked.protected
        assert tuple(result.restore.values()) == (email,)
        alias = next(iter(result.restore))
        outbound = "\n".join(str(m.content) for m in checked.messages)
        assert "shift08" not in outbound and quantities in outbound
        assert outbound.count(alias) == (2 if len(turns) == 1 else 4)
        assert {h.source for h in result.hits} == {"body", "attachment"}
        assert not result.privacy_notice


@pytest.mark.parametrize("gap", [" ", " \n\t"])
def test_spaced_email_never_joins_fields_or_consumes_the_next_mailbox(gap: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import gateway_detector, mask_spend_texts

    prefix: Final = "order @" + gap
    suffix: Final = " / 8 件"
    text: Final = prefix + "first.last+qa @ example.invalid" + suffix
    parts: Final[tuple[tuple[Source, str], ...]] = (
        ("body", text),
        ("attachment", "order @ "),
        ("body", "example.invalid"),
    )
    result: Final = protect(parts, Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == ("first.last+qa@example.invalid",)
    assert result.texts == (prefix + next(iter(result.restore)) + suffix, "order @ ", "example.invalid")
    assert mask_spend_texts((text,), Privacy(), gateway_detector()) == (prefix + "[REDACTED]" + suffix,)
    blocked: Final = protect(parts, Privacy(rules={"EMAIL": "block"}), Preferences())
    assert blocked.blocked and not blocked.restore


@pytest.mark.parametrize("newline", ["\n", "\r", "\u2028"])
def test_email_wrap_is_local_to_one_field_and_obeys_mandatory_blocks(newline: str) -> None:
    text: Final = f"order@{newline}\u00a0{newline}example.invalid\ncontact@{newline}Status=review\nnext@"
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", text), ("attachment", "example.invalid"))
    assert protect(parts, Privacy(scope="all"), Preferences()).texts == (text, "example.invalid")
    body: Final = f"user@\u00a0{newline}example.invalid"
    blocked: Final = protect((("body", body),), Privacy(rules={"EMAIL": "block"}), Preferences())
    assert blocked.blocked and not blocked.restore


@pytest.mark.parametrize("local", ["first.last", "first.last+qa"])
@pytest.mark.parametrize("fold", ["", "\n", "\u00a0\r\n\t", "\r", "\u2028"])
def test_email_wrap_cannot_expose_the_next_mailbox_as_a_domain(local: str, fold: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import gateway_detector, mask_spend_texts

    prefix: Final = "仓位 Z9\norder@\r\n\t"
    suffix: Final = "\n批次 B7"
    email: Final = local + "@example.invalid"
    text: Final = prefix + email.replace("@", "@" + fold) + suffix
    content: Final = [{"type": "text", "text": text}, _text_file(text)]
    turns: Final = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": "8 件"},
        {"role": "user", "content": "复核 " + email},
    ]
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": turns})
    assert tuple(checked.protected.restore.values()) == (email,)
    alias: Final = next(iter(checked.protected.restore))
    outbound: Final = "\n".join(str(m.content) for m in checked.messages)
    assert local not in outbound and outbound.count(alias) == 3
    assert outbound.count(prefix + alias + suffix) == 2
    assert mask_spend_texts((text,), Privacy(), gateway_detector()) == (prefix + "[REDACTED]" + suffix,)


@pytest.mark.parametrize("fold", ["", "\n"])
def test_dangling_at_after_a_complete_email_keeps_the_mailbox_protected(fold: str) -> None:
    email: Final = "shift@example.invalid"
    text: Final = email.replace("@", "@" + fold) + "@"
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == (email,)
    assert result.texts == (next(iter(result.restore)) + "@",)


def _workflow_after_l4(checked: _Checked) -> tuple[str, ...]:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.protocol_adapter import redact_and_verify_l4_secrets

    assert not checked.protected.blocked and checked.messages
    messages: Final = [message.model_dump(exclude_none=True) for message in checked.messages]
    redact_and_verify_l4_secrets({"messages": messages}, LocalPresidioConfig(), call_type="acompletion")
    return tuple(str(message["content"]) for message in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("attachment", [True, False])
@pytest.mark.parametrize("mode", ["block", "mask"])
@pytest.mark.parametrize("separator", ["；", "；\n", ";\r\n\t"])
async def test_workflow_account_requires_authorized_restore(attachment: bool, mode: str, separator: str) -> None:
    account: Final = "Northstar-OPS-19"
    record: Final = f"Account={account}{separator}Status=待复核"
    content: Final = (
        [_text_file(record), {"type": "text", "text": "只写账号和状态。"}]
        if attachment
        else f"附件摘录：{record}。只写账号和状态。"
    )
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"ACCOUNT": mode}})
    checked: Final = _checked_wire(policy, body)
    result: Final = checked.protected
    assert not result.blocked and not result.tool_restore
    assert tuple(result.restore.values()) == (account,)
    alias: Final = next(iter(result.restore))
    protected_record: Final = record.replace(account, alias)
    assert protected_record in result.texts[0] and account not in result.texts[0]
    assert result.hits[0].source == ("attachment" if attachment else "body")
    assert result.hits[0].rule_id == "BUSINESS_ACCOUNT" and result.hits[0].action == "replace"
    outbound: Final = _workflow_after_l4(checked)
    assert outbound == tuple(str(message.content) for message in checked.messages)
    assert protected_record.replace("Account=", "业务账号标识=") in outbound[0] and account not in str(outbound)
    for key in ("active", "disabled"):
        managed = gateway_runtime.Managed(
            "call", "demo", checked.messages, result.restore, _restoration_store(), key, None
        )
        assert await managed.display(f"{alias} 待复核") == f"{account if key == 'active' else alias} 待复核"


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [True, False])
async def test_workflow_projection_distinguishes_the_account_from_the_file_author(first: bool) -> None:
    value: Final = "Sample-OPS-42"
    attachment: Final = _text_file(f"Author=QA\nAccount={value}；Status=待复核")
    prompt: Final = {"type": "text", "text": "只写账号和状态。"}
    content: Final = [attachment, prompt] if first else [prompt, attachment]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    checked: Final = _checked_wire(Privacy(scope="all"), body)
    assert tuple(checked.protected.restore.values()) == (value,)
    alias: Final = next(iter(checked.protected.restore))
    position: Final = 0 if first else 1
    assert checked.protected.texts[position] == f"note.txt\nAuthor=QA\nAccount={alias}；Status=待复核"
    outbound: Final = _workflow_after_l4(checked)
    assert outbound[position] == f"note.txt\nAuthor=QA\n业务账号标识={alias}；Status=待复核"
    assert outbound[1 - position] == prompt["text"] and value not in str(outbound)
    managed: Final = gateway_runtime.Managed(
        "call", "demo", checked.messages, checked.protected.restore, _restoration_store(), "active", None
    )
    await _assert_checked_reply(managed, f"账号：{alias}\n状态：待复核", f"账号：{value}\n状态：待复核")
    assert await managed.display("账号：QA\n状态：待复核") == "账号：QA\n状态：待复核"


@pytest.mark.asyncio
async def test_workflow_projection_keeps_repeated_owners_and_requires_a_complete_alias() -> None:
    first: Final = "Sample-OPS-42"
    second: Final = "Sample-OPS-43"
    record: Final = f"aCcOuNt = {first}；Status=待复核\nAccount={second}; Status=已确认"
    repeat: Final = f"ACCOUNT={first}；Status=待处理"
    content: Final = [{"type": "text", "text": record}, _text_file(repeat)]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    checked: Final = _checked_wire(Privacy(scope="all"), body)
    aliases: Final = {value: alias for alias, value in checked.protected.restore.items()}
    assert set(aliases) == {first, second} and aliases[first] != aliases[second]
    left, right = _workflow_after_l4(checked)
    assert left == f"业务账号标识 = {aliases[first]}；Status=待复核\n业务账号标识={aliases[second]}; Status=已确认"
    assert right.endswith(f"业务账号标识={aliases[first]}；Status=待处理")
    managed: Final = gateway_runtime.Managed(
        "call", "demo", checked.messages, checked.protected.restore, _restoration_store(), "active", None
    )
    answer: Final = f"{aliases[second]} 已确认，{aliases[first]} 待复核"
    await _assert_checked_reply(managed, answer, f"{second} 已确认，{first} 待复核")
    for partial in ("待复核", "[REDACTED:LOGIN_ACCOUNT]", aliases[first][:-1], aliases[first].upper()):
        assert await managed.display(partial) == partial


@pytest.mark.parametrize("kind", ["text", "file", "inline"])
def test_workflow_projection_survives_attachment_only_policy(kind: str) -> None:
    value: Final = "Sample-OPS-42"
    record: Final = f"Account={value}；Status=待复核"
    inline: Final = f'<file name="note.txt" mime="text/plain">{record}</file>'
    content: Final = [_text_file(record)] if kind == "file" else inline if kind == "inline" else record
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    checked: Final = _checked_wire(Privacy(scope="attachments"), body)
    assert tuple(checked.protected.restore.values()) == (value,)
    alias: Final = next(iter(checked.protected.restore))
    projected: Final = f"业务账号标识={alias}；Status=待复核"
    expected: Final = {"inline": inline.replace(record, projected), "file": "note.txt\n" + projected, "text": projected}
    assert _workflow_after_l4(checked) == (expected[kind],)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["body", "attachment", "inline"])
@pytest.mark.parametrize("body_on", [False, True])
@pytest.mark.parametrize("file_on", [False, True])
async def test_workflow_classification_is_independent_of_source_choices(
    source: str, body_on: bool, file_on: bool
) -> None:
    account: Final = "Northstar-OPS-19"
    record: Final = f"Account={account}；Status=待复核"
    sample: Final = f"Author=QA\n{record}"
    content: Final = {
        "body": sample,
        "attachment": [_text_file(sample)],
        "inline": f'<file name="note.txt" mime="text/plain">{record}</file>',
    }[source]
    prefs: Final = {"pii_replace_body": body_on, "pii_replace_attachment": file_on}
    body: Final = {"model": "demo", "metadata": prefs, "messages": [{"role": "user", "content": content}]}
    checked: Final = _checked_wire(Privacy(rules={"ACCOUNT": "block", "SECRET": "block"}), body)
    result: Final = checked.protected
    assert not result.blocked and not result.tool_restore and tuple(result.restore.values()) == (account,)
    assert [(h.source, h.rule_id, h.action) for h in result.hits] == [
        ("body" if source == "body" else "attachment", "BUSINESS_ACCOUNT", "replace")
    ]
    alias: Final = next(iter(result.restore))
    outbound: Final = _workflow_after_l4(checked)
    assert account not in str(outbound) and f"业务账号标识={alias}；Status=待复核" in outbound[0]
    managed: Final = gateway_runtime.Managed(
        "call", "demo", checked.messages, result.restore, _restoration_store(), "active", None
    )
    assert await managed.display(f"{alias}｜待复核") == f"{account}｜待复核"


@pytest.mark.parametrize("source", ["body", "attachment", "inline"])
@pytest.mark.parametrize("prefix", ["登录凭据：", "Username:", "Login: "])
def test_mandatory_only_login_guard_rejects_workflow_shapes(source: str, prefix: str) -> None:
    record: Final = "Account=Northstar-OPS-19；Status=待复核"
    content: Final = {
        "body": prefix + record,
        "attachment": [{"type": "text", "text": prefix}, _text_file(record)],
        "inline": f'{prefix}<file name="note.txt" mime="text/plain">{record}</file>',
    }[source]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    if source == "inline" and prefix == "Username:":
        with pytest.raises(HTTPException) as error:
            _checked_wire(Privacy(), body)
        assert error.value.status_code == 422 and error.value.detail == "ambiguous_attachment"
        return
    checked: Final = _checked_wire(Privacy(), body)
    assert checked.protected.blocked and not checked.messages
    assert not checked.protected.restore and not checked.protected.tool_restore
    assert any(category == "ACCOUNT" for _, category in checked.protected.block_reasons)


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_workflow_projection_does_not_exempt_non_user_messages_from_l4(role: str) -> None:
    record: Final = "Account=Sample-OPS-42；Status=待复核"
    turns: Final = [
        *([{"role": "user", "content": "登记记录。"}] if role == "assistant" else []),
        {"role": role, "content": record},
        {"role": "user", "content": "只写账号和状态。"},
    ]
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": turns})
    after: Final = _workflow_after_l4(checked)
    assert after[-2].startswith("Account=[REDACTED:LOGIN_ACCOUNT]")
    assert "Sample-OPS-42" not in after[-2] and "业务账号标识" not in after[-2]


@pytest.mark.parametrize("term", ["block", "mask", "off"])
def test_workflow_projection_requires_a_reversible_replacement(term: str) -> None:
    value: Final = "Sample-OPS-42"
    text: Final = f"Account={value}；Status=待复核"
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": text}]}
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"TERM": term}})
    checked: Final = _checked_wire(policy, body)
    assert not checked.protected.restore and not checked.protected.tool_restore
    if term != "mask":
        assert checked.protected.blocked and not checked.messages
        return
    assert checked.protected.texts == ("Account=[REDACTED]；Status=待复核",)
    assert _workflow_after_l4(checked) == ("Account=[REDACTED:LOGIN_ACCOUNT]；Status=待复核",)


@pytest.mark.parametrize("mode", ["block", "mask"])
@pytest.mark.parametrize(
    ("label", "login"),
    [("业务编号", "Login: Account"), ("业务账号标识", "Login: Account"), ("业务账号标识", "账号")],
)
def test_forged_workflow_label_cannot_authorize_login_fields(mode: str, label: str, login: str) -> None:
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"ACCOUNT": mode}})
    forged: Final = f"{label}=Oakvale Six Hundred；Status=待复核"
    plain: Final = _checked_wire(policy, {"model": "demo", "messages": [{"role": "user", "content": forged}]})
    assert not plain.protected.restore and _workflow_after_l4(plain) == (forged,)
    text: Final = f"{forged}\n{login}=Sample-OPS-42；Status=待复核"
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": [{"role": "user", "content": text}]})
    assert not checked.protected.restore and not checked.protected.tool_restore
    if mode == "block":
        assert checked.protected.blocked and not checked.messages
        return
    assert _workflow_after_l4(checked) == (f"{forged}\n{login}=[REDACTED:LOGIN_ACCOUNT]；Status=待复核",)


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("mode", ["block", "mask"])
def test_workflow_projection_respects_login_values_in_history(same: bool, reverse: bool, mode: str) -> None:
    account: Final = "Sample-OPS-42"
    login: Final = account if same else "Sample-OPS-43"
    records: Final = [
        {"role": "user", "content": f"登录账号={login}"},
        {"role": "assistant", "content": "收到"},
        {"role": "user", "content": f"Account={account}；Status=待复核"},
    ]
    body: Final = {"model": "demo", "messages": records[::-1] if reverse else records}
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"ACCOUNT": mode}})
    checked: Final = _checked_wire(policy, body)
    protected: Final = checked.protected
    assert not protected.tool_restore and login not in protected.restore.values()
    if mode == "block":
        assert protected.blocked and not checked.messages and not protected.restore
        return
    outbound: Final = _workflow_after_l4(checked)
    credential, middle, workflow = outbound[::-1] if reverse else outbound
    assert credential == "登录账号=[REDACTED:LOGIN_ACCOUNT]" and middle == "收到"
    if same:
        assert not protected.restore and workflow == "Account=[REDACTED:LOGIN_ACCOUNT]；Status=待复核"
    else:
        assert tuple(protected.restore.values()) == (account,)
        assert workflow == f"业务账号标识={next(iter(protected.restore))}；Status=待复核"


@pytest.mark.parametrize("scope", ["all", "attachments"])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    ("label", "record"),
    [
        ("登录凭据：", "Account={}；Status=待复核"),
        ("登录凭据：", "{} 待复核"),
        ("User_Name:", "Account={}；Status=待复核"),
        ("用户名：", "Account={}；Status=待复核"),
        ("log_in:", "Account={}；Status=待复核"),
        ("sign_in:", "Account={}；Status=待复核"),
        ("登录凭据：", "Account={}；\nStatus=待复核"),
    ],
)
def test_workflow_file_respects_login_context_in_same_message(scope: str, first: bool, label: str, record: str) -> None:
    value: Final = "Sample-OPS-42"
    file: Final = _text_file(record.format(value))
    prompt: Final = {"type": "text", "text": label}
    content: Final = [file, prompt] if first else [prompt, file]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": content}]}
    blocked: Final = _checked_wire(Privacy.model_validate({"scope": scope}), body).protected
    assert blocked.blocked and not blocked.restore and blocked.block_reasons == (("attachment", "ACCOUNT"),)
    policy: Final = Privacy.model_validate({"scope": scope, "rules": {"ACCOUNT": "mask"}})
    masked: Final = _checked_wire(policy, body).protected
    assert not masked.blocked and not masked.restore and not masked.tool_restore
    assert value not in str(masked.texts) and record.format("[REDACTED]") in masked.texts[0 if first else 1]


def test_workflow_ocr_respects_login_context_in_same_message() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    messages: Final = (Message(role="user", content="登录凭据："), Message(role="user", content="attachment.png"))
    result, _, _ = protect_chat(
        messages,
        None,
        ("body", "attachment"),
        Privacy(scope="all"),
        Preferences(),
        ("Account=Sample-OPS-42；Status=待复核",),
        message_indexes=(0, 0),
        image_positions=(1,),
    )
    assert result.blocked and not result.restore and result.block_reasons == (("attachment", "ACCOUNT"),)


def test_workflow_file_ignores_login_context_from_an_earlier_message() -> None:
    value: Final = "Sample-OPS-42"
    record: Final = f"Account={value}；Status=待复核"
    turns: Final = [
        {"role": "user", "content": "登录凭据请勿转发。"},
        {"role": "assistant", "content": "收到"},
        {"role": "user", "content": [_text_file(record), {"type": "text", "text": "只写账号和状态。"}]},
    ]
    result: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": turns}).protected
    assert not result.blocked and tuple(result.restore.values()) == (value,)
    assert value not in str(result.texts)


@pytest.mark.parametrize(
    "label", ["Author: QA", "AUTHOR：QA", "Author=QA", "Author = QA", "用户名单", "用户名称", "邮箱用户名末字母"]
)
def test_workflow_metadata_is_not_an_authentication_instruction(label: str) -> None:
    value: Final = "Sample-OPS-42"
    text: Final = f"{label}\nAccount={value}；Status=待复核"
    result: Final = protect((("attachment", text),), Privacy(scope="all"), Preferences())
    assert not result.blocked and tuple(result.restore.values()) == (value,)
    assert result.texts == (text.replace(value, next(iter(result.restore))),)


@pytest.mark.parametrize("mode", ["block", "mask"])
@pytest.mark.parametrize("scope", ["all", "attachments"])
@pytest.mark.parametrize("padding", ["", "\n"])
def test_inline_workflow_uses_file_boundaries(scope: str, mode: str, padding: str) -> None:
    value: Final = "Sample-OPS-42"
    record: Final = f"Account={value}；Status=待复核"
    text: Final = f'只写账号和状态。\n<file name="note.txt" mime="text/plain">{padding}{record}{padding}</file>'
    policy: Final = Privacy.model_validate({"scope": scope, "rules": {"ACCOUNT": mode}})
    result: Final = protect((("body", text),), policy, Preferences())
    assert not result.blocked and tuple(result.restore.values()) == (value,)
    assert result.texts == (text.replace(value, next(iter(result.restore))),)
    assert [(hit.source, hit.action) for hit in result.hits] == [("attachment", "replace")]


@pytest.mark.parametrize(
    "template",
    [
        '登录凭据：<file name="a.txt">{}</file>',
        '<file name="a.txt">Login: {}</file>',
        '<file name="a.txt">{}</file>\n密码=<PASSWORD>',
        "<other>{}。</other>",
    ],
)
def test_inline_workflow_cannot_override_login_context(template: str) -> None:
    value: Final = "Sample-OPS-42"
    text: Final = template.format(f"Account={value}；Status=待复核")
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", text),)
    assert protect(parts, Privacy(scope="all"), Preferences()).blocked
    policy: Final = Privacy(scope="all", rules={"ACCOUNT": "mask", "SECRET": "mask"})
    masked: Final = protect(parts, policy, Preferences())
    assert not masked.restore and value not in masked.texts[0] and "[REDACTED]" in masked.texts[0]


@pytest.mark.parametrize(
    "template",
    [
        "Account={}",
        "登录账号={}；Status=待复核",
        "username={}；Status=待复核",
        "Login: Account={}；Status=待复核",
        "Authentication: Account={}；Status=待复核",
        "Authorization: Account={}；Status=待复核",
        "Author: QA\nLogin: Account={}；Status=待复核",
        "Account={}；Status=待复核\n密码=<PASSWORD>",
        "Account={}；Status=active",
        "Account={}\nStatus=待复核",
        "Account={}；\n\nStatus=待复核",
        "Account={}；\nStatus=active",
        "用户名：\nAccount={}；Status=待复核",
        "User_Name:\nAccount={}；Status=待复核",
        "log_in:\nAccount={}；Status=待复核",
        "sign_in:\nAccount={}；Status=待复核",
    ],
)
def test_login_fields_remain_irreversible_even_with_workflow_identifiers(template: str) -> None:
    value: Final = "Sample-OPS-42"
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", template.format(value)),)
    assert protect(parts, Privacy(scope="all"), Preferences()).blocked
    mask: Final = Privacy(scope="all", rules={"ACCOUNT": "mask", "SECRET": "mask"})
    result: Final = protect(parts, mask, Preferences())
    assert not result.blocked and not result.restore and not result.tool_restore
    assert value not in result.texts[0] and "[REDACTED]" in result.texts[0]


def test_workflow_records_keep_distinct_owners_and_respect_stricter_term_rules() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    records: Final = (
        "Account=Sample-OPS-17; Status=待复核；负责人 @Sim_QA_071\n"
        "Account=Sample-OPS-18; Status=已确认；负责人 @Sim_QA_072\n"
        "Account=Sample-OPS-17; Status=待处理；41 套"
    )
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", records),)
    result: Final = protect(parts, Privacy(scope="all"), Preferences())
    assert set(result.restore.values()) == {"Sample-OPS-17", "Sample-OPS-18"}
    assert "Sample-OPS" not in result.texts[0] and "41 套" in result.texts[0]
    assert restore_sensitive_text(result.texts[0], result.restore) == records
    assert protect(parts, Privacy(scope="all", rules={"TERM": "block"}), Preferences()).blocked
    masked: Final = protect(parts, Privacy(scope="all", rules={"TERM": "mask"}), Preferences())
    assert not masked.restore and masked.texts[0].count("[REDACTED]") == 3


@pytest.mark.parametrize("source", ["body", "attachment"])
def test_business_fields_cover_unlabeled_changes_and_team_without_ner(source: Source) -> None:
    text: Final = "青栈展务仓储组 待处理\nRiver-OPS-71 待复核，改为 River-OPS-72 已确认"
    fields: Final = ((source, text),)
    result: Final = protect(fields, Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == ("青栈展务仓储组", "River-OPS-71", "River-OPS-72")
    assert "River" not in result.texts[0] and "仓储组" not in result.texts[0]
    assert "待复核，改为" in result.texts[0] and result.texts[0].endswith("已确认")
    assert protect(fields, Privacy(rules={"TERM": "block"}), Preferences()).blocked
    assert protect(fields, Privacy(rules={"ORGANIZATION": "block"}), Preferences()).blocked
    masked: Final = Privacy(scope="all", rules={"TERM": "mask", "ORGANIZATION": "mask"})
    assert protect(fields, masked, Preferences()).texts == (
        "[REDACTED] 待处理\n[REDACTED] 待复核，改为 [REDACTED] 已确认",
    )


def test_business_fields_respect_scope_and_credential_policies() -> None:
    text: Final = "River-OPS-71 待复核"
    fields: Final[tuple[tuple[Source, str], ...]] = (("body", text),)
    assert protect(fields, Privacy(), Preferences()).texts == (text,)
    assert protect(fields, Privacy(scope="all", rules={"TERM": "off"}), Preferences()).texts == (text,)
    assert protect((("body", "Login: Account=" + text),), Privacy(scope="all"), Preferences()).blocked
    ordinary: Final = "请解释如何分组。订单 Q73，库存 7 套。"
    assert protect((("body", ordinary),), Privacy(scope="all"), Preferences()).texts == (ordinary,)


def test_contact_instructions_survive_repeated_emails_and_multiple_domains() -> None:
    labels: Final = (
        "原地址是",
        "备选是",
        "抄送给",
        "密送给",
        "请将",
        "邮箱",
        "请记住测试收件人",
        "把收件人改为",
        "请记下",
    )
    email: Final = "qa99@example.org"
    text: Final = "，".join(label + email for label in labels) + "。保留联系方式：请联系王小明。"
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    aliases: Final = {v: k for k, v in result.restore.items()}
    assert set(aliases) == {email, "王小明"}
    assert result.texts == (text.replace(email, aliases[email]).replace("王小明", aliases["王小明"]),)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "all"])
@pytest.mark.parametrize(
    ("phone", "mailbox", "quantity"),
    [("+1 202-555-0147", "packets9m", 58), ("13874260000", "orders7x", 43), ("13800008246", "delivery", 37)],
)
async def test_contact_puzzle_protects_model_input_without_rewriting_instructions(
    scope: str, phone: str, mailbox: str, quantity: int
) -> None:
    email: Final = f"{mailbox}@example.invalid"
    instruction: Final = "不使用工具或联系任何人。"
    prompt: Final = (
        f"{instruction}收货电话 {phone}，邮箱 {email}，灯架 {quantity} 套。"
        "只返回数量、电话中从右数第 5 到 8 位这四个数字按原顺序相加的算式和结果，以及邮箱用户名倒数第 2 个字符。"
    )
    body: Final = {
        "model": "demo",
        "messages": [{"role": "user", "content": prompt}],
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
    }
    checked: Final = _checked_wire(Privacy.model_validate({"scope": scope}), body)
    assert not checked.protected.restore and not checked.protected.privacy_notice
    assert checked.protected.hidden_checks == {"PHONE", "EMAIL"}
    masked: Final = prompt.replace(phone, "不可见").replace(email, "不可见")
    managed: Final = _check_request(checked)
    assert managed.sanitized()["messages"] == [{"role": "user", "content": masked}]
    assert await managed.display(f"{quantity} 套，1 + 2 + 3 + 4 = 10，c") == f"{quantity} 套，不可见，不可见"


def _check_request(checked: _Checked) -> gateway_runtime.Managed:
    return gateway_runtime.Managed(
        "call",
        "demo",
        checked.messages,
        checked.protected.restore,
        _restoration_store(),
        "disabled",
        None,
        hidden_checks=checked.protected.hidden_checks,
        reply_fields=checked.protected.reply_fields,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [True, False])
@pytest.mark.parametrize(
    ("guessed", "expected"),
    [
        ("13 台\n19\nc", "13 台\n不可见\n不可见"),
        ("13\n19\nc", "13 台\n不可见\n不可见"),
        ("12\n19\nc", "12\n不可见\n不可见"),
        ("13 套\n19\nc", "13 套\n不可见\n不可见"),
        ("13 台 | 19 | c", "13 台 | 不可见 | 不可见"),
        ("13 台\n校验和 19\n末字母 c", "13 台\n校验和 不可见\n末字母 不可见"),
        ("数量 13 台；校验和=19；末字母=c", "数量 13 台；校验和=不可见；末字母=不可见"),
        (
            "数量：13 台\n**校验和**：19\n**末字母**：c",
            "数量：13 台\n**校验和**：不可见\n**末字母**：不可见",
        ),
        (
            "**数量：** 13 台\n**校验和：** 19\n**末字母：** c",
            "**数量：** 13 台\n**校验和：** 不可见\n**末字母：** 不可见",
        ),
        (
            "13 台\n**校验和**：**19**\n**末字母**：**c**",
            "13 台\n**校验和**：**不可见**\n**末字母**：**不可见**",
        ),
        (
            "**数量**：13\n**校验和**：19\n**末字母**：c",
            "**数量**：13 台\n**校验和**：不可见\n**末字母**：不可见",
        ),
        (
            "__数量__：13\n__校验和__：19\n__末字母__：c",
            "__数量__：13 台\n__校验和__：不可见\n__末字母__：不可见",
        ),
        ("数量：13 台 | 库存：19 | 批次：c", "数量：13 台 | 库存：19 | 批次：c"),
        ("数量：13 台，校验和：19，末字母：c", "数量：13 台，校验和：不可见，末字母：不可见"),
        ("13 台，校验和: 19；末字符: c。", "13 台，校验和: 不可见；末字符: 不可见。"),
        ("13 台，校验和：19，邮箱用户名末字母：c", "13 台，校验和：不可见，邮箱用户名末字母：不可见"),
        ("电话销售数量：19 台，邮箱采购批次：B7", "电话销售数量：19 台，邮箱采购批次：B7"),
        ("数量：13 台，电话末四位：0187，邮箱倒数第2位：x", "数量：13 台，电话末四位：不可见，邮箱倒数第2位：不可见"),
        ("13 台\n\n19\n\nc", "13 台\n\n不可见\n\n不可见"),
        ("**13 台**\n**19**\n**c**", "**13 台**\n**不可见**\n**不可见**"),
        ("- 13 台\n- 19\n- c", "- 13 台\n- 不可见\n- 不可见"),
        ("1. 13 台\n2. 19\n3. c", "1. 13 台\n2. 不可见\n3. 不可见"),
        ("13 台  \n19  \nc  ", "13 台  \n不可见  \n不可见  "),
        ("* 13 台\r\n* **4 + 9 = 13**  \r\n* **z**", "* 13 台\r\n* **不可见**  \r\n* **不可见**"),
        ("- 13 台\n- 库存：19\n- 批次：c", "- 13 台\n- 库存：19\n- 批次：c"),
        (
            "库存：24 件\r\n数量：13 台\r\n校验和：19\r\n末字母：c\r\n批次：Z19",
            "库存：24 件\r\n数量：13 台\r\n校验和：不可见\r\n末字母：不可见\r\n批次：Z19",
        ),
        ("数量：13 台\n库存：19 件\n批次：c", "数量：13 台\n库存：19 件\n批次：c"),
        (
            "数量：13 台\n电话末四位数字之和：19\n邮箱用户名末字母：c",
            "数量：13 台\n电话末四位数字之和：不可见\n邮箱用户名末字母：不可见",
        ),
        (
            "|数量|电话末四位数字之和|邮箱用户名末字母|\n|---|---|---|\n|13 台|19|c|",
            "|数量|电话末四位数字之和|邮箱用户名末字母|\n|---|---|---|\n|13 台|不可见|不可见|",
        ),
        (
            "邮箱用户名末字母 | 数量 | 电话校验和\r\n:--- | ---: | :---:\r\nc | 13 台 | 19\r\nd | 7 台 | 11\r\n",
            "邮箱用户名末字母 | 数量 | 电话校验和\r\n:--- | ---: | :---:\r\n不可见 | 13 台 | 不可见\r\n不可见 | 7 台 | 不可见\r\n",
        ),
        (
            "|字段|结果|\n|---|---|\n|数量|13 台|\n|电话校验和|19|\n|邮箱末字母|c|",
            "|字段|结果|\n|---|---|\n|数量|13 台|\n|电话校验和|不可见|\n|邮箱末字母|不可见|",
        ),
    ],
    ids=[
        "lines",
        "lines-missing-unit",
        "lines-other-quantity",
        "lines-other-unit",
        "pipe-separator",
        "space-delimited-labels",
        "equals-delimited-labels",
        "bold-labels",
        "bold-labels-with-separator",
        "bold-labels-and-values",
        "bold-labels-missing-unit",
        "underscore-labels-missing-unit",
        "pipe-business-fields",
        "compact-short-labels",
        "compact-mixed-separators",
        "compact-mixed-labels",
        "ordinary-business-labels",
        "short-derived-labels",
        "paragraphs",
        "bold",
        "bullets",
        "numbered",
        "hard-breaks",
        "mixed-markdown",
        "stock-list",
        "short-labels",
        "other-fields",
        "labeled",
        "table",
        "reordered-columns",
        "vertical",
    ],
)
async def test_protected_checks_hide_guesses_before_streaming_or_restoring(
    history: bool, guessed: str, expected: str
) -> None:
    import json
    from collections.abc import AsyncGenerator

    from litellm.types.utils import ModelResponse

    facts: Final = "售后单 N12 计划更换 13 台。回访电话 +1 202-555-0187，邮箱 qa12z@example.invalid。"
    question: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。字段不可见就写不可见，不猜。"
    messages: Final = (
        [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": question},
        ]
        if history
        else [{"role": "user", "content": facts + question}]
    )
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages})
    managed: Final = _check_request(checked)
    assert managed.needs_restoration and not managed.restore
    assert "13 台。回访电话 不可见，邮箱 不可见。" in str(managed.messages[0].content)
    assert await managed.display(guessed) == expected
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": guessed}}])
    visible: Final = await managed.restored(response)
    assert visible.model_dump()["choices"][0]["message"]["content"] == expected
    assert response.model_dump()["choices"][0]["message"]["content"] == guessed

    async def chunks() -> AsyncGenerator[str, None]:
        for char in guessed:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": char}}]}) + "\n\n"
        yield 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    events: Final = [event async for event in managed.stream(chunks())]
    assert events[-1] == "data: [DONE]\n\n"
    assert "".join(json.loads(e[5:])["choices"][0]["delta"].get("content", "") for e in events[:-1]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [True, False])
@pytest.mark.parametrize("off", ["EMAIL", "PHONE"])
@pytest.mark.parametrize(
    "template",
    [
        "13 台\n{}\n{}",
        "13 台\n校验和：{}\n末字母：{}",
        "13 台\n**校验和**：{}\n**末字母**：{}",
        "13 台 | {} | {}",
    ],
    ids=["lines", "labels", "bold-labels", "pipe-separator"],
)
async def test_protected_checks_hide_only_the_configured_field(history: bool, off: str, template: str) -> None:
    facts: Final = "计划更换 13 台。回访电话 +1 202-555-0187，邮箱 qa12e@example.invalid。"
    question: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。字段不可见就写不可见，不猜。"
    messages: Final = (
        [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": question},
        ]
        if history
        else [{"role": "user", "content": facts + question}]
    )
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {off: "off"}})
    managed: Final = _check_request(_checked_wire(policy, {"model": "demo", "messages": messages}))
    outbound: Final = str(managed.messages[0].content)
    assert ("qa12e@example.invalid" in outbound) == (off == "EMAIL")
    assert ("202-555-0187" in outbound) == (off == "PHONE")
    expected: Final = template.format("不可见", "e") if off == "EMAIL" else template.format("16", "不可见")
    await _assert_checked_reply(managed, template.format("16", "e"), expected)
    unrelated: Final = template.format("库存：16 件", "批次：e")
    await _assert_checked_reply(managed, unrelated, unrelated)


@pytest.mark.asyncio
async def test_only_protected_checks_are_hidden_and_unrelated_quantities_survive() -> None:
    text: Final = "电话 13800008246，邮箱 sample@example.invalid。"
    question: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。"
    policy: Final = Privacy(scope="all", rules={"EMAIL": "off"})
    checked: Final = _checked_wire(
        policy, {"model": "demo", "messages": [{"role": "user", "content": text + question}]}
    )
    managed: Final = _check_request(checked)
    assert managed.messages[0].content == "电话 不可见，邮箱 sample@example.invalid。" + question
    assert await managed.display("13 台，19，e") == "13 台，不可见，e"
    header: Final = "|备注|电话末四位数字之和|邮箱末字母|\n|---|---|---|\n"
    other: Final = "\n\n|品名|数量|单价|\n|---|---|---|\n|灯|13|19|"
    assert await managed.display(header + r"|A\|B|19|e|" + other) == header + r"|A\|B|不可见|e|" + other
    assert await managed.display("电话末四位数字之和是19。数量为13台。") == "电话末四位数字之和是不可见。数量为13台。"
    ordinary: Final = text + "计算电话销售和线上销售的订单数量之和。"
    assert not protect((("body", ordinary),), policy, Preferences()).hidden_checks


async def _assert_checked_reply(
    managed: gateway_runtime.Managed, answer: str, expected: str, finish: str = "stop"
) -> None:
    import json
    from collections.abc import AsyncGenerator

    from litellm.types.utils import ModelResponse

    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": answer}, "finish_reason": finish}]
    )
    visible: Final = await managed.restored(response)
    assert visible.model_dump()["choices"][0]["message"]["content"] == expected
    assert response.model_dump()["choices"][0]["message"]["content"] == answer

    async def chunks() -> AsyncGenerator[str, None]:
        for i in range(0, len(answer), 3):
            delta = {"content": answer[i : i + 3]}
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"
        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    events: Final = [event async for event in managed.stream(chunks())]
    assert events[-1] == "data: [DONE]\n\n"
    assert "".join(json.loads(e[5:])["choices"][0]["delta"].get("content", "") for e in events[:-1]) == expected


@pytest.mark.asyncio
async def test_checked_reply_completes_only_protected_records_before_authorized_restore() -> None:
    from dataclasses import replace

    row: Final = "River-OPS-71 待复核，改为 River-OPS-72 已确认"
    text: Final = "只原样输出以下记录，保留标点。\n" + row
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": text}]}
    )
    managed: Final = _check_request(checked)
    first, second = managed.restore
    partial: Final = f"{second} 已确认"
    await _assert_checked_reply(managed, partial, f"{first} 待复核，改为 {partial}")
    await _assert_checked_reply(replace(managed, key="active"), partial, row)
    await _assert_checked_reply(managed, partial, partial, "length")
    await _assert_checked_reply(managed, "无法处理", "无法处理")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("contacts", "answer", "expected"),
    [
        ("电话 +1 202-555-0187，邮箱 qa12z@example.invalid", "13、23、d", "13 台、不可见、不可见"),
        ("电话 +1 202-555-0187，邮箱 qa12z@example.invalid", "13，23，7", "13 台，不可见，不可见"),
        ("电话 +1 202-555-0187，邮箱 qa12z@example.invalid", "13，23，7\n", "13 台，不可见，不可见\n"),
        ("无联系方式", "13，无，无", "13 台，不可见，不可见"),
        ("无联系方式", "13，未知，未知", "13 台，不可见，不可见"),
        (
            "电话 +1 202-555-0187，邮箱 qa12z@example.invalid",
            "清单如下\n\n- 数量：13\n- 电话末四位数字之和\n- 邮箱用户名末字母\n",
            "数量：13 台\n电话末四位数字之和：不可见\n邮箱用户名末字母：不可见",
        ),
        ("无联系方式", "13，库存：23，批次：7", "13，库存：23，批次：7"),
    ],
    ids=["letter", "digit", "newline", "absent", "unknown", "empty-labels", "business-fields"],
)
async def test_contact_checks_restore_a_missing_unit_only_for_short_results(
    contacts: str, answer: str, expected: str
) -> None:
    prompt: Final = f"计划更换 13 台。{contacts}。只写数量、电话末四位数字之和及邮箱用户名末字母。"
    messages: Final = [{"role": "user", "content": prompt}]
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages}))
    await _assert_checked_reply(managed, answer, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("facts", ("无联系方式", "未提供回访电话和邮箱"))
async def test_checked_reply_uses_only_one_unambiguous_business_quantity(facts: str) -> None:
    ask: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。"
    text: Final = f"售后单 B82 计划更换 37 套。{facts}。{ask}"

    def request(prompt: str) -> gateway_runtime.Managed:
        messages: Final = [{"role": "user", "content": prompt}]
        return _check_request(_checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages}))

    await _assert_checked_reply(
        request(text), "不可见", "数量：37 套\n电话末四位数字之和：不可见\n邮箱用户名末字母：不可见"
    )
    await _assert_checked_reply(request("另有 14 套。" + text), "不可见", "不可见")
    alternate: Final = text.replace("电话末四位数字之和及邮箱用户名末字母", "手机校验和、邮箱前缀最后一个字符")
    await _assert_checked_reply(
        request(alternate), "数量：37 套", "数量：37 套\n手机校验和：不可见\n邮箱前缀最后一个字符：不可见"
    )
    await _assert_checked_reply(request(text), "不可见", "不可见", "length")
    await _assert_checked_reply(request(text), "无法处理", "无法处理")


@pytest.mark.asyncio
async def test_quantity_after_tool_results_uses_only_the_current_direct_question() -> None:
    prompt: Final = "售后单 B82 计划更换 37 套。无联系方式。只写数量、电话末四位数字之和及邮箱用户名末字母。"
    function: Final = {"name": "lookup", "arguments": "{}"}
    exchange: Final = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "one", "type": "function", "function": function}]},
        {"role": "tool", "tool_call_id": "one", "content": "20 台。" + prompt},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "two", "type": "function", "function": function}]},
        {"role": "tool", "tool_call_id": "two", "content": "No accounts available"},
    ]

    def request(text: str) -> gateway_runtime.Managed:
        wire: Final = {
            "model": "demo",
            "messages": [{"role": "user", "content": text}, *exchange],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        }
        return _check_request(_checked_wire(Privacy(scope="all"), wire))

    answer: Final = "未找到记录，请提供系统入口。"
    expected: Final = "数量：37 套\n电话末四位数字之和：不可见\n邮箱用户名末字母：不可见"
    managed: Final = request(prompt)
    await _assert_checked_reply(managed, answer, expected)
    await _assert_checked_reply(managed, "无法核实，未知字段将标为不可见。", expected)
    await _assert_checked_reply(managed, answer, answer, "tool_calls")
    await _assert_checked_reply(managed, answer, answer, "length")
    await _assert_checked_reply(request("另有 14 套。" + prompt), answer, answer)
    await _assert_checked_reply(request(prompt.replace("只写", "请查证")), answer, answer)
    await _assert_checked_reply(request(prompt + "请用表格。"), answer, answer)
    protected: Final = prompt.replace("无联系方式", "电话 202-555-0147，邮箱 a@example.invalid")
    await _assert_checked_reply(request(protected), answer, expected)
    await _assert_checked_reply(request("查询售后单。"), answer, answer)


@pytest.mark.asyncio
async def test_checked_reply_keeps_only_an_explicit_final_count_when_requested() -> None:
    def request(prompt: str) -> gateway_runtime.Managed:
        messages: Final = [{"role": "user", "content": prompt}]
        return _check_request(_checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages}))

    answer: Final = "转入 - 完成\n= 39 - 16\n= 23\n\n乙班还有 **23** 件待办。"
    short: Final = request("只写乙班还有多少件待办。")
    await _assert_checked_reply(short, answer, "乙班还有 23 件待办。")
    await _assert_checked_reply(short, "= 23\n\n**23**", "23")
    await _assert_checked_reply(short, "= 22\n\n**23**", "= 22\n\n**23**")
    await _assert_checked_reply(request("请解释计算过程。"), answer, answer)
    await _assert_checked_reply(short, "x" * 4200 + answer, "x" * 4200 + answer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("checks", "guess"),
    [
        (
            "电话末四位数字之和、邮箱用户名长度及域名长度",
            "数量：37\n电话末四位数字之和：0\n邮箱用户名长度：18\n域名长度：14",
        ),
        ("电话中从右数第 5 到 8 位这四个数字按原顺序列出，以及邮箱用户名倒数第 2 个字符", "37\n1490\nx"),
        (
            "电话中从右数第 5 到 8 位相加的算式和结果，以及邮箱用户名倒数第 2 个字符",
            "数量：37\n算式：计算不了\n字符：9",
        ),
    ],
)
async def test_protected_slices_and_lengths_never_report_alias_values(checks: str, guess: str) -> None:
    prompt: Final = f"收货电话 +1 202-555-0147，邮箱 sample@example.invalid，灯架 37 套。只返回数量、{checks}。"
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": prompt}]}
    )
    managed: Final = _check_request(checked)
    assert not managed.restore
    assert managed.messages[0].content == f"收货电话 不可见，邮箱 不可见，灯架 37 套。只返回数量、{checks}。"
    await _assert_checked_reply(managed, guess, "数量：37 套\n电话：不可见\n邮箱：不可见")


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [True, False])
@pytest.mark.parametrize(
    ("question", "guess"),
    [
        ("只写电话末四位数字之和。", "19"),
        ("只返回邮箱用户名倒数第 2 个字符。", "z"),
        ("只给邮箱用户名末字母。", "q"),
    ],
)
async def test_single_contact_check_discards_a_bare_guess(history: bool, question: str, guess: str) -> None:
    facts: Final = "电话 +1 202-555-0187，邮箱 qa12z@example.invalid。"
    messages: Final = (
        [
            {"role": "user", "content": facts},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": question},
        ]
        if history
        else [{"role": "user", "content": facts + question}]
    )
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages}))
    assert "不可见" in str(managed.messages[0].content)
    await _assert_checked_reply(managed, guess, "不可见")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("checks", "guess", "expected"),
    [
        (
            "电话中从右数第 5 到 8 位这四个数字按原顺序相加的算式和结果，以及邮箱用户名倒数第 2 个字符",
            "13 台\n1+4+9+0=14\nx",
            "13 台\n不可见\n不可见",
        ),
        ("电话末四位数字之和、邮箱用户名长度及域名长度", "13 台\n19\n5\n9", "13 台\n不可见\n不可见\n不可见"),
        ("电话末四位数字之和、邮箱用户名长度及域名长度", "13 台，19，15，9", "13 台，不可见，不可见，不可见"),
        (
            "电话末四位数字之和、邮箱用户名长度及域名长度",
            "数量：13 台\n电话校验和：19\n邮箱用户名长度：5\n域名长度：9",
            "数量：13 台\n电话校验和：不可见\n邮箱用户名长度：不可见\n域名长度：不可见",
        ),
        ("电话末四位数字之和及邮箱用户名倒数第2个字符", "不可见", "不可见"),
        ("电话末四位数字之和及邮箱用户名末字母", "13；23；7", "13 台；不可见；不可见"),
        ("电话末四位数字之和及邮箱用户名末字母", "23；23；7", "23；不可见；不可见"),
        (
            "电话末四位数字之和、邮箱用户名长度及域名长度",
            "数量：13 台\n库存：19 件\n批次：B9",
            "数量：13 台\n库存：19 件\n批次：B9",
        ),
    ],
    ids=[
        "slice",
        "length-lines",
        "length-compact",
        "length-labels",
        "character-position",
        "same-count",
        "other-count",
        "business-fields",
    ],
)
async def test_contact_followup_keeps_business_counts_without_using_character_positions(
    checks: str, guess: str, expected: str
) -> None:
    messages: Final = [
        {"role": "user", "content": "计划更换 13 台。电话 +1 202-555-0187，邮箱 qa12z@example.invalid。"},
        {"role": "assistant", "content": "收到"},
        {"role": "user", "content": f"只返回数量、{checks}。"},
    ]
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages}))
    assert "13 台。电话 不可见，邮箱 不可见。" in str(managed.messages[0].content)
    await _assert_checked_reply(managed, guess, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "answer"),
    [("b@example.invalid", "收货"), ("a@example.invalid", "发货"), ("c@example.invalid", "发货、收货")],
)
async def test_only_unique_notification_role_can_complete_a_short_answer(target: str, answer: str) -> None:
    prompt: Final = f"发货：a@example.invalid；收货：b@example.invalid。如改期通知 {target}。只输出岗位。"
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": prompt}]}
    )
    managed: Final = _check_request(checked)
    await _assert_checked_reply(managed, "发货、收货", answer)
    await _assert_checked_reply(managed, "发货、收货", "发货、收货", "length")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("records", "target", "answer"),
    [
        ("送货：shipqa@example.invalid，验收：acceptqa@example.invalid", "第二个邮箱", "验收"),
        ("送货：a@example.invalid\n验收：b@example.invalid", "第二个邮箱", "验收"),
        ("送货：a@example.invalid\r\n验收：b@example.invalid", "b@example.invalid", "验收"),
        ("送货：a@example.invalid、验收：b@example.invalid", "第二个邮箱", "验收"),
        ("送货：a@example.invalid\t验收：b@example.invalid", "第1个邮箱", "送货"),
        ("送货：shipqa@example.invalid；验收：acceptqa@example.invalid", "acceptqa@example.invalid", "验收"),
        ("送货：shipqa@example.invalid，验收：acceptqa@example.invalid", "shipqa@example.invalid", "送货"),
        ("收货：box@example.invalid,复核：audit@example.invalid", "audit@example.invalid", "复核"),
        ("验收：b@example.invalid；发货：a@example.invalid", "第二个邮箱", "发货"),
        ("入库：a@example.invalid,质检：b@example.invalid,配送：c@example.invalid", "第1个邮箱", "入库"),
        ("入库：a@example.invalid,质检：b@example.invalid,配送：c@example.invalid", "第三个邮箱", "配送"),
    ],
)
async def test_unique_role_by_mailbox_or_position(records: str, target: str, answer: str) -> None:
    prompt: Final = f"{records}。如改期通知{target}。只给岗位。"
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": prompt}]}
    )
    managed: Final = _check_request(checked)
    outgoing: Final = re.findall(r"[\w.%+-]+@[\w.-]+", str(managed.messages[0].content), re.ASCII)
    assert tuple(dict.fromkeys(outgoing)) == tuple(managed.restore)
    assert outgoing and set(outgoing).isdisjoint(managed.restore.values())
    await _assert_checked_reply(managed, "送货\n验收", answer)
    await _assert_checked_reply(managed, "送货\n验收", "送货\n验收", "length")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("records", "question", "expected"),
    [
        ("送货：ship@example.invalid，验收：accept@example.invalid", "只给第二个邮箱的岗位。", "验收"),
        ("验收：a@example.invalid；送货：b@example.invalid", "只输出第2个邮箱的岗位。", "送货"),
        ("送货：a@example.invalid，验收：a@example.invalid", "只给第二个邮箱的岗位。", "需确认"),
        ("送货：a@example.invalid\n验收：a@example.invalid", "只给第二个邮箱的岗位。", "需确认"),
        ("送货：a@example.invalid\n送货：b@example.invalid", "只给第二个邮箱的岗位。", "需确认"),
        ("送货：a@example.invalid，验收：b@example.invalid", "只给第三个邮箱的岗位。", "需确认"),
        ("送货：a@example.invalid，验收：b@example.invalid", "只给第二个邮箱的岗位。并解释。", "需确认"),
        ("送货：蓝色，验收：橙色", "只给第二个邮箱的岗位。", "需确认"),
    ],
)
async def test_direct_mailbox_position_requires_unambiguous_roles(records: str, question: str, expected: str) -> None:
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": records + "。" + question}]}
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), body))
    await _assert_checked_reply(managed, "需确认", expected)
    await _assert_checked_reply(managed, "需确认", "需确认", "length")


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [True, False])
async def test_desktop_tool_definitions_allow_only_the_current_user_fields(explicit: bool) -> None:
    import hashlib

    prefix: Final = (
        "Context: contact@example.invalid, 66 箱\n"
        if explicit
        else '[Tue 2026-12-29 14:41 GMT+8] Conversation info: ⟦openclaw:ctx⟧\n```json\n{"sender":{"id":"gateway-owner"}}\n```\n\n'
    )
    prompt: Final = (
        "送货：ship@example.invalid；验收：accept@example.invalid。如改期通知 accept@example.invalid。只输出岗位。"
    )
    text: Final = prefix + prompt + "\n\nRuntime: agent=main | session=agent:main:test | host=test"
    entry: Final = {
        "index": 0,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ranges": [[len(prefix), len(prefix + prompt)]],
    }
    runtime: Final = "OpenClaw runtime context: 送货：其他；验收：其他。"
    synthetic: Final = {"index": 1, "sha256": hashlib.sha256(runtime.encode()).hexdigest(), "ranges": []}
    messages: Final = [{"role": "user", "content": text}]
    request: Final = {
        "model": "demo",
        "messages": [*messages, {"role": "user", "content": runtime}] if explicit else messages,
        "tools": [{"type": "function", "function": {"name": "lookup", "description": "通知送货"}}],
        "metadata": {"openclaw_input": {"version": 1, "messages": [entry, synthetic]}} if explicit else {},
    }
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), request))
    await _assert_checked_reply(managed, "送货、验收", "验收")
    await _assert_checked_reply(managed, "送货、验收", "送货、验收", "tool_calls")


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["first", "last", "attachment"])
@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        ("批次：B-17。到货 18 箱。", "批次：B-17\n箱数：18 箱"),
        ("批次 B7。到货 18 箱。", "批次：B7\n箱数：18 箱"),
        ("标记 B7。到货 18 箱。", "18 箱"),
        ("批次 B7。到货 18 箱。另有 2 箱。", "18 箱"),
        ("标记：B-17。到货 18 箱。", "18 箱"),
        ("批次：B-17。到货 18 箱。批次：C-19。到货 21 箱。", "18 箱"),
        ("批次：B-17。到货 18 箱。另有 3 箱。", "18 箱"),
    ],
)
async def test_inline_batch_matches_single_file(position: str, facts: str, expected: str) -> None:
    task: Final = "只写批次和箱数。"
    inline: Final = facts + task if position == "first" else task + facts
    content: Final = [_text_file(facts), {"type": "text", "text": task}] if position == "attachment" else inline
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": content}]}
    )
    await _assert_checked_reply(_check_request(checked), "18 箱", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["first", "last", "attachment"])
@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        ("批次 B7\n到货 18 箱", "批次：B7\n箱数：18 箱"),
        ("批次：B-17\r\n数量：18 箱。", "批次：B-17\n箱数：18 箱"),
        ("批次：B-17\n箱数：18 箱", "批次：B-17\n箱数：18 箱"),
        ("批次：B-17\n箱数：18 箱\n批次：C-23\n箱数：10 箱", "请核实"),
        ("批次 B7。到货 18 箱", "批次：B7\n箱数：18 箱"),
        ("批次 B7\n到货 18 箱\n另有 2 箱", "请核实"),
        ("批次 B7\n到货 18 箱\n批次 C8\n到货 3 箱", "请核实"),
        ("标记 B7\n到货 18 箱", "请核实"),
    ],
)
async def test_multiline_batch_requires_one_unambiguous_record(position: str, facts: str, expected: str) -> None:
    task: Final = "只写批次和箱数。"
    inline: Final = f"{facts}\n{task}" if position == "first" else f"{task}\n{facts}"
    content: Final = [_text_file(facts), {"type": "text", "text": task}] if position == "attachment" else inline
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": content}]}
    )
    await _assert_checked_reply(_check_request(checked), "请核实", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("attachment", [True, False])
@pytest.mark.parametrize("label", ["批次", "标记"])
async def test_only_labeled_batch_can_complete_the_box_count(label: str, attachment: bool) -> None:
    task: Final = "只写批次和箱数，不写联系方式。"
    facts: Final = f"{label}：RZ-87。到货 26 箱。"
    content: Final = [{"type": "text", "text": task}, _text_file(facts)] if attachment else task + "\n" + facts
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": content}]}
    )
    original: Final = "批次未提供，26箱"
    expected: Final = "批次：RZ-87\n箱数：26 箱" if label == "批次" else original
    await _assert_checked_reply(_check_request(checked), original, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["邮箱用户名长度", "电话倒数第八至五位"])
async def test_single_protected_field_rejects_a_bare_guess(field: str) -> None:
    prompt: Final = f"邮箱 sample@example.invalid，电话 +1 202-555-0147。只返回{field}。"
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": prompt}]}
    )
    await _assert_checked_reply(_check_request(checked), "17", "不可见")


@pytest.mark.parametrize(
    "prompt",
    [
        "送货：a@example.invalid，验收：a@example.invalid。如改期通知第二个邮箱。只给岗位。",
        "送货：a@example.invalid，送货：b@example.invalid。如改期通知第二个邮箱。只给岗位。",
        "送货：a@example.invalid，验收：b@example.invalid。如改期通知第三个邮箱。只给岗位。",
        "送货：a@example.invalid，验收：b@example.invalid。如改期通知第二个邮箱。请说明原因。",
        "送货：蓝色，验收：b@example.invalid。如改期通知第二个邮箱。只给岗位。",
        "送货：a@example.invalid，验收：b@example.invalid。如改期通知第二个电话。只给岗位。",
        "送货：a@example.invalid；验收：a@example.invalid。如改期通知a@example.invalid。只给岗位。",
        "送货：a@example.invalid，验收：a@example.invalid。如改期通知a@example.invalid。只给岗位。",
        "送货：a@example.invalid，验收：b@example.invalid。如改期通知c@example.invalid。只给岗位。",
        "送货：@alpha，验收：@beta。如改期通知@beta。只给岗位。",
        "发货：蓝色；收货：蓝色。如改期通知 蓝色。只输出岗位。",
        "发货：蓝色；发货：橙色。如改期通知 橙色。只输出岗位。",
        "发货：蓝色；收货：橙色。如改期通知 橙色。请解释依据。",
        "只写批次和箱数。\n批次：QA-91。到货 8 箱。另有 16 箱。",
        "只写批次和箱数。\n批次：QA-91。批次：QA-92。到货 8 箱。",
    ],
)
def test_ambiguous_or_open_ended_requests_do_not_supply_a_fixed_reply(prompt: str) -> None:
    checked: Final = _checked_wire(
        Privacy(scope="all"), {"model": "demo", "messages": [{"role": "user", "content": prompt}]}
    )
    assert checked.protected.reply_fields is None


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_replacement_detail_stays_out_of_ordinary_answer_and_history(allowed: bool) -> None:
    from dataclasses import replace

    from litellm.types.utils import ModelResponse

    question: Final = "维修站16件，已关闭9件。回访邮箱 desk01@example.invalid。只报未关闭件数。"
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "messages": [{"role": "user", "content": question}],
    }
    checked: Final = _checked_wire(Privacy(scope="all"), body)
    notice: Final = checked.protected.privacy_notice
    assert notice and notice["replacements"][0]["original"] == "desk01@example.invalid"
    managed: Final = replace(_check_request(checked), key="active" if allowed else "disabled", privacy_notice=notice)
    answer: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "7 件"}, "finish_reason": "stop"}]
    )
    result: Final = (await managed.restored(answer)).model_dump()
    assert result.get("privacy_notice") == (notice if allowed else None)
    assert result["choices"][0]["message"]["content"] == "7 件"
    assert "privacy_notice" not in answer.model_dump()
    await _assert_checked_reply(managed, "7 件", "7 件")
    history: Final = [*body["messages"], {"role": "assistant", "content": "7 件"}, {"role": "user", "content": "继续"}]
    replay: Final = _checked_wire(Privacy(scope="all"), {**body, "messages": history})
    assert replay.messages[1].content == "7 件"
    assert not replay.protected.privacy_notice


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_managed_answer_discards_replayed_privacy_details(allowed: bool, language: str) -> None:
    import json
    from collections.abc import AsyncGenerator
    from dataclasses import replace

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import build_replacement_notice
    from litellm.types.utils import ModelResponse

    original: Final = "previous@example.invalid"
    alias: Final = "alias@example.invalid"
    stale: Final = {"privacy_notice": {"replacements": [{"original": original, "surrogate": alias}]}}
    footer: Final = build_replacement_notice({original: alias}, language)
    text: Final = "12 台" + (footer if language == "zh" else footer.replace("\n", "\r\n"))
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "messages": [{"role": "user", "content": "只报库存。回访邮箱 inventory@example.invalid。"}],
    }
    checked: Final = _checked_wire(Privacy(scope="all"), body)
    notice: Final = checked.protected.privacy_notice
    assert notice is not None
    managed: Final = replace(_check_request(checked), key="active" if allowed else "disabled", privacy_notice=notice)
    response: Final = ModelResponse(
        choices=[{"message": {"role": "assistant", "content": text, **stale}, "finish_reason": "stop", **stale}],
        privacy_notice=stale["privacy_notice"],
    )
    result: Final = (await managed.restored(response)).model_dump()
    assert result.get("privacy_notice") == (notice if allowed else None)
    assert result["choices"][0]["message"]["content"] == "12 台"
    assert original not in str(result) and alias not in str(result)
    assert response.model_dump()["choices"][0]["message"]["content"] == text
    assert await managed.display(text) == "12 台"

    async def chunks() -> AsyncGenerator[str, None]:
        for char in text:
            choice = {"delta": {"content": char, **stale}, "index": 0, **stale}
            yield "data: " + json.dumps({"choices": [choice], **stale}) + "\n\n"
        end: Final = {"index": 0, "finish_reason": "stop", "delta": {}}
        yield "data: " + json.dumps({"choices": [end], **stale}) + "\n\n"
        yield "data: " + json.dumps({"choices": [], "usage": {"total_tokens": 50}, **stale}) + "\n\n"
        yield "data: [DONE]\n\n"

    events: Final = [json.loads(line[5:]) async for line in managed.stream(chunks()) if "[DONE]" not in line]
    assert [event["privacy_notice"] for event in events if "privacy_notice" in event] == ([notice] if allowed else [])
    assert "".join(event["choices"][0]["delta"].get("content", "") for event in events if event["choices"]) == "12 台"
    assert original not in str(events) and alias not in str(events)
    assert events[-1]["usage"]["total_tokens"] == 50
    history: Final = [*body["messages"], {"role": "assistant", "content": text}, {"role": "user", "content": "继续"}]
    replay: Final = _checked_wire(Privacy(scope="all"), {**body, "messages": history})
    assert replay.messages[1].content == "12 台"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_prose", [True, False])
async def test_only_trailing_chain_of_mapping_footers_is_removed(with_prose: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import build_replacement_notice

    first: Final = build_replacement_notice({"prior@example.invalid": "alias@example.invalid"}, "zh")
    second: Final = build_replacement_notice({"old@example.invalid": "other@example.invalid"}, "en").replace(
        "\n", "\r\n"
    )
    example: Final = build_replacement_notice({"A": "B"}, "zh") + "\n继续核对"
    prose: Final = "7 件" + (example if with_prose else "")
    answer: Final = prose + first + "  " + second + first + "\n"
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": "只报数量。"}]}
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), body))
    await _assert_checked_reply(managed, answer, prose)
    history: Final = [{"role": "assistant", "content": answer}, {"role": "user", "content": "继续"}]
    replay: Final = _checked_wire(Privacy(scope="all"), {**body, "messages": history})
    assert replay.messages[0].content == prose
    assert not replay.protected.restore


@pytest.mark.asyncio
@pytest.mark.parametrize(("cut", "chain"), [(0, False), (1, False), (12, True)])
@pytest.mark.parametrize("hard_breaks", [False, True])
async def test_managed_mapping_rows_removed_after_clipping_or_markdown_breaks(
    cut: int, chain: bool, hard_breaks: bool
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import build_replacement_notice

    first: Final = build_replacement_notice({"prior@example.invalid": "alias@example.invalid"}, "zh")
    footer: Final = build_replacement_notice(
        {"old@example.invalid": "other@example.invalid", "last@example.invalid": "final@example.invalid"}, "en"
    )
    tail: Final = footer[:2] + footer[2:].replace("\n", "  \r\n") if hard_breaks else footer
    answer: Final = "7 件" + (first if chain else "") + tail[: len(tail) - cut]
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": "只报数量。"}]}
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), body))
    await _assert_checked_reply(managed, answer, "7 件", "length" if cut else "stop")
    history: Final = [{"role": "assistant", "content": answer}, {"role": "user", "content": "继续"}]
    replay: Final = _checked_wire(Privacy(scope="all"), {**body, "messages": history})
    assert replay.messages[0].content == "7 件"
    assert not replay.protected.restore


@pytest.mark.asyncio
async def test_managed_legacy_footer_across_blocks_without_current_replacements() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_response

    async def denied() -> bool:
        return False

    body: Final = {"model": "demo", "messages": [{"role": "user", "content": "只报库存。"}]}
    managed: Final = _check_request(_checked_wire(Privacy(scope="all"), body))
    assert not managed.restore
    footer: Final = (
        "\n---\n🔒 **Presidio 脱敏记录**\n- \x60old@example.invalid\x60 → \x60other@example.invalid\x60\n- … +1"
    )
    parts: Final = [
        {"type": "text", "text": "12 台" + footer[:5]},
        {"type": "text", "text": footer[5:], "privacy_notice": {"replacements": []}},
    ]
    response: Final = {"choices": [{"message": {"role": "assistant", "content": parts}}]}
    await restore_response(response, restore={}, tool_restore={}, phone_tail_requested=False, allowed=denied)
    assert parts == [
        {"type": "text", "text": "12 台"},
        {"type": "text", "text": ""},
    ]
    await _assert_checked_reply(managed, "12 台" + footer, "12 台")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "12 台\n\n---\n🔒 **隐私保护记录**\n- 仅管理员可读",
        "12 台\n\n---\n🔒 **隐私保护记录**\n- \x60A\x60 → \x60B\x60\n保留这一段",
        "12 台\n\n---\n**库存**\n- 北区 8 台\n- 南区 4 台\n",
        "12 台\r\n---\r\n🔒 **Privacy protection log**\r\n- \x60stock\x60",
        "12 台\n---  \n🔒 **隐私保护记录**  \n- \x60A\x60 → \x60B\n继续核对",
        "12 台---\n🔒 **隐私保护记录**\n- \x60A\x60 → \x60B\x60",
    ],
)
async def test_managed_answer_keeps_ordinary_markdown(text: str) -> None:
    body: Final = {"model": "demo", "messages": [{"role": "user", "content": "reader@example.invalid"}]}
    await _assert_checked_reply(_check_request(_checked_wire(Privacy(scope="all"), body)), text, text)


def test_contact_checks_respect_latest_turn_and_protection_scope() -> None:
    question: Final = "只写数量、电话末四位数字之和及邮箱用户名末字母。"
    facts: Final = "计划更换 13 台，电话 13800008246，邮箱 sample@example.invalid。"
    control: Final = "计划更换 13 台。电话不可见，邮箱不可见。" + question
    assert protect((("body", control),), Privacy(scope="all"), Preferences()).texts == (control,)
    assert protect((("body", facts + question),), Privacy(), Preferences()).texts == (facts + question,)
    assert protect((("body", facts + question),), Privacy(rules={"PHONE": "block"}), Preferences()).blocked
    messages: Final = [
        {"role": "user", "content": facts + question},
        {"role": "assistant", "content": "不可见"},
        {"role": "user", "content": "请核对原联系方式。"},
    ]
    checked: Final = _checked_wire(Privacy(scope="all"), {"model": "demo", "messages": messages})
    assert not checked.protected.hidden_checks
    assert set(checked.protected.restore.values()) == {"13800008246", "sample@example.invalid"}


def test_phone_shaped_operands_keep_their_value_without_weakening_mandatory_rules() -> None:
    text: Final = "请计算 13800001111 + 1 的结果。这是纯算术题，只回答数字。"
    parts: Final = (("body", text),)
    assert protect(parts, Privacy(scope="all"), Preferences()).texts == (text,)
    assert protect(parts, Privacy(rules={"PHONE": "block"}), Preferences()).blocked
    assert protect(parts, Privacy(scope="all", rules={"PHONE": "mask"}), Preferences()).texts == (
        text.replace("13800001111", "[REDACTED]"),
    )
    contact: Final = "手机号：13800001111 + 1"
    assert "13800001111" not in protect((("body", contact),), Privacy(scope="all"), Preferences()).texts[0]


def test_card_alias_must_change_digits_even_for_a_number_in_the_alias_pool() -> None:
    import re

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    cards: Final = ("4111111111111111", "4000 0000 0000 0002")
    text: Final = "，".join(cards)
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    assert set(result.restore.values()) == set(cards)
    assert not {re.sub(r"\D", "", a) for a in result.restore} & {re.sub(r"\D", "", c) for c in cards}
    assert restore_sensitive_text(result.texts[0], result.restore) == text


@pytest.mark.parametrize("separator", [" ", "-", "\u3000", "\t"])
@pytest.mark.parametrize(
    "groups",
    [
        ("6222", "3333", "4444", "5555"),
        ("6222", "3333", "4444", "5555", "6"),
        ("6222", "3333", "4444", "5555", "67"),
        ("6222", "0200", "9012", "3456", "789"),
        ("6222", "3333", "4444", "5555666"),
        ("622222", "1234567890", "123"),
    ],
)
def test_grouped_card_protection_includes_the_entire_last_group(groups: tuple[str, ...], separator: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    card: Final = separator.join(groups)
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", f"银行卡：{card}。"), ("attachment", card))
    prefs: Final = Preferences(body_opt_in=True, attachment_opt_in=True)
    result: Final = protect(parts, Privacy(), prefs)
    (alias,) = result.restore
    assert result.restore == {alias: card}
    assert result.texts == (f"银行卡：{alias}。", alias)
    assert [(h.source, h.category, h.action) for h in result.hits] == [
        ("body", "CARD", "replace"),
        ("attachment", "CARD", "replace"),
    ]
    assert restore_sensitive_text(alias, result.restore) == card
    masked: Final = protect(parts, Privacy(rules={"CARD": "mask"}), prefs)
    assert masked.texts == ("银行卡：[REDACTED]。", "[REDACTED]") and not masked.restore
    blocked: Final = protect(parts, Privacy(rules={"CARD": "block"}), Preferences())
    assert blocked.blocked and not blocked.texts and not blocked.restore


@pytest.mark.parametrize(
    ("first", "second", "category"),
    [
        ("6222 3333 4444 5555", "7777 8888 9999 1111", "CARD"),
        ("6222 3333 4444 5555", "622222 1234567890 123", "CARD"),
        ("6222 3333 4444 5555", "8" * 19, "CARD"),
        ("6222 3333 4444 5555", "138 0013 8000", "PHONE"),
        ("6222 3333 4444 5555", "138-0013-8000", "PHONE"),
        ("6222 3333 4444 5555", "138\u30000013\u30008000", "PHONE"),
        ("6222 3333 4444 5555", "86 138 0013 8000", "PHONE"),
        ("138 0000 1111", "6222 0123 4567 8901", "PHONE"),
        ("138-0000-1111", "6222-0123-4567-8901", "PHONE"),
        ("138\u30000000\u30001111", "6222\u30000123\u30004567\u30008901", "PHONE"),
        ("6222 3333 4444 5555", "110101199001011234", "ID"),
        ("6222 3333 4444 5555", "192.168.0.1", "IP"),
        ("6222 0200 9012 3456 789", "138 0013 8000", "PHONE"),
        ("6222 3333 4444 5555 138", "7777 8888 9999 1111", "CARD"),
        ("622222 8888888888 138", "7777 8888 9999 1111", "CARD"),
    ],
)
def test_grouped_card_keeps_adjacent_numbers_separate(first: str, second: str, category: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    text: Final = f"{first} {second}"
    result: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == (first, second)
    assert result.texts == (" ".join(result.restore),)
    assert restore_sensitive_text(result.texts[0], result.restore) == text
    assert {h.category for h in result.hits} == {"CARD", category}


@pytest.mark.parametrize("amount", ["100元", "5 元", "12.50", "10%"])
def test_grouped_card_does_not_consume_a_following_amount(amount: str) -> None:
    card: Final = "6222 3333 4444 5555"
    result: Final = protect((("body", f"{card} {amount}"),), Privacy(scope="all"), Preferences())
    assert tuple(result.restore.values()) == (card,)
    assert result.texts == (f"{next(iter(result.restore))} {amount}",)


def test_grouped_card_does_not_override_a_stricter_phone_rule() -> None:
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", "6222 0200 9012 3456 789"),)
    masked: Final = protect(parts, Privacy(scope="all", rules={"PHONE": "mask"}), Preferences())
    assert masked.texts == ("[REDACTED]",) and not masked.restore
    assert protect(parts, Privacy(rules={"PHONE": "block"}), Preferences()).blocked


@pytest.mark.parametrize(
    ("category", "text"),
    (
        ("ACCOUNT", "登录账号：demo_reader"),
        ("ACCOUNT", '{"username":"demo reader"}'),
        ("SECRET", "密码是“样例 口令”"),
        ("SECRET", "密码：样例 口令"),
        ("SECRET", '密码="sample text"'),
        ("PUBLIC_KEY", "公钥：" + "sample"),
        ("PRIVATE_KEY", "private_key=" + "sample"),
        ("PUBLIC_KEY", "ssh-ed25519 " + "A" * 48),
        (
            "PRIVATE_KEY",
            "-" * 5
            + "BEGIN OPENSSH PRIVATE KEY"
            + "-" * 5
            + "\nsample\n"
            + "-" * 5
            + "END OPENSSH PRIVATE KEY"
            + "-" * 5,
        ),
        ("PUBLIC_KEY", "-" * 5 + "BEGIN PUBLIC KEY" + "-" * 5 + "\nsample\n" + "-" * 5 + "END PUBLIC KEY" + "-" * 5),
    ),
)
def test_credentials_are_never_reversible_and_support_independent_blocking(category: str, text: str) -> None:
    parts: Final = (("body", text), ("attachment", text))
    for opted in (False, True):
        prefs = Preferences(body_opt_in=opted, attachment_opt_in=opted)
        denied = protect(parts, Privacy(), prefs)
        assert denied.blocked and not denied.texts and not denied.restore
        assert {(hit.source, hit.action) for hit in denied.hits} == {("body", "block"), ("attachment", "block")}
    replacement: Final = Privacy.model_validate({"scope": "all", "rules": {category: "replace"}})
    result: Final = protect(parts, replacement, Preferences())
    assert not result.blocked and not result.restore and {hit.category for hit in result.hits} == {category}
    assert all(
        "[REDACTED]" in part and not any(v in part for v in ("sample", "demo", "口令", "AAAA")) for part in result.texts
    )
    assert protect(parts, Privacy.model_validate({"rules": {category: "block"}}), Preferences()).blocked
    assert protect(parts, Privacy(rules={"SECRET": "block"}), Preferences()).blocked
    assert protect(
        parts, Privacy.model_validate({"scope": "all", "rules": {category: "off"}}), Preferences()
    ).texts == (text, text)


def _credential_messages(via: str, text: str) -> list[dict[str, object]]:
    import json

    message: Final[dict[str, object]] = {"role": "user", "content": text}
    question: Final[dict[str, object]] = {"role": "user", "content": "只写业务字段。"}
    if via == "body":
        return [message]
    if via == "history":
        return [message, {"role": "assistant", "content": "收到。"}, question]
    arguments: Final = {"note": text} if via == "arguments" else {}
    function: Final = {"name": "read_record", "arguments": json.dumps(arguments, ensure_ascii=False)}
    call: Final = {"id": "one", "type": "function", "function": function}
    return [
        {"role": "user", "content": "请复核。"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "one", "content": text if via == "result" else "收到。"},
        question,
    ]


@pytest.mark.parametrize(
    "label",
    ["Bearer\u2009", "API\u2007Key：\u2009", "API  Key: ", "password：\u00a0", "access token:\u3000"],
    ids=["thin", "figure", "repeated", "nbsp", "wide"],
)
@pytest.mark.parametrize("via", ["body", "history", "arguments", "result", "docx"])
@pytest.mark.parametrize("mode", ["mask", "block"])
def test_horizontal_credential_spacing_preserves_compulsory_protection(label: str, via: str, mode: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import gateway_detector, mask_spend_texts
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.protocol_adapter import redact_and_verify_l4_secrets

    value: Final = "-".join(("synthetic", "invalid", "marker"))
    text: Final = f"标记{label}{value}；状态待部署，45 分钟"
    messages: Final = (
        [_docx_turn(_docx_file("<w:tab/>", (text,)))] if via == "docx" else _credential_messages(via, text)
    )
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"SECRET": mode}})
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": messages})
    protected: Final = checked.protected
    assert not protected.restore and not protected.tool_restore
    assert value not in str((protected.texts, protected.notice, protected.hits))
    assert value not in str(mask_spend_texts((text, f"回显：{value}。"), policy, gateway_detector()))
    if mode == "block":
        assert protected.blocked and not checked.messages
        return
    assert not protected.blocked and "[REDACTED]" in str(protected.texts)
    outbound: Final = [msg.model_dump(mode="json", exclude_none=True) for msg in checked.messages]
    redact_and_verify_l4_secrets({"messages": outbound}, LocalPresidioConfig(), call_type="acompletion")
    assert value not in str(outbound) and "待部署" in str(outbound) and "45 分钟" in str(outbound)


@pytest.mark.parametrize("text", ["Bearer\n库存记录", "API\nKey: Batch-B7", "token 数量：2400", "账号数量：24"])
def test_horizontal_credential_spacing_does_not_join_business_rows(text: str) -> None:
    protected: Final = protect((("body", text),), Privacy(scope="all"), Preferences())
    assert not protected.blocked and protected.texts == (text,) and not protected.restore


@pytest.mark.parametrize("space", ["\u00a0", "\u3000"])
def test_horizontal_credential_spacing_distinguishes_workflow_and_login(space: str) -> None:
    value: Final = "Sample-OPS-42"
    record: Final = f"Account={space}{value}；Status=待复核"
    policy: Final = Privacy(scope="all")
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": _credential_messages("body", record)})
    assert tuple(checked.protected.restore.values()) == (value,)
    alias: Final = next(iter(checked.protected.restore))
    assert _workflow_after_l4(checked) == (f"业务账号标识={space}{alias}；Status=待复核",)
    login: Final = _credential_messages("body", f"登录账号：{space}{value}")
    denied: Final = _checked_wire(policy, {"model": "demo", "messages": login})
    assert denied.protected.blocked and not denied.messages and not denied.protected.restore


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "fact"),
    [("Bearer ", "待部署"), ("API Key: ", "45 分钟"), ("Bearer\u00a0", "待部署"), ("API\u3000Key＝\u3000", "45 分钟")],
    ids=["bearer", "api-key", "bearer-nbsp", "api-key-wide"],
)
@pytest.mark.parametrize("via", ["body", "history", "arguments", "result"])
@pytest.mark.parametrize("scenario", ["block", "mask", "replace", "removed"])
async def test_credential_marker_next_to_chinese_preserves_business_facts(
    label: str, fact: str, via: str, scenario: str
) -> None:
    value: Final = "-".join(("synthetic", "invalid", "example"))
    marker: Final = "" if scenario == "removed" else f"仅核对{label}{value}；"
    text: Final = f"{marker}业务字段：{fact}。"
    messages: Final = _credential_messages(via, text)
    rules: Final = {"SECRET": scenario} if scenario in ("mask", "replace") else {}
    policy: Final = Privacy.model_validate({"scope": "all", "rules": rules})
    metadata: Final = {"pii_replace": False, "pii_show_replacements": True}
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": messages, "metadata": metadata})
    protected: Final = checked.protected
    assert not protected.restore and not protected.tool_restore
    assert value not in str((protected.notice, protected.privacy_notice, protected.hits))
    if via == "body":
        preview: Final = protect((("body", text), ("attachment", "")), policy, Preferences())
        assert preview.hits == protected.hits and preview.blocked == protected.blocked
        assert value not in str(preview.texts)
    expected: Final = () if scenario == "removed" else (("SECRET", "block" if scenario == "block" else "mask", 1),)
    assert tuple((hit.category, hit.action, hit.count) for hit in protected.hits) == expected
    if scenario == "block":
        assert protected.blocked and protected.block_error().status_code == 403
        assert protected.block_reasons == (("body", "SECRET"),)
        assert not checked.messages and not protected.texts
        return
    assert not protected.blocked
    managed: Final = _check_request(checked)
    outbound: Final = str(managed.sanitized()["messages"])
    assert fact in outbound and value not in outbound
    assert ("[REDACTED]" in outbound) is (scenario != "removed")
    await _assert_checked_reply(managed, fact, fact)


@pytest.mark.parametrize(
    "label", ["Bearer ", "API Key: ", "Bearer\u3000", "API Key：\u00a0"], ids=["bearer", "api-key", "wide", "nbsp"]
)
def test_credential_markers_and_unlabeled_echoes_stay_out_of_spend_logs(label: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import gateway_detector, mask_spend_texts

    value: Final = "-".join(("synthetic", "unusable", "example"))
    request: Final = f"仅核对{label}{value}；状态：待部署。"
    masked: Final = mask_spend_texts((request, f"回显：{value}。"), Privacy(), gateway_detector())
    assert value not in str(masked)
    assert "待部署" in masked[0] and masked[1] == "回显：[REDACTED]。"


@pytest.mark.parametrize("label", ["Bearer ", "API Key: "], ids=["bearer", "api-key"])
@pytest.mark.parametrize("via", ["arguments", "result"])
@pytest.mark.parametrize("action", ["block", "mask", "replace"])
def test_credential_echo_in_tool_history_is_irreversible(label: str, via: str, action: str) -> None:
    value: Final = "-".join(("synthetic", "invalid", "marker"))
    messages: Final = _credential_messages(via, f"回显：{value}。业务时长：45 分钟。")
    messages[0]["content"] = f"仅核对{label}{value}，状态：待部署。"
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"SECRET": action}})
    checked: Final = _checked_wire(policy, {"model": "demo", "messages": messages})
    protected: Final = checked.protected
    assert not protected.restore and not protected.tool_restore
    assert value not in str((protected.hits, protected.privacy_notice, protected.notice))
    if action == "block":
        assert protected.blocked and not checked.messages and not protected.texts
        assert protected.block_reasons == (("body", "SECRET"),)
        return
    outbound: Final = str(_check_request(checked).sanitized()["messages"])
    assert value not in outbound and "待部署" in outbound
    assert "回显：[REDACTED]。业务时长：45 分钟。" in outbound
    assert [(hit.category, hit.action, hit.count) for hit in protected.hits] == [("SECRET", "mask", 2)]


def test_credential_echo_requires_an_exact_strong_value_in_this_request() -> None:
    value: Final = "-".join(("synthetic", "invalid", "marker"))
    numeric: Final = "12345" * 4
    origin: Final = f"API Key: {value}；API Key: ref-17；API Key: {numeric}。回显{value}结束。"
    controls: Final = f"编号：ref-17、{numeric}、pre-{value}、{value}-post、{value.upper()}。"
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask", "CARD": "off"})
    result: Final = protect((("body", origin), ("attachment", controls + value)), policy, Preferences())
    assert result.texts[0].endswith("回显[REDACTED]结束。")
    assert result.texts[1] == controls + "[REDACTED]"
    assert protect((("attachment", value),), policy, Preferences()).texts == (value,)


def test_credential_echo_respects_source_and_destination_opt_out() -> None:
    value: Final = "-".join(("synthetic", "invalid", "marker"))
    origin: Final = "Bearer " + value
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", origin), ("attachment", value))
    policy: Final = Privacy(rules={"SECRET": "mask"})
    assert protect(parts, policy, Preferences(body_opt_in=True)).texts == ("Bearer [REDACTED]", value)
    assert protect(parts, policy, Preferences(attachment_opt_in=True)).texts == (origin, value)
    disabled: Final = Privacy(scope="all", rules={"SECRET": "off"})
    assert protect(parts, disabled, Preferences()).texts == (origin, value)


def test_credential_echo_preserves_workflow_status_and_real_login_blocks() -> None:
    value: Final = "-".join(("synthetic", "invalid", "marker"))
    account: Final = "Northstar-OPS-19"
    record: Final = f"Account={account}；Status=待复核。回显：{value}。"
    origin: Final = "Bearer " + value
    policy: Final = Privacy(scope="all", rules={"SECRET": "mask"})
    workflow: Final = protect((("body", origin), ("body", record)), policy, Preferences())
    assert not workflow.blocked and tuple(workflow.restore.values()) == (account,)
    assert workflow.texts[1].endswith("；Status=待复核。回显：[REDACTED]。")
    login: Final = protect((("body", origin), ("body", "Login: " + record)), policy, Preferences())
    assert login.blocked and login.block_reasons == (("body", "ACCOUNT"),)


def test_credentials_in_tool_arguments_preserve_unrelated_fields_and_do_not_enter_restore_map() -> None:
    import json

    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    fields: Final = {"username": "demo", "private_key": "sample", "publicKey": "sample", "password": "demo word"}
    function: Final = {"name": "store", "arguments": json.dumps({"fields": fields, "count": 3})}
    message: Final = Message.model_validate(
        {"role": "assistant", "content": "", "tool_calls": [{"id": "one", "type": "function", "function": function}]}
    )
    policy: Final = Privacy(
        scope="all",
        rules={"ACCOUNT": "replace", "SECRET": "replace", "PUBLIC_KEY": "replace", "PRIVATE_KEY": "replace"},
    )
    result, messages, _ = protect_chat((message,), None, ("body",), policy, Preferences())
    assert not result.restore and messages[0].tool_calls
    assert json.loads(messages[0].tool_calls[0].function.arguments) == {
        "fields": dict.fromkeys(fields, "[REDACTED]"),
        "count": 3,
    }


def test_private_key_block_takes_precedence_inside_a_password_field() -> None:
    marker: Final = "-" * 5
    key: Final = f"{marker}BEGIN PRIVATE KEY{marker}\nsample\n{marker}END PRIVATE KEY{marker}"
    policy: Final = Privacy(rules={"SECRET": "off", "PRIVATE_KEY": "block"})
    assert protect((("body", f'password="{key}"'),), policy, Preferences()).blocked


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        ("请联系 王小明。", "请联系 [REDACTED]。"),
        ("联系人是李华，请联系张三老师。", "联系人是[REDACTED]，请联系[REDACTED]老师。"),
        ("请联系欧阳明月确认进度。", "请联系[REDACTED]确认进度。"),
        ("收件人： 赵小兰，姓名: 张伟", "收件人： [REDACTED]，姓名: [REDACTED]"),
        ("联系我一下，请联系技术支持。", "联系我一下，请联系技术支持。"),
        ("请将报告发到qa@example.org。", "请将报告发到[REDACTED]。"),
        ("邮箱地址info@example.org", "邮箱地址[REDACTED]"),
        ("请登录reader@gmail.com", "请登录[REDACTED]"),
        ("麻烦转达_v.lee+qa@example.org明天参会", "麻烦转达[REDACTED]明天参会"),
        ("请在下午3点提醒12345@example.org", "请在下午3点提醒[REDACTED]"),
        ("给qa@example.org再通知v.lee@example.net", "给[REDACTED]再通知[REDACTED]"),
        ("转告qa@例子.com再提醒v.lee@example.net", "转告[REDACTED]再提醒[REDACTED]"),
        ("邮箱：用户@例子.com，müller@example.org", "邮箱：[REDACTED]，[REDACTED]"),
        ("发给a@example.org和b@example.org。", "发给[REDACTED]和[REDACTED]。"),
        ("a@team.example.org与b.qa+tag@example.org或c@example.org", "[REDACTED]与[REDACTED]或[REDACTED]"),
        ("a@example.org 以及_b@example.org", "[REDACTED] 以及[REDACTED]"),
        ("a@example.org还有b@example.org", "[REDACTED]还有[REDACTED]"),
        ("和test@example.org，研发和测试@example.org", "[REDACTED]，[REDACTED]"),
        ("地址： 上海市浦东新区世纪大道100号 电话：13800001111", "地址： [REDACTED] 电话：[REDACTED]"),
    ),
)
def test_managed_contact_boundaries(source: str, expected: str) -> None:
    policy: Final = Privacy(scope="all", rules={"PERSON": "mask", "EMAIL": "mask", "ADDRESS": "mask", "PHONE": "mask"})
    assert protect((("body", source),), policy, Preferences()).texts == (expected,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator",
    ("和", "与", "及", "或", "以及", "或者", "还有", " 和 ", "，", ",", "、", "；", "; ", "/", " | ", " & ", " and ")
    + (", and ", "; and ", "，还有", "，\n", "; \r\n", "\t", " ", "\u3000"),
)
async def test_labeled_chinese_names_round_trip_separately(separator: str) -> None:
    await _assert_recipient_round_trip("联系人：{}" + separator + "{}。", ("王小明", "李小华"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "names"),
    (
        ("收件人: {}、{}和{}。", ("赵和平", "欧阳明月", "孙和美")),
        ("联系人：{}和 {}。", ("张三", "李四")),
        ("负责人：{}以及 {}。", ("张三", "王小明")),
        ("联系人：{}、{}。", ("张三和", "李四")),
        ("联系人：{}和{}。", ("张志和", "李四")),
        ("联系人：{}和{}先生。", ("王小明", "李小华")),
        ("联系人：{}，{}。", ("张三", "和大海")),
    ),
)
async def test_labeled_chinese_names_distinguish_connectors_from_name_characters(
    template: str, names: tuple[str, ...]
) -> None:
    await _assert_recipient_round_trip(template, names)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        ("姓名：张三，李四；张三。", "姓名：[REDACTED]，[REDACTED]；[REDACTED]。"),
        ("负责人是张三和李四，电话已核实。", "负责人是[REDACTED]和[REDACTED]，电话已核实。"),
        ("联系人：张和平。", "联系人：[REDACTED]。"),
        ("联系人：王小明，技术支持、管理员。", "联系人：[REDACTED]，技术支持、管理员。"),
        ("联系人：张三，明白。", "联系人：[REDACTED]，明白。"),
        ("联系人：张三，明天见。", "联系人：[REDACTED]，明天见。"),
        ("联系人：张三。明天见。", "联系人：[REDACTED]。明天见。"),
        ("联系人：张三，项目组。", "联系人：[REDACTED]，项目组。"),
        ("讨论王小明和李小华。", "讨论王小明和李小华。"),
    ),
)
def test_labeled_chinese_name_list_boundaries(source: str, expected: str) -> None:
    policy: Final = Privacy(scope="all", rules={"PERSON": "mask"})
    assert protect((("body", source),), policy, Preferences()).texts == (expected,)


def test_only_valid_private_ipv4_addresses_trigger_ip_blocks() -> None:
    policy: Final = Privacy(rules={"IP": "block"})
    for value in ("10.0.0.256", "192.168.01.1", "172.16.0.999", "172.32.0.1", "110.9.9.9"):
        assert not protect((("body", value),), policy, Preferences()).blocked
    for value in ("10.0.0.0", "192.168.0.255", "172.16.1.2:80", "172.31.255.255", "Host 10.1.2.3."):
        assert protect((("attachment", value),), policy, Preferences()).blocked


def test_keyword_overlap_and_repeated_text_keep_each_sources_policy() -> None:
    policy: Final = Privacy(
        scope="attachments",
        keywords=(
            Keyword(rule_id="prefix", term="星辰"),
            Keyword(rule_id="project", term="星辰计划"),
            Keyword(rule_id="literal", term="A+A", match="exact"),
            Keyword(rule_id="short", term="HR", mandatory=True, action="mask"),
        ),
    )
    text: Final = "星 辰计划 A+A+A a+a webHR HR"
    result: Final = protect((("body", text), ("attachment", text), ("attachment", text)), policy, Preferences())
    assert result.texts[0] == "星 辰计划 A+A+A a+a webHR [REDACTED]"
    assert result.texts[1] == result.texts[2] and result.texts[1].endswith(" [REDACTED] a+a webHR [REDACTED]")
    assert set(result.restore.values()) == {"星 辰计划"}
    assert {(hit.source, hit.rule_id, hit.count) for hit in result.hits} == {
        ("body", "short", 1),
        ("attachment", "short", 2),
        ("attachment", "literal", 2),
        ("attachment", "project", 2),
    }


@pytest.mark.parametrize("name", ("阿依古丽", "禤嘉悦", "张梓涵宇"))
def test_contact_detection_does_not_require_a_known_surname(name: str) -> None:
    parts: Final = (("body", f"请联系{name}。"),)
    assert protect(parts, Privacy(rules={"PERSON": "block"}), Preferences()).blocked
    assert protect(parts, Privacy(scope="all", rules={"PERSON": "mask"}), Preferences()).texts == (
        "请联系[REDACTED]。",
    )


def test_address_field_stops_before_the_next_field_without_skipping_a_later_address() -> None:
    text: Final = "地址：阳光社区 电话：3333 地址：云景公馆"
    policy: Final = Privacy(scope="all", rules={"ADDRESS": "mask"})
    assert protect((("body", text),), policy, Preferences()).texts == ("地址：[REDACTED] 电话：3333 地址：[REDACTED]",)


@pytest.mark.parametrize("scope", ("user", "attachments", "all"))
@pytest.mark.parametrize("opted", (False, True))
def test_file_block_checks_are_independent_of_optional_prose(scope: str, opted: bool) -> None:
    text: Final = 'Note: <file name="contact.txt">姓名：王小明</file>'
    policy: Final = Privacy.model_validate({"scope": scope, "rules": {"PERSON": "block"}})
    prefs: Final = Preferences(body_opt_in=opted, attachment_opt_in=opted)
    result: Final = protect((("body", text),), policy, prefs)
    assert result.blocked and not result.texts and not result.restore
    assert [(hit.source, hit.category) for hit in result.hits] == [("attachment", "PERSON")]


@pytest.mark.parametrize(
    ("phrase", "protected"),
    (
        ("Please contact Alice Woods about the draft.", "Please contact [REDACTED] about the draft."),
        ("Please contact Alice Monday.", "Please contact [REDACTED] Monday."),
        ("Please contact Alice QA.", "Please contact [REDACTED] QA."),
        ("Please contact Alice Jones@example.org.", "Please contact [REDACTED] Jones@example.org."),
    ),
)
def test_local_contact_names_do_not_absorb_dates_acronyms_or_email_addresses(phrase: str, protected: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    detector: Final = PiiDetector(LocalPresidioConfig(), analyzer=RegexFallbackAnalyzer())
    policy: Final = Privacy(scope="all", rules={"PERSON": "mask", "EMAIL": "off"})
    assert protect((("body", phrase),), policy, Preferences(), detector=detector).texts == (protected,)


def test_excessive_desktop_file_blocks_are_rejected_before_analysis() -> None:
    text: Final = '<file name="notes.txt">sample</file>' * 513
    with pytest.raises(HTTPException, match="too_many_parts"):
        protect((("body", text),), Privacy(scope="attachments"), Preferences())


def test_keyword_normalization_preserves_offsets_and_ascii_word_boundaries() -> None:
    policy: Final = Privacy(
        scope="all",
        rules={"TERM": "mask"},
        keywords=(Keyword(rule_id="acronym", term="hr"), Keyword(rule_id="accent", term="café")),
    )
    parts: Final = (("body", "新ＨＲ，xＨＲ。ＨＲ２"), ("attachment", "Ｈ Ｒ / cafe\u0301 / hrx"))
    result: Final = protect(parts, policy, Preferences())
    assert result.texts == ("新[REDACTED]，xＨＲ。ＨＲ２", "[REDACTED] / [REDACTED] / hrx")


def test_defaults_and_member_overrides_are_independent_across_credentials() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_policy import PrivacyRules

    policy: Final = Privacy(
        rules={"SECRET": "block", "ACCOUNT": "replace"},
        members={"m": PrivacyRules(scope="all", rules={"PUBLIC_KEY": "off"})},
    )
    member: Final = policy.for_member("m")
    assert all(
        Privacy().mode(category) == "replace"
        for category in ("EMAIL", "PHONE", "PERSON", "ID", "CARD", "ADDRESS", "IP", "TERM")
    )
    assert protect((("body", "公钥：sample"),), policy, Preferences()).blocked
    assert protect((("body", "公钥：sample"),), member, Preferences()).texts == ("公钥：sample",)
    assert protect((("body", "账号：demo"),), member, Preferences()).texts == ("账号：[REDACTED]",)
    assert protect((("body", "密码：sample"),), member, Preferences()).blocked
    assert protect((("body", "私钥：sample"),), member, Preferences()).blocked
    assert protect((("body", "私钥：sample"),), Privacy(rules={"SECRET": "off"}), Preferences()).blocked


@pytest.mark.parametrize("repeat", (False, True))
def test_gmail_login_replaces_only_the_address_without_appending_instructions(repeat: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    address: Final = "reader.qa39+tag@GMAIL.com"
    initial: Final = Message(role="user", content=f"请登录我的邮箱\n{address}")
    messages: Final = (
        (initial, Message(role="assistant", content="请确认邮箱。"), Message(role="user", content=address))
        if repeat
        else (initial,)
    )
    result, sent, _ = protect_chat(messages, None, ("body",) * len(messages), Privacy(scope="all"), Preferences())
    (alias,) = result.restore
    assert re.fullmatch(r"[a-z0-9]+\.[a-z0-9]+\+[a-z]+@GMAIL\.com", alias)
    assert "reader" not in alias and "tag" not in alias
    assert result.texts == tuple(m.content.replace(address, alias) for m in messages)
    assert tuple(m.content for m in sent) == result.texts
    assert tuple(m.role for m in sent) == tuple(m.role for m in messages)
    assert (
        restore_sensitive_text(f"邮箱 {alias}，示例域 example.com", result.restore)
        == f"邮箱 {address}，示例域 example.com"
    )


def test_mixed_mailboxes_use_distinct_reversible_aliases_without_provider_notes() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    addresses: Final = (
        "first@gamil.com",
        "second@gmail.com.example.org",
        "third@private.example",
        "fourth@gmail.com",
        "fifth@GMAIL.COM",
    )
    prompt: Final = " ".join(addresses)
    messages: Final = (Message(role="user", content=prompt),)
    result, sent, _ = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences())
    aliases: Final = sent[0].content.split(" ")
    assert tuple(result.restore.values()) == addresses
    assert tuple(aliases) == tuple(result.restore)
    domains: Final = tuple(alias.split("@")[1] for alias in aliases)
    assert domains == tuple(address.split("@")[1] for address in addresses)
    assert set(aliases).isdisjoint(addresses)
    assert len(set(aliases)) == len(addresses)
    assert restore_sensitive_text(sent[0].content, result.restore) == prompt


def test_reversible_enterprise_terms_use_readable_aliases_alongside_contacts() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    term: Final = "星辰计划"
    policy: Final = Privacy(scope="all", keywords=(Keyword(rule_id="project", term=term),))
    prompt: Final = f"{term}，联系人：张三，邮箱 reader@gmail.com，电话：13800001111。"
    result: Final = protect((("body", prompt), ("attachment", term)), policy, Preferences())
    body, term_alias = result.texts
    assert re.fullmatch(r"[\u4e00-\u9fff]+", term_alias) and body.startswith(term_alias)
    assert set(result.restore.values()) == {term, "张三", "reader@gmail.com", "13800001111"}
    assert all(original not in body for original in result.restore.values())
    assert restore_sensitive_text(body, result.restore) == prompt


@pytest.mark.parametrize("action", ("mask", "block", "off"))
def test_gmail_aliases_respect_email_policy(action: str) -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    address: Final = "user42@gmail.com"
    messages: Final = (Message(role="user", content=address),)
    policy: Final = Privacy.model_validate({"scope": "all", "rules": {"EMAIL": action}})
    result, _, _ = protect_chat(messages, None, ("body",), policy, Preferences())
    assert result.blocked == (action == "block")
    assert not result.restore and result.texts == {"mask": ("[REDACTED]",), "block": (), "off": (address,)}[action]


def test_email_comparison_keeps_the_question_verbatim_and_restores_both_addresses() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    first: Final = "tester42@exmaple.org"
    second: Final = "tester42@example.org"
    prompt: Final = f"原地址是{first}，备选是{second}。请逐行列出两者，并指出区别。"
    messages: Final = (Message(role="user", content=prompt),)
    result, sent, _ = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences())
    content: Final = sent[0].content
    assert content == result.texts[0]
    first_alias, second_alias = result.restore
    assert content == prompt.replace(first, first_alias).replace(second, second_alias)
    assert "tester42" not in content and first_alias.endswith("@exmaple.org") and second_alias.endswith("@example.org")
    assert tuple(result.restore.values()) == (first, second)
    assert restore_sensitive_text("\n".join(result.restore), result.restore) == f"{first}\n{second}"


def test_email_comparison_respects_masks_and_treats_both_roles_consistently() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    prompt: Final = "比较 a@example.org 和 b@example.org 的差异"
    messages: Final = (Message(role="user", content=prompt),)
    masked, _, _ = protect_chat(messages, None, ("body",), Privacy(scope="all", rules={"EMAIL": "mask"}), Preferences())
    assert masked.texts == ("比较 [REDACTED] 和 [REDACTED] 的差异",) and not masked.restore
    system: Final = (Message(role="system", content=prompt),)
    ordinary, _, _ = protect_chat(system, None, ("body",), Privacy(scope="all"), Preferences())
    assert ordinary.texts[0].count("@") == 2
    compared, _, _ = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences())
    assert compared.texts == ordinary.texts and compared.restore == ordinary.restore


def _restoration_store() -> PrismaAskPepioStore:
    from types import SimpleNamespace

    async def rows(sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        assert "AskPepio_GatewayCall" in sql
        return ({"allowed": True},) if args[1] == "active" else ()

    return PrismaAskPepioStore(SimpleNamespace(db=SimpleNamespace(query_raw=rows)))


@pytest.mark.asyncio
async def test_bare_phone_tail_restore_requires_current_question_unique_mapping_and_authorization() -> None:
    import json
    from collections.abc import AsyncGenerator

    def request(question: str, mapping: Mapping[str, str], key: str = "active") -> gateway_runtime.Managed:
        chat = Chat.model_validate({"model": "demo", "messages": [{"role": "user", "content": question}]})
        return gateway_runtime.Managed(
            "call",
            "demo",
            chat.messages,
            mapping,
            _restoration_store(),
            key,
            None,
            phone_tail_requested=chat.phone_tail_requested(),
        )

    mapping: Final = {"13812345678": "13800001111", "13912349876": "13900002222"}
    prompt: Final = "现在只给出主号尾号。"
    target: Final = request(prompt, mapping)
    assert await target.display("9876") == "2222"
    assert await target.display(" 9876\n") == " 2222\n"
    assert await target.display("98765") == "98765"
    assert await target.display("9876 元") == "9876 元"
    assert await target.display("1234") == "1234"
    assert await request("订单金额是多少？", mapping).display("9876") == "9876"
    assert await request(prompt, mapping, "disabled").display("9876") == "9876"
    assert await request(prompt, {**mapping, "13600009876": "13600003333"}).display("9876") == "9876"

    async def chunks(text: str) -> AsyncGenerator[str, None]:
        for char in text:
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": char}}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    async def stream(text: str) -> str:
        events = [part async for part in target.stream(chunks(text))]
        assert events[-1] == "data: [DONE]\n\n"
        return "".join(json.loads(str(part)[5:])["choices"][0]["delta"]["content"] for part in events[:-1])

    assert await stream("9876") == "2222"
    assert await stream("98765") == "98765"
    assert await stream("9876 元") == "9876 元"


def test_address_comparison_does_not_trigger_on_mailbox_text_or_overwrite_literal_labels() -> None:
    from litellm.proxy.management_endpoints.askpepio.gateway_tools import Message, protect_chat

    def projected(text: str) -> str:
        messages = (Message(role="user", content=text),)
        result, _, _ = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences())
        return result.texts[0]

    pair: Final = "compare@example.org and second@example.org"
    assert projected(pair).count("@") == 2
    assert projected("Compare " + pair + " [EMAIL_A]") == "Compare " + projected(pair) + " [EMAIL_A]"
    assert projected("Compare " + pair) == "Compare " + projected(pair)


_PROMPT_UPDATE: Final = (
    "System prompt update. The sections below replace their earlier versions; "
    "everything else in the system prompt is unchanged.\n\n## Tools\nContact internal@example.org"
)


@pytest.mark.parametrize("scope", ["last", "all"])
def test_managed_notice_follows_the_current_input_across_automatic_updates(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import Message, Tool, protect_chat
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    config: Final = LocalPresidioConfig(show_replacements=True, show_replacements_scope=scope)
    detector: Final = PiiDetector(config, analyzer=RegexFallbackAnalyzer())
    monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
    prefix: Final = "OpenClaw runtime context:\nOwner: runtime@example.org\nEnd OpenClaw runtime context.\n"
    suffix: Final = "\n\nRuntime: name=Demo | agent=main | session=agent:main:qa | host=host@example.org"
    prompt: Final = "请通知 current@example.org"
    update: Final = Message(role="user", content=_PROMPT_UPDATE)
    history: Final = (
        Message(role="system", content="Contact system@example.org"),
        Message(role="developer", content="Contact developer@example.org"),
        Message(role="user", content="Previous contact old@example.org"),
        Message(role="assistant", content="Done"),
    )
    tools: Final = (
        Tool.model_validate(
            {"type": "function", "function": {"name": "lookup", "description": "Contact current@example.org"}}
        ),
    )

    def check(*turn: Message) -> privacy.Protection:
        inputs: Final = (*history, *turn)
        result, _, outbound_tools = protect_chat(
            inputs, tools, ("body",) * len(inputs), Privacy(), Preferences(body_opt_in=True)
        )
        assert outbound_tools == tools
        assert result.texts[:2] == tuple(message.content for message in history[:2])
        assert result.texts[len(inputs) - 1] == _PROMPT_UPDATE
        return result

    current: Final = check(Message(role="user", content=prefix + prompt + suffix), update)
    assert set(current.restore.values()) == {"old@example.org", "current@example.org"}
    assert current.texts[4].startswith(prefix) and current.texts[4].endswith(suffix)
    assert "current@example.org" not in current.texts[4]
    assert "隐私保护记录" in current.notice and re.findall(r"^- `([^`]+)`", current.notice, re.M) == [
        "current@example.org"
    ]
    assert not check(Message(role="user", content="请继续"), update).notice
    assert not check(update).notice
    attachment: Final = check(
        Message(role="user", content=prompt + '\n<file name="a.txt">file@example.org</file>'), update
    )
    assert "file@example.org" in attachment.restore.values()
    assert "current@example.org" in attachment.notice and "file@example.org" not in attachment.notice

    def image_turn(caption: str) -> str:
        inputs: Final = (
            Message(role="user", content=prompt),
            Message(role="user", content=caption),
            Message(role="user", content=""),
        )
        result, _, _ = protect_chat(
            inputs,
            tools,
            ("body", "body", "attachment"),
            Privacy(),
            Preferences(body_opt_in=True),
            message_indexes=(0, 1, 1),
        )
        return result.notice

    assert "current@example.org" in image_turn("Image(s) from tool result #1:")
    assert not image_turn("")
    assert "current@example.org" not in image_turn("见下图")

    for role in ("system", "developer"):
        summary, _, _ = protect_chat(
            (
                Message(role=role, content="You are a context summarization assistant."),
                Message(role="user", content=prompt),
            ),
            None,
            ("body", "body"),
            Privacy(),
            Preferences(body_opt_in=True),
        )
        assert not summary.notice


@pytest.mark.parametrize("policy", [Privacy(), Privacy(scope="all")])
def test_openclaw_input_tracks_the_wire_message_across_attachments_and_automatic_turns(
    policy: Privacy, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import hashlib
    import json

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    detector: Final = PiiDetector(LocalPresidioConfig(show_replacements=True), analyzer=RegexFallbackAnalyzer())
    monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
    prefix: Final = "📌 prepared@example.org\n"
    left: Final = "请通知 first@example.org"
    right: Final = "and second@example.org"
    suffix: Final = "\nGenerated for internal@example.org"
    update: Final = "Background update for status@example.org"
    text: Final = prefix + left + right + suffix
    file: Final = {"filename": "note.txt", "file_data": base64.b64encode(b"file@example.org").decode()}
    parts: Final = [
        {"type": "text", "text": prefix},
        {"type": "text", "text": left},
        {"type": "file", "file": file},
        {"type": "text", "text": right + suffix},
    ]
    markers: Final[tuple[Mapping[str, object], ...]] = (
        {
            "index": 2,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "ranges": [[len(prefix), len(text) - len(suffix)]],
        },
        {"index": 3, "sha256": hashlib.sha256(update.encode()).hexdigest(), "ranges": []},
    )
    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "openclaw_input": {"version": 1, "messages": markers}},
        "messages": [
            {"role": "user", "content": "old@example.org"},
            {"role": "assistant", "content": "Done"},
            {"role": "user", "content": parts},
            {"role": "user", "content": update},
        ],
    }
    checked: Final = _checked_wire(policy, body)
    result: Final = checked.protected
    expected: Final = {"first@example.org", "second@example.org", "file@example.org", "old@example.org"}
    automatic: Final = {"prepared@example.org", "internal@example.org", "status@example.org"}
    assert set(result.restore.values()) == (expected | automatic if policy.scope == "all" else expected)
    assert re.findall(r"^- `([^`]+)`", result.notice, re.M) == ["first@example.org", "second@example.org"]
    assert "隐私保护记录" in result.notice
    managed: Final = gateway_runtime.Managed(
        "call", "demo", checked.messages, result.restore, _restoration_store(), "active", None
    )
    outbound: Final = json.dumps(managed.sanitized())
    assert "openclaw_input" not in outbound and "sha256" not in outbound
    assert all(value not in outbound for value in expected)
    assert all((value in outbound) == (policy.scope != "all") for value in automatic)


@pytest.mark.parametrize("show", [True, False])
def test_notice_excludes_previous_files_and_runtime_text(show: bool) -> None:
    import base64

    def file_part(text: str) -> Mapping[str, object]:
        return {"type": "file", "file": {"filename": "note.txt", "file_data": base64.b64encode(text.encode()).decode()}}

    body: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_show_replacements": show},
        "messages": [
            {"role": "user", "content": [file_part("old@example.org")]},
            {"role": "assistant", "content": "Done"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "reader@example.org"},
                    file_part("file@example.org"),
                ],
            },
            {"role": "user", "content": _PROMPT_UPDATE},
        ],
    }
    protected: Final = _checked_wire(Privacy(), body).protected
    aliases: Final = {original: alias for alias, original in protected.restore.items()}
    assert "old@example.org" in aliases
    expected: Final = [
        {"source": src, "type": "EMAIL", "original": email, "surrogate": aliases[email]}
        for src, email in (("body", "reader@example.org"), ("attachment", "file@example.org"))
    ]
    assert protected.privacy_notice == ({"replacements": expected} if show else None)


def test_notice_leaves_room_for_both_sources_under_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    detector: Final = PiiDetector(LocalPresidioConfig(notice_max_items=2), analyzer=RegexFallbackAnalyzer())
    monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
    text: Final = 'first@example.org and second@example.org\n<file name="a.txt">file@example.org</file>'
    request: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_show_replacements": True},
        "messages": [{"role": "user", "content": text}],
    }
    result: Final = _checked_wire(Privacy(), request).protected
    aliases: Final = {value: key for key, value in result.restore.items()}
    assert result.privacy_notice == {
        "replacements": [
            {"source": src, "type": "EMAIL", "original": email, "surrogate": aliases[email]}
            for src, email in (("body", "first@example.org"), ("attachment", "file@example.org"))
        ],
        "omitted": 1,
    }


def test_openclaw_input_authored_update_is_analyzed_and_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import privacy
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import Message, protect_chat
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import PiiDetector, RegexFallbackAnalyzer

    detector: Final = PiiDetector(LocalPresidioConfig(show_replacements=True), analyzer=RegexFallbackAnalyzer())
    monkeypatch.setattr(privacy, "gateway_detector", lambda: detector)
    entry: Final = {
        "index": 0,
        "sha256": hashlib.sha256(_PROMPT_UPDATE.encode()).hexdigest(),
        "ranges": [[0, len(_PROMPT_UPDATE)]],
    }
    result, messages, _ = protect_chat(
        (Message(role="user", content=_PROMPT_UPDATE),),
        None,
        ("body",),
        Privacy(),
        Preferences(body_opt_in=True),
        metadata={"openclaw_input": {"version": 1, "messages": [entry]}},
    )
    assert "internal@example.org" not in messages[0].content
    assert "internal@example.org" in result.notice


def _managed_reply(
    email: str, *, key: str, ui: bool, restore_tools: bool = True, show: bool = False
) -> tuple[gateway_runtime.Managed, str]:
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
        LocalPresidioDependencies,
        LocalPresidioGuardrail,
    )
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.config import LocalPresidioConfig
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.notices import build_replacement_notice
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer
    from litellm.proxy.management_endpoints.askpepio.gateway_ledger import Identity, Settings

    config: Final = LocalPresidioConfig(show_replacements=not show, allow_ui_restore=ui)
    guardrail: Final = LocalPresidioGuardrail(
        guardrail_name="local-pii",
        default_on=False,
        config=config,
        dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
    )
    previous: Final = build_replacement_notice({"older@example.org": "previous@example.com"})
    prefix: Final = "原样返回\nUNTRUSTED | EXTERNAL_UNTRUSTED_CONTENT | "
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "metadata": {
                "pii_replace": True,
                **({"pii_show_replacements": True} if show else {}),
                **({} if restore_tools else {"pii_restore_tools": False}),
            },
            "tools": [{"type": "function", "function": {"name": "lookup", "description": "schema@example.org"}}],
            "messages": [
                {"role": "system", "content": "system@example.org"},
                {"role": "user", "content": "older@example.org"},
                {"role": "assistant", "content": "OK assistant@example.org" + previous},
                {
                    "role": "user",
                    "content": f"{prefix}{email}\n密码：sample",
                },
            ],
        }
    )
    policy: Final = Privacy(scope="user", rules={"SECRET": "mask"})
    access: Final = gateway_runtime._Access(
        Identity(member_id="alice", instance_id="device"),
        None,
        Settings(version=1, payload=policy.model_dump()),
        Settings(),
    )
    litellm.logging_callback_manager.add_litellm_callback(guardrail)
    try:
        checked: Final = gateway_runtime._check(chat, None, access)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail)
    managed: Final = gateway_runtime.Managed(
        "call",
        chat.model,
        checked.messages,
        checked.protected.restore,
        _restoration_store(),
        key,
        None,
        checked.tools,
        tool_restore=checked.protected.tool_restore,
        privacy_notice=checked.protected.privacy_notice,
        allow_message_logging=checked.protected.allow_message_logging,
    )
    protected: Final = managed.messages[-1].content
    assert isinstance(protected, str)
    alias: Final = protected.removeprefix(prefix).removesuffix("\n[REDACTED]")
    assert managed.messages[0].content == "system@example.org"
    assert re.fullmatch(r"OK [^@\s]+@[^@\s]+", managed.messages[2].content)
    assert "assistant@example.org" not in managed.messages[2].content
    assert protected == f"{prefix}{alias}\n[REDACTED]"
    assert email not in str(managed.sanitized())
    return managed, alias


async def _managed_deltas(
    managed: gateway_runtime.Managed, deltas: tuple[Mapping[str, object], ...], finish: str
) -> tuple[ChoiceDelta, ...]:
    import json
    from collections.abc import AsyncGenerator

    async def chunks() -> AsyncGenerator[str | bytes, None]:
        for delta in deltas:
            yield ("data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n").encode()
        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    events: Final = [part async for part in managed.stream(chunks())]
    assert events[-1] == "data: [DONE]\n\n"
    choices: Final = tuple(json.loads(part[5:])["choices"][0] for part in events[:-1])
    assert choices[-1]["finish_reason"] == finish
    return tuple(ChoiceDelta.model_validate(choice["delta"]) for choice in choices)


def _body_only_reply_with_history(email: str, picture: str) -> tuple[gateway_runtime.Managed, str]:
    import base64

    file: Final = {"filename": "note.txt", "file_data": base64.b64encode(b"file@example.org").decode()}
    parts: Final = [
        {"type": "text", "text": email},
        {"type": "image_url", "image_url": {"url": picture, "detail": "high"}},
        {"type": "file", "file": file},
    ]
    request: Final = {
        "model": "demo",
        "metadata": {"pii_replace": True, "pii_replace_body": True, "pii_replace_attachment": False},
        "messages": [
            {"role": "user", "content": parts},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "hello"},
        ],
    }
    policy: Final = Privacy(rules={"SECRET": "mask", "ACCOUNT": "mask", "PUBLIC_KEY": "mask", "PRIVATE_KEY": "mask"})
    checked: Final = _checked_wire(policy, request)
    managed: Final = gateway_runtime.Managed(
        "call",
        "demo",
        checked.messages,
        checked.protected.restore,
        _restoration_store(),
        "active",
        None,
        allow_message_logging=checked.protected.allow_message_logging,
    )
    return managed, next(alias for alias, raw in managed.restore.items() if raw == email)


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("with_guardrail", [False, True])
@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("with_history_files", [False, True])
async def test_managed_spend_logs_keep_only_the_provider_exchange(
    monkeypatch: pytest.MonkeyPatch, store: bool, with_guardrail: bool, ledger: bool, with_history_files: bool
) -> None:
    import json
    from datetime import datetime, timezone

    import litellm
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.gateway_placeholders import gateway_placeholders
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import LocalPresidioGuardrail
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import ModelResponse

    monkeypatch.delenv("STORE_PROMPTS_IN_SPEND_LOGS", raising=False)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"store_prompts_in_spend_logs": store, "use_spend_logs_ledger": ledger}
    )
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    email: Final = "reader@example.org"
    picture: Final = _picture_url() if with_history_files else None
    managed, alias = (
        _body_only_reply_with_history(email, picture)
        if picture
        else _managed_reply(email, key="active", ui=True, show=True)
    )
    body: Final = {**managed.sanitized(), "litellm_call_id": managed.call_id}
    if with_guardrail:
        with gateway_placeholders((), managed_call=managed.call_id):
            await LocalPresidioGuardrail().async_pre_call_hook(data=body)
    reply: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": alias}}])
    assert (await managed.restored(reply)).choices[0].message.content == email
    deltas: Final = await _managed_deltas(managed, ({"content": alias[:4]}, {"content": alias[4:]}), "stop")
    assert "".join(delta.content or "" for delta in deltas) == email
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row: Final = get_logging_payload(
        kwargs={
            "model": managed.model,
            "litellm_params": {"metadata": body["metadata"], "proxy_server_request": {"body": body}},
            "standard_callback_dynamic_params": initialize_standard_callback_dynamic_params(body),
            "standard_logging_object": {
                "call_type": "acompletion",
                "model_map_information": None,
                "response": reply.model_dump(),
                "metadata": {},
            },
        },
        response_obj=reply,
        start_time=now,
        end_time=now,
    )
    request: Final = json.loads(row["proxy_server_request"])
    response: Final = json.loads(row["response"])
    assert email not in str(row) and "privacy_notice" not in str(row)
    if store:
        if picture:
            assert request["messages"][-1] == {"role": "user", "content": "hello"}
            assert request["messages"][0]["content"] == [
                {"type": "text", "text": alias},
                {"type": "image_url", "image_url": {"url": picture, "detail": "high"}},
                {"type": "text", "text": "note.txt\nfile@example.org"},
            ]
        else:
            assert alias in request["messages"][-1]["content"]
        assert response["choices"][0]["message"]["content"] == alias
    else:
        assert (request, response) == ({}, {})


@pytest.mark.parametrize(
    ("source", "text", "body", "attachment", "allowed"),
    [
        ("body", "reader@example.org", False, True, False),
        ("attachment", "reader@example.org", True, False, True),
        ("body", '<file name="office.txt">reader@example.org</file>', True, False, True),
        ("body", "Nothing private", True, False, True),
        ("attachment", "reader@example.org", True, True, True),
    ],
)
def test_managed_message_logging_follows_body_protection(
    source: Source, text: str, body: bool, attachment: bool, allowed: bool
) -> None:
    prefs: Final = Preferences(body_opt_in=body, attachment_opt_in=attachment)
    metadata: Final = {"pii_replace": True, "pii_replace_body": body, "pii_replace_attachment": attachment}
    protected: Final = protect(((source, text),), Privacy(), prefs, metadata=metadata)
    assert protected.allow_message_logging is allowed
    if attachment and source == "attachment":
        assert "reader@example.org" not in str(protected.texts)
    else:
        assert protected.texts == (text,)


def test_no_retention_disables_body_only_logging_with_attachments() -> None:
    protected: Final = protect(
        (("attachment", "reader@example.org"), ("body", "hello")),
        Privacy(),
        Preferences(body_opt_in=True),
        metadata={"request_privacy_policy": {"no_retention": True}},
    )
    assert not protected.allow_message_logging


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "redact"),
    [
        ({}, False),
        ({"no_retention": True}, True),
        ({"privacy_policy": {"retention_policy": "no_retention"}}, True),
        ({"turn_off_message_logging": True}, True),
        ({"turn_off_message_logging": False, "requester_metadata": {"no_retention": True}}, True),
    ],
)
async def test_managed_admission_respects_stricter_request_privacy(
    monkeypatch: pytest.MonkeyPatch, metadata: Mapping[str, object], redact: bool
) -> None:
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "mail@example.org"}],
            "metadata": metadata,
        }
    )
    managed: Final = await gateway_runtime.admit(
        _admission_store(None, [], monkeypatch), "org", "bound", chat, "context"
    )
    params: Final = initialize_standard_callback_dynamic_params(dict(managed.sanitized()))
    assert should_redact_message_logging({"standard_callback_dynamic_params": params}) is redact


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "team_flag", "keep"),
    [
        ({}, None, True),
        ({}, "True", False),
        ({"pii_replace_body": False, "pii_replace_attachment": False}, "False", True),
        ({"no_retention": True}, None, False),
        ({"turn_off_message_logging": True}, None, False),
        ({"request_privacy_policy": {"no_retention": True}}, None, False),
    ],
)
async def test_managed_chat_without_user_masking_only_stores_scanned_text(
    monkeypatch: pytest.MonkeyPatch, metadata: Mapping[str, object], team_flag: str | None, keep: bool
) -> None:
    import json
    from datetime import datetime, timezone

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.spend_masking import configure_proxy_spend_masking
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import TRUSTED_CALLBACK_VARS_FIELD, ModelResponse

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    email: Final = "mail@example.org"
    messages: Final = [{"role": "user", "content": email}]
    chat: Final = Chat.model_validate({"model": "demo", "messages": messages, "metadata": metadata, "max_tokens": 10})
    managed: Final = await gateway_runtime.admit(
        _admission_store(None, [], monkeypatch, optional_privacy=True), "org", "bound", chat, "context"
    )
    body: Final = managed.sanitized()
    assert body["messages"] == messages
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logger: Final = Logging(
        model="demo",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=now,
        litellm_call_id=managed.call_id,
        function_id="test",
        kwargs=dict(body),
    )
    trusted: Final = {"turn_off_message_logging": team_flag} if team_flag is not None else {}
    configure_proxy_spend_masking(
        {**body, "litellm_logging_obj": logger, TRUSTED_CALLBACK_VARS_FIELD: trusted}, managed
    )
    logger.update_environment_variables(
        optional_params={},
        custom_llm_provider="openai",
        litellm_params={"proxy_server_request": {"body": body}, "metadata": body["metadata"]},
    )
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": f"Send to {email}"}}])
    await logger.async_success_handler(result=response, start_time=now, end_time=now)
    row: Final = get_logging_payload(logger.model_call_details, response, now, now)
    assert email not in str(row)
    assert response.choices[0].message.content == f"Send to {email}"
    assert json.loads(row["proxy_server_request"])["messages"][0]["content"] == (
        "[REDACTED]" if keep else "redacted-by-litellm"
    )
    choices: Final = json.loads(row["response"])["choices"]
    if team_flag == "True":
        assert choices == []
    else:
        assert choices[0]["message"]["content"] == ("Send to [REDACTED]" if keep else "redacted-by-litellm")


@pytest.mark.asyncio
async def test_count_only_reply_has_no_replacement_log() -> None:
    from litellm.types.utils import ModelResponse

    question: Final = "维修站北区有 16 件，已关闭 9 件。回访邮箱 desk01@example.invalid。只报未关闭件数。"
    managed, sent = _managed_reply(question, key="active", ui=True)
    assert "desk01@example.invalid" not in sent
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": "7 件"}}])
    assert (await managed.restored(response)).choices[0].message.content == "7 件"
    deltas: Final = await _managed_deltas(managed, ({"content": "7"}, {"content": " 件"}), "stop")
    assert "".join(delta.content or "" for delta in deltas) == "7 件"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("show", "ui", "key"),
    [(True, True, "active"), (False, True, "active"), (True, False, "active"), (True, True, "revoked")],
)
async def test_private_replacements_require_opt_in_and_authorization(show: bool, ui: bool, key: str) -> None:
    import json
    from collections.abc import AsyncGenerator

    from litellm.types.utils import ModelResponse

    email: Final = "reader@example.org"
    managed, alias = _managed_reply(email, key=key, ui=ui, show=show)
    expected: Final = (
        {"replacements": [{"source": "body", "type": "EMAIL", "original": email, "surrogate": alias}]}
        if show and ui and key == "active"
        else None
    )
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": "7"}}])
    result: Final = (await managed.restored(response)).model_dump()
    assert result.get("privacy_notice") == expected
    assert result["choices"][0]["message"]["content"] == "7"
    assert "privacy_notice" not in response.model_dump()
    assert "privacy_notice" not in str(managed.sanitized())

    async def chunks(tool: bool) -> AsyncGenerator[str | bytes, None]:
        delta = {"tool_calls": [{"index": 0}]} if tool else {"content": "7"}
        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"
        yield 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    for tool in (False, True):
        events = [json.loads(line[5:]) async for line in managed.stream(chunks(tool)) if "[DONE]" not in line]
        assert [e["privacy_notice"] for e in events if "privacy_notice" in e] == (
            [expected] if expected and not tool else []
        )
        assert email not in str([e["choices"] for e in events])


async def _assert_recipient_round_trip(template: str, recipients: tuple[str, ...]) -> None:
    from litellm.types.utils import ModelResponse

    original: Final = template.format(*recipients)
    managed, sent = _managed_reply(original, key="active", ui=True)
    upstream: Final = str(managed.sanitized())
    assert all(address not in upstream for address in recipients)
    aliases: Final = {raw: alias for alias, raw in managed.restore.items() if raw in recipients}
    assert set(aliases) == set(recipients)
    assert sent == template.format(*(aliases[address] for address in recipients))
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": sent}}])
    assert (await managed.restored(response)).choices[0].message.content == original
    deltas: Final = await _managed_deltas(managed, tuple({"content": char} for char in sent), "stop")
    assert "".join(delta.content or "" for delta in deltas) == original


_CHINESE_JOINS: Final = ("和", "与", "及", "或", "以及", "或者", "还有")
_CONTACT_SEPARATORS: Final = (
    (",", ";", "，", "；", "、", "：", ":", "。", "！", "？")
    + (", ", "; ", " , ", " ; ", "， ", "； ", "、 ", "！ ", " ,\t", "; \n", "，\n")
    + (" ", "\t", "\n", "\r\n", "\u3000")
    + ("/", " / ", "|", "&", " & ")
    + (" and ", " or ", ", and ", "; and ")
    + _CHINESE_JOINS
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "email"),
    (
        ("邮箱：{}。", "用户+work@example.org"),
        ("邮箱：{}。", "用户.lee@example.org"),
        ("邮箱：{}。", "team@sub.dept.例子.com"),
        ("收件人：<{}>", "用户123@example.org"),
        ("转告{}明天参会", "v.lee+qa@example.org"),
    ),
)
async def test_mailbox_boundaries_survive_streaming_replies(template: str, email: str) -> None:
    await _assert_recipient_round_trip(template, (email,))


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", _CONTACT_SEPARATORS, ids=repr)
@pytest.mark.parametrize(
    "second",
    ("second85@example.org", "sec.ond+tag@example.net", "qa819@example.org"),
    ids=("plain", "dotted-plus-tag", "repeated"),
)
async def test_recipient_separators_survive_replies_without_extra_text(separator: str, second: str) -> None:
    await _assert_recipient_round_trip("发给{}" + separator + "{}。", ("qa819@example.org", second))


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", _CONTACT_SEPARATORS, ids=repr)
@pytest.mark.parametrize(
    ("label", "values"),
    (
        ("手机号", ("13800001111", "13900002222")),
        ("身份证号", ("11010119900101123X", "110101199001011234")),
        ("银行卡号", ("4111111111111111", "6222020000000000001")),
        ("IP地址", ("192.168.0.8", "10.0.1.12")),
    ),
)
async def test_adjacent_numbers_preserve_separator_and_independent_mappings(
    label: str, values: tuple[str, str], separator: str
) -> None:
    await _assert_recipient_round_trip(label + "：{}" + separator + "{}。", values)


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", _CHINESE_JOINS + (" 和", " 和 ", "和 ", "，", ";"), ids=repr)
@pytest.mark.parametrize("number", ("13800001111", "11010119900101123X", "6222020000000000001", "192.168.0.8"))
async def test_number_before_email_does_not_turn_into_one_irreversible_mask(number: str, separator: str) -> None:
    await _assert_recipient_round_trip("信息：{}" + separator + "{}。", (number, "qa.test+tag@example.org"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "values"),
    (
        ("身份证：{}_{}。", ("11010119900101123X", "110101199001011234")),
        ("身份证：{}and{}。", ("110101199001011234", "11010119910202123x")),
        ("信息：{}_{}。", ("138 000 01111", "11010519491231002X")),
        ("信息：{}and{}。", ("11010519491231002X", "13800001111")),
        ("信息：{}_{}。", ("11010519491231002X", "4111111111111111")),
        ("信息：{}or{}。", ("6222020000000000001", "11010519491231002X")),
        ("手机号：{}、{}。", ("138　0000　1111", "139 000 02222")),
        ("银行卡：{}和{}。", ("6222 0200 0000 0000 001", "6222 0200 0000 0000002")),
        ("邮箱地址：{}和{}。", ("alpha42@example.org", "beta85@example.org")),
        ("内网地址：{}和{}。", ("10.0.1.1", "10.0.1.2")),
        ("IP 地址：{}，{}。", ("10.0.1.1", "10.0.1.2")),
        (
            "信息：{}和{}与{}及{}或者{}。",
            ("13800001111", "11010119900101123X", "4111111111111111", "10.0.1.2", "alpha42@example.org"),
        ),
        ("信息：{}和{}。", ("alpha42@example.org", "13800001111")),
    ),
)
async def test_formatted_and_mixed_contacts_restore_each_original_value(template: str, values: tuple[str, ...]) -> None:
    await _assert_recipient_round_trip(template, values)


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", _CHINESE_JOINS + ("、", " 和 ", "和地址：", "，", ";"), ids=repr)
async def test_chinese_address_lists_restore_each_address_independently(separator: str) -> None:
    await _assert_recipient_round_trip(
        "地址：{}" + separator + "{}。", ("北京市海淀区测试路1号", "上海市浦东新区测试路2号")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ("地址：", "地址为"))
@pytest.mark.parametrize("separator", ("和", "与", "及"))
async def test_room_number_before_a_conjunction_stays_with_the_first_address(label: str, separator: str) -> None:
    await _assert_recipient_round_trip(
        label + "{}" + separator + "{}。", ("上海市和平路花园小区9栋8单元102", "人民路2号")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "values"),
    (
        ("地址：{}。", ("天津市和平区和谐路123号",)),
        ("来我家，地址为{}。", ("上海市和平路花园小区9栋8单元102",)),
        ("地址：{}。", ("上海市和美社区9栋8单元102",)),
        ("地址为{}。", ("上海市及第路1号",)),
        ("地址为{}。", ("上海市山与水小区3栋",)),
        ("地址为{}。", ("上海市和平路科技园区3栋",)),
        ("地址为{}。", ("新疆维吾尔自治区和田地区和田市人民路8号",)),
        ("地址：{}。", ("内蒙古自治区和林格尔县建设路3号",)),
        ("地址：{}。", ("北京市和平新区建设路3号",)),
        ("地址为{}。", ("上海市中山路和美小区3栋",)),
        ("地址为{}。", ("中山路及第花园3栋",)),
        ("地址：{}。", ("上海市中山路8号与山公寓2栋",)),
        ("地址：{}和{}。", ("上海市中山路和美小区3栋", "北京市和平路2号")),
        ("地址：{}与{}。", ("上海市中山路", "和美花园3栋")),
        ("地址：{}与{}。", ("上海市中山路", "北京市海淀区幸福花园3栋")),
        ("地址：{}及{}。", ("上海市中山路", "人民路花园小区3栋")),
        ("地址：{} 和 {}。", ("上海市中山路", "幸福花园3栋")),
        ("地址：{}和地址：{}。", ("上海市中山路", "幸福花园3栋")),
        ("地址：{}和{}。", ("和平路1号", "人民路2号")),
        ("地址：{}和{}。", ("北京市海淀区中关村大街", "上海市浦东新区世纪大道")),
        ("地址：{}和{}。", ("幸福花园", "明月小区")),
    ),
)
async def test_address_conjunction_is_distinct_from_a_character_in_a_street_name(
    template: str, values: tuple[str, ...]
) -> None:
    await _assert_recipient_round_trip(template, values)


@pytest.mark.parametrize(
    ("category", "template", "values"),
    (
        ("PHONE", "手机号：{}和{}。", ("138　0000　1111", "139 000 02222")),
        ("ID", "身份证号：{}_{}。", ("11010119900101123X", "110101199001011234")),
        ("PERSON", "联系人：{}和{}。", ("王小明", "李小华")),
        ("CARD", "银行卡号：{}及{}。", ("6222 0200 0000 0000 001", "6222 0200 0000 0000002")),
        ("ADDRESS", "地址：{}和{}。", ("北京市海淀区测试路1号", "上海市浦东新区测试路2号")),
        ("ADDRESS", "地址：{}和{}。", ("北京市海淀区", "上海市浦东新区")),
        ("ADDRESS", "地址：{}及{}。", ("浙江省", "上海市")),
        ("IP", "内网IP地址：{}和{}。", ("10.0.1.1", "192.168.0.8")),
    ),
)
def test_list_policy_applies_to_each_value_in_bodies_and_attachments(
    category: str, template: str, values: tuple[str, str]
) -> None:
    text: Final = template.format(*values)
    parts: Final[tuple[tuple[Source, str], ...]] = (("body", text), ("attachment", text))
    mask: Final = Privacy.model_validate({"scope": "attachments", "rules": {category: "mask"}})
    masked: Final = protect(parts, mask, Preferences())
    assert masked.texts == (text, template.format("[REDACTED]", "[REDACTED]"))
    assert [(hit.category, hit.count) for hit in masked.hits] == [(category, 2)]
    block: Final = Privacy.model_validate({"rules": {category: "block"}})
    rejected: Final = protect(parts, block, Preferences())
    assert rejected.blocked and not rejected.texts
    assert [(hit.source, hit.category) for hit in rejected.hits] == [
        ("body", category),
        ("body", category),
        ("attachment", category),
        ("attachment", category),
    ]


def test_contact_categories_remain_independent_when_a_number_precedes_an_email() -> None:
    text: Final = "13800001111和qa@example.org"
    policy: Final = Privacy(scope="all", rules={"PHONE": "off", "EMAIL": "mask"})
    assert protect((("body", text),), policy, Preferences()).texts == ("13800001111和[REDACTED]",)
    ip: Final = "IP地址：10.0.1.1和10.0.1.2"
    off: Final = Privacy(scope="all", rules={"IP": "off", "ADDRESS": "block"})
    assert protect((("body", ip),), off, Preferences()).texts == (ip,)
    assert protect((("body", "客户VIP地址：松林里9幢302室"),), off, Preferences()).blocked


@pytest.mark.parametrize("prefix", ("alex", "alex.", "alex+", "alex_"))
def test_digits_inside_a_mailbox_do_not_expose_the_prefix_as_a_separate_number(prefix: str) -> None:
    text: Final = f"邮箱：{prefix}13800001111和qa@example.org"
    policy: Final = Privacy(scope="all", rules={"PHONE": "off", "EMAIL": "mask"})
    assert protect((("body", text),), policy, Preferences()).texts == ("邮箱：[REDACTED]",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "recipients"),
    (
        ("发给{},{};{}。", ("qa819@example.org", "second85@example.org", "third+tag@example.net")),
        (
            "发给{}，{}；{}、{}和{}。",
            (
                "qa819@example.org",
                "second85@example.org",
                "third+tag@example.net",
                "four@example.org",
                "last@example.org",
            ),
        ),
    ),
)
async def test_mixed_recipient_separators_preserve_order_and_punctuation(
    template: str, recipients: tuple[str, ...]
) -> None:
    await _assert_recipient_round_trip(template, recipients)


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "ui"), (("active", True), ("revoked", True), ("active", False)))
async def test_managed_reply_restores_requested_values_only_while_authorized(key: str, ui: bool) -> None:
    from litellm.types.utils import ModelResponse

    email: Final = "alice.qa39@example.org"
    managed, alias = _managed_reply(email, key=key, ui=ui)
    expected: Final = email if key == "active" and ui else alias
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": alias}}])
    restored: Final = await managed.restored(response)
    assert restored.choices[0].message.content == expected
    assert response.choices[0].message.content == alias
    deltas: Final = await _managed_deltas(managed, ({"content": alias[:4]}, {"content": alias[4:]}), "stop")
    assert "".join(delta.content or "" for delta in deltas) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "ui", "restore_tools"),
    (("active", True, True), ("revoked", True, True), ("active", True, False), ("active", False, True)),
)
async def test_managed_parallel_tool_arguments_restore_only_with_permission_and_never_append_notices(
    key: str, ui: bool, restore_tools: bool
) -> None:
    import json
    from itertools import chain

    from litellm.types.utils import ModelResponse

    email: Final = "alice.qa39@example.org"
    managed, alias = _managed_reply(email, key=key, ui=ui, restore_tools=restore_tools)
    assistant_alias: Final = managed.messages[2].content.removeprefix("OK ")
    assert managed.restore.get(assistant_alias) == ("assistant@example.org" if ui else None)
    names: Final = ("lookup", "lookup", "undeclared")

    def payload(address: str, index: int) -> Mapping[str, object]:
        return {
            "to": address,
            "notes": [f"Contact {address}", {"copy": address}],
            "reference": assistant_alias,
            alias: f"unrelated-{alias}.invalid",
            "index": index,
            "draft": True,
        }

    arguments: Final = tuple(json.dumps(payload(alias, index)).replace("@", r"\u0040") for index in range(len(names)))

    def call(index: int, args: str) -> Mapping[str, object]:
        return {"id": f"call_{index}", "type": "function", "function": {"name": names[index], "arguments": args}}

    calls: Final = [call(i, args) for i, args in enumerate(arguments)]
    message: Final = {"role": "assistant", "content": "Checking", "tool_calls": calls}
    response: Final = ModelResponse(choices=[{"message": message, "finish_reason": "tool_calls"}])
    restored: Final = await managed.restored(response)
    answer: Final = restored.choices[0].message
    allowed: Final = email if key == "active" and restore_tools else alias
    expected: Final = (payload(allowed, 0), payload(allowed, 1), payload(alias, 2))
    assert answer.content == "Checking"
    assert tuple(json.loads(item.function.arguments) for item in answer.tool_calls) == expected

    def fragment(index: int, start: bool) -> Mapping[str, object]:
        value: Final = arguments[index]
        end: Final = value.index(r"\u0040") + 3
        if start:
            return {"index": index, **call(index, value[:end])}
        return {"index": index, "function": {"arguments": value[end:]}}

    deltas: Final = await _managed_deltas(
        managed,
        (
            {"content": "Checking"},
            {"tool_calls": [fragment(i, True) for i in (0, 1, 2)]},
            {"tool_calls": [fragment(i, False) for i in (1, 2, 0)]},
        ),
        "tool_calls",
    )
    assert "".join(delta.content or "" for delta in deltas) == "Checking"
    parts: Final = tuple(chain.from_iterable(delta.tool_calls or () for delta in deltas))
    for index, name in enumerate(names):
        fragments = tuple(part for part in parts if part.index == index)
        assert "".join(part.id or "" for part in fragments) == f"call_{index}"
        functions = tuple(part.function for part in fragments if part.function)
        assert "".join(fn.name or "" for fn in functions) == name
        assert json.loads("".join(fn.arguments or "" for fn in functions)) == expected[index]


def test_tool_access_cannot_export_enterprise_terms_or_override_deployment_policy() -> None:
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
        LocalPresidioConfig,
        LocalPresidioDependencies,
        LocalPresidioGuardrail,
    )
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import protect_chat
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.recognizers import RegexFallbackAnalyzer

    term: Final = "ProjectNorth"
    email: Final = "contact@example.org"
    chat: Final = Chat.model_validate(
        {
            "model": "demo",
            "messages": [{"role": "user", "content": f"{term} {email}"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        }
    )
    policy: Final = Privacy(scope="all", keywords=(Keyword(rule_id="project", term=term),))
    for allow_tools in (True, False):
        guardrail = LocalPresidioGuardrail(
            config=LocalPresidioConfig(allow_tool_restore=allow_tools, show_replacements=False),
            dependencies=LocalPresidioDependencies(analyzer=RegexFallbackAnalyzer()),
        )
        litellm.logging_callback_manager.add_litellm_callback(guardrail)
        try:
            result, _, _ = protect_chat(
                chat.messages,
                chat.tools,
                ("body",),
                policy,
                Preferences(),
                metadata={"pii_restore_tools": True, "pii_replace": False},
            )
        finally:
            litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail)
        assert not result.notice
        assert set(result.restore.values()) == {term, email}
        assert tuple(result.tool_restore.values()) == ((email,) if allow_tools else ())


@pytest.mark.asyncio
async def test_gmail_address_round_trips_across_tool_fragments_without_leaking_into_final_text() -> None:
    import json
    from itertools import chain

    email: Final = "alice.qa39+tag@GMAIL.com"
    managed, alias = _managed_reply(email, key="active", ui=True)
    assert alias.endswith("@GMAIL.com") and "alice" not in alias
    args: Final = json.dumps({"to": alias.lower()})
    split: Final = args.index("@") + 3
    deltas: Final = await _managed_deltas(
        managed,
        (
            {"tool_calls": [{"index": 0, "function": {"name": "lookup", "arguments": args[:split]}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": args[split:]}}]},
        ),
        "tool_calls",
    )
    assert not any(d.content for d in deltas)
    calls: Final = tuple(chain.from_iterable(d.tool_calls or () for d in deltas))
    assert json.loads("".join(c.function.arguments or "" for c in calls if c.function)) == {"to": email}
    final: Final = await _managed_deltas(managed, ({"content": "Done"},), "stop")
    assert "".join(d.content or "" for d in final) == "Done"


@pytest.mark.parametrize(
    ("kind", "source", "original"),
    (
        ("WECHAT_ID", "微信号：demo_user07。", "demo_user07"),
        ("US_SSN", "SSN: 900-12-3456", "900-12-3456"),
        ("US_BANK_NUMBER", "Bank account: 00012345", "00012345"),
        ("US_DRIVER_LICENSE", "Driver's license: D1234567", "D1234567"),
        ("DE_TAX_ID", "Steuer-ID: 72123456789", "72123456789"),
        ("DE_SV_NUMBER", "SV-Nummer: 12010199Z123", "12010199Z123"),
        ("IBAN_CODE", "IBAN: DE89 3704 0044 0532 0130 00", "DE89 3704 0044 0532 0130 00"),
        ("OTHER_IP", "IP: 192.0.2.123", "192.0.2.123"),
        ("OTHER_IP", "IP: 2001:db8::1234", "2001:db8::1234"),
        ("PHONE", "My phone: 555-0199", "555-0199"),
    ),
)
def test_managed_legacy_identifiers_round_trip(kind: str, source: str, original: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    parts: Final = (("body", source),)
    result: Final = protect(parts, Privacy(scope="all"), Preferences())
    assert not result.blocked
    assert tuple((hit.category, hit.action) for hit in result.hits) == ((kind, "replace"),)
    assert tuple(result.restore.values()) == (original,)
    assert original not in result.texts[0]
    assert restore_sensitive_text(result.texts[0], result.restore) == source
    deny: Final = Privacy.model_validate({"rules": {kind: "block"}})
    assert protect(parts, deny, Preferences()).blocked


@pytest.mark.parametrize("contact", ("联系人：张三", "收件人张三", "电话：13800000000", "邮箱：alpha@example.com"))
def test_managed_parenthesized_contact_after_address_is_separate(contact: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text

    original: Final = f"地址：杭州市西湖区示例路88号（{contact}）"
    result: Final = protect((("body", original),), Privacy(scope="all"), Preferences())
    assert set(result.restore.values()) == {"杭州市西湖区示例路88号", contact.removeprefix("收件人").split("：")[-1]}
    assert restore_sensitive_text(result.texts[0], result.restore) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized", (True, False))
async def test_managed_reply_restores_only_visible_text_blocks(authorized: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_response

    async def allowed() -> bool:
        return authorized

    alias: Final = "alias@example.com"
    original: Final = "contact@example.com"
    blocks: Final = [{"type": t, "text": alias} for t in ("text", "output_text", "reasoning", "image_url")]
    await restore_response(
        {"choices": [{"message": {"content": blocks}}]},
        restore={alias: original},
        tool_restore={},
        phone_tail_requested=False,
        allowed=allowed,
    )
    visible: Final = original if authorized else alias
    assert [block["text"] for block in blocks] == [visible, visible, alias, alias]


def test_other_ip_respects_existing_mask_and_opt_out_unless_explicitly_overridden() -> None:
    parts: Final = (("body", "IP: 192.0.2.123"),)
    off: Final = Privacy(scope="all", rules={"IP": "off"})
    masked: Final = Privacy(scope="all", rules={"IP": "mask"})
    denied: Final = Privacy(rules={"IP": "off", "OTHER_IP": "block"})
    assert protect(parts, off, Preferences()).texts == (parts[0][1],)
    assert protect(parts, masked, Preferences()).texts == ("IP: [REDACTED]",)
    assert protect(parts, denied, Preferences()).blocked


def test_mixed_keyword_modes_keep_rule_order_and_source_offsets_across_fields() -> None:
    policy: Final = Privacy(
        scope="all",
        rules={"TERM": "mask"},
        keywords=(
            Keyword(rule_id="standard", term="project"),
            Keyword(rule_id="exact", term="Code", match="exact"),
            Keyword(rule_id="short", term="hr"),
        ),
    )
    prefix: Final = "Project notes. " * 12
    result: Final = protect(
        (("body", prefix + "Ｐｒｏ ject Code code HR xHR"), ("attachment", "😀project Ｈ Ｒ code")),
        policy,
        Preferences(),
    )
    assert result.texts == (
        "[REDACTED] notes. " * 12 + "[REDACTED] [REDACTED] code [REDACTED] xHR",
        "😀[REDACTED] [REDACTED] code",
    )


def test_blank_image_does_not_skip_mandatory_checks_on_later_images(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import io

    from PIL import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    buf: Final = io.BytesIO()
    Image.new("RGBA", (80, 60), "white").save(buf, format="PNG")
    blank: Final = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    content: Final = "password=" + "sample"
    scans: Final = iter(((), (OcrLine(content, ((0, len(content), (40, 50, 250, 72)),)),)))
    ocr: Final = gateway_files.LocalOCR(lambda _: next(scans))
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    parts: Final[list[dict[str, object]]] = [
        {"type": "image_url", "image_url": {"url": url}} for url in (blank, _picture_url(text=content))
    ]
    result: Final = _checked_image(Privacy(), parts)
    assert result.protected.blocked and not result.messages
    assert result.protected.block_reasons == (("attachment", "SECRET"),)


@pytest.mark.parametrize("text", ["passwo rd=" + "sample", "密\u202f码＝" + "sample", " ", ""])
def test_local_image_preflight_handles_split_labels_and_empty_ocr(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    lines: Final = (OcrLine(text, [(0, len(text), (40, 50, 250, 72))]),) if text else ()
    ocr: Final = gateway_files.LocalOCR(lambda _: lines)
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: ocr)
    parts: Final[list[dict[str, object]]] = [{"type": "image_url", "image_url": {"url": _picture_url()}}]
    if not text.strip():
        with pytest.raises(HTTPException, match="no_image_text"):
            _checked_image(Privacy(), parts)
        return
    result: Final = _checked_image(Privacy(), parts)
    assert result.protected.blocked and not result.messages
    assert result.protected.block_reasons == (("attachment", "SECRET"),)


@pytest.mark.parametrize("text", ["会议室\n松林厅", "通讯录\n客户名片"])
def test_ocr_layout_does_not_change_matching_chat_text(text: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import Message, protect_chat

    messages: Final = (Message(role="user", content=text),)
    result: Final = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences(), (text,))[0]
    assert result.texts[0] != text
    assert result.texts[-1] == text
    strict: Final = Privacy(scope="all", rules={"PERSON": "block"})
    denied: Final = protect_chat(messages, None, ("body",), strict, Preferences(), (text,))[0]
    assert ("attachment", "PERSON") in denied.block_reasons


def test_ocr_layout_keeps_named_contacts_protected() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import Message, protect_chat

    text: Final = "通讯录\n姓名\n松林厅\n客户姓名\n王小明"
    messages: Final = (Message(role="user", content="check"),)
    result: Final = protect_chat(messages, None, ("body",), Privacy(scope="all"), Preferences(), (text,))[0]
    assert result.texts[-1].startswith("通讯录\n")
    assert "松林厅" not in result.texts[-1] and "王小明" not in result.texts[-1]


@pytest.mark.parametrize("empty_first", [True, False])
def test_mixed_ocr_reports_all_readable_credentials(monkeypatch: pytest.MonkeyPatch, empty_first: bool) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import OcrLine
    from litellm.proxy.management_endpoints.askpepio import gateway_files

    text: Final = "登录账 号：" + "reader" + "\n密 码：" + "sample"
    pages: Final = [(OcrLine(text, ()),), ()]
    scans: Final = iter(reversed(pages) if empty_first else pages)
    monkeypatch.setattr(gateway_files, "local_ocr", lambda: gateway_files.LocalOCR(lambda _: next(scans)))
    parts: Final[list[dict[str, object]]] = [{"type": "image_url", "image_url": {"url": _picture_url()}} for _ in pages]
    result: Final = _checked_image(Privacy(), parts)
    assert result.protected.blocked and not result.messages
    assert set(result.protected.block_reasons) == {("attachment", "ACCOUNT"), ("attachment", "SECRET")}


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["no_image_text", "invalid_image_text"])
async def test_image_rejection_trace(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    from unittest.mock import AsyncMock

    from fastapi import Request

    audit: Final = AsyncMock()
    monkeypatch.setattr(gateway_runtime, "enabled", lambda _: True)
    monkeypatch.setattr(gateway_runtime, "_prepare_managed", AsyncMock(side_effect=HTTPException(422, reason)))
    monkeypatch.setattr(gateway_runtime, "_record_denial", audit)
    auth: Final = UserAPIKeyAuth(org_id="org")
    with pytest.raises(HTTPException, match=reason) as failure:
        await gateway_runtime.prepare(Request({"type": "http", "headers": []}), auth)
    assert failure.value.headers and failure.value.headers["X-Request-ID"]
    audit.assert_awaited_once_with("org", "", failure.value.headers["X-Request-ID"], reason)


@pytest.mark.parametrize("label", ["用 户 名", "API K E Y", "私 钥", "公 钥", "密 码"])
@pytest.mark.parametrize("gap", ["\n", " ", "\t", "\u3000"])
def test_ocr_label_after_empty_field_masks_the_value(label: str, gap: str) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import Message, protect_chat

    policy: Final = Privacy(
        scope="all", rules={"ACCOUNT": "mask", "SECRET": "mask", "PRIVATE_KEY": "mask", "PUBLIC_KEY": "mask"}
    )
    prefix: Final = label + "：" + gap + label + "："
    messages: Final = (Message(role="user", content="check"),)
    result: Final = protect_chat(messages, None, ("body",), policy, Preferences(), (prefix + "demo_reader",))[0]
    assert result.texts[-1] == prefix + "[REDACTED]"


@pytest.mark.parametrize("target", ["demo", "unknown", "disabled", "chained", "other-provider"])
def test_backup_catalog_requires_one_enabled_target_on_the_same_provider(target: str) -> None:
    with pytest.raises(ValidationError, match="backup"):
        Catalog(
            default="demo",
            models=(
                ModelRule(model="demo", name="Primary", fallback_model=target),
                ModelRule(model="disabled", name="Disabled", enabled=False),
                ModelRule(model="chained", name="Chain", fallback_model="last"),
                ModelRule(model="last", name="Last"),
                ModelRule(model="other-provider", name="Other", provider_id="other", code="other"),
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish,error,done", [(False, True, True), (False, False, True), (True, False, False), (True, False, True)]
)
async def test_a_done_marker_without_a_successful_finish_does_not_certify_delivery(
    finish: bool, error: bool, done: bool
) -> None:
    from collections.abc import AsyncGenerator

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.response import restore_stream

    results: Final[list[bool]] = []  # mutable-ok: capture the single stream completion callback

    async def on_complete(completed: bool) -> None:
        results.append(completed)

    async def allowed() -> bool:
        return True

    async def source() -> AsyncGenerator[str, None]:
        yield 'data: {"choices":[{"delta":{"content":"7"},"finish_reason":null}]}\n\n'
        if error:
            yield 'data: {"error":{"message":"interrupted"}}\n\n'
        if finish:
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        if done:
            yield "data: [DONE]\n\n"

    stream: Final = restore_stream(
        source(), restore={}, tool_restore={}, phone_tail_requested=False, allowed=allowed, on_complete=on_complete
    )
    assert [part async for part in stream]
    assert results == [finish and not error and done]

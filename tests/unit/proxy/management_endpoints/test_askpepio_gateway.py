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

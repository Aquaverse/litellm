from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final

import litellm
import pytest
from fastapi import HTTPException
from litellm.exceptions import ServiceUnavailableError
from litellm.proxy._types import LitellmUserRoles, ModelAccessDeniedProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
from litellm.proxy.auth.auth_utils import iter_request_fallback_targets
from litellm.proxy.catalog_routing import (
    CatalogRoutingDeploymentFilter,
    NoEligibleDeploymentError,
    build_callable_catalog_response,
    build_public_catalog_response,
    finalize_catalog_routing_response,
    get_catalog_routing_attempt_store,
    precheck_request_catalog_routing_raw_body,
    prepare_catalog_routing_request,
    raise_http_for_no_eligible_deployment,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.guardrails.guardrail_hooks.local_presidio import (
    LocalPresidioConfig,
    LocalPresidioDependencies,
    LocalPresidioGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import AuditSinkProtocol
from litellm.router import Router
from litellm.types.utils import ModelResponse


class _StubPiiAnalyzer:
    def __init__(self, exact_entities: Mapping[str, str]) -> None:
        self._exact: Final = dict(exact_entities)

    def analyze(
        self,
        *,
        text: str,
        language: str = "en",
        score_threshold: float = 0.35,
        entities: list[str] | None = None,  # mutable-ok: Presidio analyzer protocol
    ) -> list[SimpleNamespace]:  # mutable-ok: Presidio analyzer protocol
        _ = (language, score_threshold, entities)
        hits: Final[list[SimpleNamespace]] = []  # mutable-ok: builds detected recognizer results
        for needle, entity_type in self._exact.items():
            start = text.find(needle)
            if start >= 0:
                hits.append(SimpleNamespace(entity_type=entity_type, start=start, end=start + len(needle), score=0.99))
        return hits


class _MemoryAuditSink(AuditSinkProtocol):
    def __init__(self) -> None:
        self.records: Final[list[object]] = []  # mutable-ok: captures audit records in test

    async def write_pre_call_audit(self, record: object) -> None:
        self.records.append(record)


def _dummy_key() -> str:
    return "-".join(("unit", "catalog", "key"))


@pytest.mark.asyncio
async def test_ac1_dual_view_catalog_permissions_and_live_price_or_removal_updates() -> None:
    dummy_api_key: Final = _dummy_key()
    deployments: list[dict[str, object]] = [  # mutable-ok: simulates live catalog update and withdrawal
        {
            "model_name": "model-alpha",
            "litellm_params": {"model": "openai/alpha-fast", "api_key": dummy_api_key},
            "model_info": {
                "id": "dep-alpha-openai",
                "provider": "openai",
                "region": "eu",
                "input_cost_per_token": 0.000002,
                "output_cost_per_token": 0.000006,
                "max_input_tokens": 128000,
                "max_output_tokens": 16384,
                "supports_function_calling": True,
                "supports_response_schema": True,
                "supports_reasoning": False,
                "no_retention": True,
            },
        },
        {
            "model_name": "model-beta",
            "litellm_params": {"model": "anthropic/beta-reason", "api_key": dummy_api_key},
            "model_info": {
                "id": "dep-beta-anthropic",
                "provider": "anthropic",
                "region": "eu",
                "input_cost_per_token": 0.000003,
                "output_cost_per_token": 0.000015,
                "max_input_tokens": 200000,
                "max_output_tokens": 32000,
                "supports_function_calling": True,
                "supports_response_schema": True,
                "supports_reasoning": True,
                "zdr": True,
            },
        },
        {
            "model_name": "model-private",
            "litellm_params": {"model": "openai/private-internal", "api_key": dummy_api_key},
            "model_info": {
                "id": "dep-private-team",
                "provider": "openai",
                "private_endpoint": True,
                "team_id": "team-secret",
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000002,
                "no_retention": True,
            },
        },
    ]
    router: Final = Router(model_list=deployments, num_retries=0)  # pyright: ignore[reportArgumentType]  # typed dict list

    public_view: Final = build_public_catalog_response(llm_router=router)
    assert public_view.view == "public"
    public_ids: Final = {entry.id for entry in public_view.data}
    assert public_ids == {"model-alpha", "model-beta"}
    assert "model-private" not in public_ids

    alpha_entry: Final = next(entry for entry in public_view.data if entry.id == "model-alpha")
    beta_entry: Final = next(entry for entry in public_view.data if entry.id == "model-beta")
    assert alpha_entry.pricing.prompt_per_1m == 2.0
    assert alpha_entry.pricing.completion_per_1m == 6.0
    assert alpha_entry.capabilities.supports_response_schema is True
    assert "structured_outputs" in alpha_entry.supported_parameters
    assert alpha_entry.endpoints[0].retention_category == "no_retention"
    assert alpha_entry.endpoints[0].no_retention_verified is True

    assert beta_entry.capabilities.supports_reasoning is True
    assert beta_entry.endpoints[0].retention_category == "zdr_only"
    assert beta_entry.endpoints[0].no_retention_verified is False

    restricted_key: Final = UserAPIKeyAuth(api_key=dummy_api_key, models=["model-alpha"])
    callable_restricted: Final = build_callable_catalog_response(
        user_api_key_dict=restricted_key,
        llm_router=router,
    )
    assert callable_restricted.view == "callable"
    assert [entry.id for entry in callable_restricted.data] == ["model-alpha"]
    assert callable_restricted.catalog_version == public_view.catalog_version
    assert callable_restricted.pricing_version == public_view.pricing_version

    team_key: Final = UserAPIKeyAuth(
        api_key=dummy_api_key,
        team_id="team-secret",
        models=["all-team-models"],
        team_models=["model-alpha", "model-private"],
    )
    callable_team: Final = build_callable_catalog_response(user_api_key_dict=team_key, llm_router=router)
    assert {entry.id for entry in callable_team.data} == {"model-alpha", "model-private"}

    admin_key: Final = UserAPIKeyAuth(api_key=dummy_api_key, user_role=LitellmUserRoles.PROXY_ADMIN)
    callable_admin: Final = build_callable_catalog_response(user_api_key_dict=admin_key, llm_router=router)
    assert {entry.id for entry in callable_admin.data} == {"model-alpha", "model-beta"}

    model_info_alpha: Final = deployments[0]["model_info"]
    assert isinstance(model_info_alpha, dict)
    model_info_alpha["input_cost_per_token"] = 0.000012
    router_after_price_hike: Final = Router(model_list=deployments, num_retries=0)  # pyright: ignore[reportArgumentType]  # typed dict list
    public_after_hike: Final = build_public_catalog_response(llm_router=router_after_price_hike)
    assert public_after_hike.pricing_version != public_view.pricing_version
    assert public_after_hike.catalog_version != public_view.catalog_version

    filt: Final = CatalogRoutingDeploymentFilter()
    with pytest.raises(NoEligibleDeploymentError) as price_exc:
        await filt.async_filter_deployments(
            model="model-alpha",
            healthy_deployments=list(deployments[:1]),
            messages=[{"role": "user", "content": "hi"}],
            request_kwargs={"model": "model-alpha", "provider": {"max_price": {"prompt": 5.0}}},
        )
    assert "price_exceeds_max:prompt" in price_exc.value.reasons

    deployments_without_beta: Final = [dep for dep in deployments if dep["model_name"] != "model-beta"]
    router_after_removal: Final = Router(model_list=deployments_without_beta, num_retries=0)  # pyright: ignore[reportArgumentType]  # typed dict list
    public_after_removal: Final = build_public_catalog_response(llm_router=router_after_removal)
    assert public_after_removal.catalog_version != public_after_hike.catalog_version
    assert "model-beta" not in {e.id for e in public_after_removal.data}

    with pytest.raises(HTTPException) as withdrawn_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data={"model": "model-beta", "messages": [{"role": "user", "content": "hi"}], "provider": {}},
            user_api_key_dict=admin_key,
            llm_router=router_after_removal,
        )
    assert withdrawn_exc.value.status_code == 404
    assert withdrawn_exc.value.detail["error"]["code"] == "model_not_available_in_catalog"


@pytest.mark.asyncio
async def test_ac2_provider_filtering_precedes_sorting_verifies_retention_and_rejects_conflicts() -> None:
    dummy_api_key: Final = _dummy_key()
    dep_cheap_unverified: dict[str, object] = {  # mutable-ok: Router deployment filter input
        "model_name": "shared-smart",
        "litellm_params": {"model": "openai/cheap-unverified", "api_key": dummy_api_key},
        "model_info": {
            "id": "dep-cheap-zdr-no-schema",
            "provider": "openrouter",
            "region": "eu",
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000002,
            "zdr": True,
            "privacy_authorized": True,
            "supports_response_schema": False,
            "supports_function_calling": True,
        },
    }
    dep_ignored: dict[str, object] = {  # mutable-ok: Router deployment filter input
        "model_name": "shared-smart",
        "litellm_params": {"model": "together_ai/excluded-node", "api_key": dummy_api_key},
        "model_info": {
            "id": "dep-ignored-provider",
            "provider": "together_ai",
            "region": "eu",
            "input_cost_per_token": 0.000002,
            "output_cost_per_token": 0.000004,
            "no_retention": True,
            "privacy_authorized": True,
            "supports_response_schema": True,
            "supports_function_calling": True,
        },
    }
    dep_overpriced: dict[str, object] = {  # mutable-ok: Router deployment filter input
        "model_name": "shared-smart",
        "litellm_params": {"model": "openai/expensive-node", "api_key": dummy_api_key},
        "model_info": {
            "id": "dep-overpriced",
            "provider": "openai",
            "region": "eu",
            "input_cost_per_token": 0.000050,
            "output_cost_per_token": 0.000100,
            "no_retention": True,
            "privacy_authorized": True,
            "supports_response_schema": True,
            "supports_function_calling": True,
        },
    }
    dep_compliant: dict[str, object] = {  # mutable-ok: Router deployment filter input
        "model_name": "shared-smart",
        "litellm_params": {"model": "anthropic/eu-compliant", "api_key": dummy_api_key},
        "model_info": {
            "id": "dep-compliant",
            "provider": "anthropic",
            "region": "eu",
            "input_cost_per_token": 0.000004,
            "output_cost_per_token": 0.000012,
            "no_retention": True,
            "tool_retention_verified": False,
            "privacy_authorized": True,
            "supports_response_schema": True,
            "supports_function_calling": True,
        },
    }

    router: Final = Router(
        model_list=[dep_cheap_unverified, dep_ignored, dep_overpriced, dep_compliant],
        num_retries=0,
    )
    filt: Final = CatalogRoutingDeploymentFilter()

    req_body: dict[str, object] = {  # mutable-ok: proxy request body under mutation
        "model": "shared-smart",
        "messages": [{"role": "user", "content": "Format summary"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "summary",
                "strict": True,
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            },
        },
        "provider": {
            "order": ["openrouter", "openai", "anthropic"],
            "exclude": ["together_ai"],
            "max_price": {"prompt": 10.0, "completion": 30.0},
            "no_retention": True,
            "sort": "price",
        },
    }
    spec: Final = await prepare_catalog_routing_request(route_type="acompletion", data=req_body, llm_router=router)
    assert spec is not None
    assert spec.provider_preferences.require_parameters is True
    assert "provider.exclude->provider.ignore" in spec.adapted_legacy_fields
    assert "provider" not in req_body

    kept: Final = await filt.async_filter_deployments(
        model="shared-smart",
        healthy_deployments=[dep_cheap_unverified, dep_ignored, dep_overpriced, dep_compliant],
        messages=req_body["messages"],
        request_kwargs=req_body,
    )
    assert [dep["model_info"]["id"] for dep in kept] == ["dep-compliant"]  # pyright: ignore[reportIndexIssue]  # model_info dict

    records: Final = get_catalog_routing_attempt_store().pop(spec.routing_request_id)
    filtered_reasons: Final = {r.reason for r in records if r.outcome == "filtered_out"}
    assert "no_retention_unverified:zdr_only" in filtered_reasons
    assert "provider_ignored:together_ai" in filtered_reasons
    assert "price_exceeds_max:prompt" in filtered_reasons

    with pytest.raises(NoEligibleDeploymentError) as tool_exc:
        await filt.async_filter_deployments(
            model="shared-smart",
            healthy_deployments=[dep_compliant],
            messages=[{"role": "user", "content": "Call tool"}],
            request_kwargs={
                "model": "shared-smart",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                "provider": {"no_retention": True},
            },
        )
    assert "tool_no_retention_unverified" in tool_exc.value.reasons

    with pytest.raises(HTTPException) as http_422:
        raise_http_for_no_eligible_deployment(tool_exc.value)
    assert http_422.value.status_code == 422
    assert http_422.value.detail["error"]["code"] == "no_eligible_deployment"

    with pytest.raises(HTTPException) as protected_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data={
                "model": "shared-smart",
                "messages": [{"role": "user", "content": "hi"}],
                "provider": {"no_retention": True, "require_parameters": False},
            },
        )
    assert protected_exc.value.status_code == 400
    assert protected_exc.value.detail["error"]["code"] == "protected_mode_requires_parameters"

    with pytest.raises(HTTPException) as unknown_field_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data={
                "model": "shared-smart",
                "messages": [{"role": "user", "content": "hi"}],
                "provider": {"bogus_knob": True},
            },
        )
    assert unknown_field_exc.value.status_code == 400
    assert unknown_field_exc.value.detail["error"]["code"] == "unsupported_provider_field"

    with pytest.raises(HTTPException) as conflict_exc:
        precheck_request_catalog_routing_raw_body(
            {
                "model": "shared-smart",
                "models": ["shared-smart"],
                "fallback_models": ["dep-compliant"],
            }
        )
    assert conflict_exc.value.status_code == 400
    assert conflict_exc.value.detail["error"]["code"] == "conflicting_fallback_parameters"

    restricted: Final = UserAPIKeyAuth(api_key=dummy_api_key, models=["shared-smart"])
    with pytest.raises(ModelAccessDeniedProxyException) as forbidden_fb_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data={
                "models": ["shared-smart", "forbidden-model"],
                "messages": [{"role": "user", "content": "hi"}],
            },
            user_api_key_dict=restricted,
            llm_router=router,
        )
    assert int(forbidden_fb_exc.value.code) == 403


@pytest.mark.asyncio
async def test_ac3_models_and_legacy_fallback_models_fault_injection_recheck_and_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_api_key: Final = _dummy_key()
    audit_sink: Final = _MemoryAuditSink()
    cfg: Final = LocalPresidioConfig.from_env(
        {
            "pii_replace_enable": "true",
            "local_only": "false",
            "audit_fail_closed": "false",
            "enable_semantic_prescreen": "false",
        }
    )
    guardrail: Final = LocalPresidioGuardrail(
        config=cfg,
        dependencies=LocalPresidioDependencies(
            analyzer=_StubPiiAnalyzer({"Alice Woods": "PERSON", "Acme Bank": "ORGANIZATION"}),
            audit_sink=audit_sink,
        ),
    )
    routing_filter: Final = CatalogRoutingDeploymentFilter()

    router: Final = Router(
        model_list=[
            {
                "model_name": "tier-primary",
                "litellm_params": {"model": "openai/primary-eu", "api_key": dummy_api_key},
                "model_info": {
                    "id": "dep-primary-eu",
                    "provider": "openai",
                    "recipient_id": "openai",
                    "region": "eu",
                    "input_cost_per_token": 0.000005,
                    "output_cost_per_token": 0.000015,
                    "no_retention": True,
                    "privacy_authorized": True,
                    "supports_response_schema": True,
                    "allowed_raw_entities": ["ORGANIZATION"],
                },
            },
            {
                "model_name": "tier-zdr-only",
                "litellm_params": {"model": "openrouter/zdr-only-node", "api_key": dummy_api_key},
                "model_info": {
                    "id": "dep-zdr-only",
                    "provider": "openrouter",
                    "recipient_id": "openrouter",
                    "region": "eu",
                    "input_cost_per_token": 0.000002,
                    "output_cost_per_token": 0.000005,
                    "zdr": True,
                    "privacy_authorized": True,
                    "supports_response_schema": True,
                },
            },
            {
                "model_name": "tier-backup-eu",
                "litellm_params": {"model": "openai/backup-eu", "api_key": dummy_api_key},
                "model_info": {
                    "id": "dep-backup-eu",
                    "provider": "anthropic",
                    "recipient_id": "anthropic",
                    "region": "eu",
                    "input_cost_per_token": 0.000006,
                    "output_cost_per_token": 0.000018,
                    "no_retention": True,
                    "privacy_authorized": True,
                    "supports_response_schema": True,
                    "allowed_raw_entities": [],
                },
            },
        ],
        num_retries=0,
    )

    dispatched: Final[list[tuple[str, str, bool, bool]]] = []  # mutable-ok: captures upstream dispatch calls

    async def fake_completion_dispatch(*_args: object, **kwargs: object) -> ModelResponse:
        model_arg = str(kwargs.get("model") or "")
        msgs = kwargs.get("messages")
        assert isinstance(msgs, list) and msgs
        text = str(msgs[0]["content"])
        dispatched.append((model_arg, text, "provider" in kwargs, "models" in kwargs))
        if model_arg == "primary-eu":
            raise ServiceUnavailableError(message="upstream 503", llm_provider="openai", model="primary-eu")
        assert model_arg == "backup-eu"
        return ModelResponse(
            model="openai/backup-eu",
            choices=[{"index": 0, "message": {"role": "assistant", "content": f"Verified: {text}"}}],
        )

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_completion_dispatch)
    monkeypatch.setattr(litellm, "callbacks", [guardrail, routing_filter])

    req_body: dict[str, object] = {  # mutable-ok: simulated proxy request body
        "models": ["tier-primary", "tier-zdr-only", "tier-backup-eu"],
        "messages": [{"role": "user", "content": "Alice Woods works at Acme Bank"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "person_org",
                "strict": True,
                "schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
            },
        },
        "provider": {
            "order": ["openai", "anthropic"],
            "max_price": {"prompt": 10.0, "completion": 30.0},
            "no_retention": True,
        },
        "metadata": {
            "no_retention": True,
            "allowed_regions": ["eu"],
            "allowed_raw_entities": ["ORGANIZATION"],
            "require_privacy_authorization": True,
            "tenant_privacy_policy": {"policy_version": "pol-v2.1"},
        },
    }
    assert list(iter_request_fallback_targets(req_body)) == ["tier-primary", "tier-zdr-only", "tier-backup-eu"]

    auth: Final = UserAPIKeyAuth(api_key=dummy_api_key, team_id="team-catalog")
    for target_model in ("tier-primary", "tier-zdr-only", "tier-backup-eu"):
        await can_key_call_resolved_model(target_model, None, auth, router)

    spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=req_body,
        user_api_key_dict=auth,
        llm_router=router,
    )
    assert spec is not None
    assert req_body["model"] == "tier-primary"
    assert req_body["fallbacks"] == [{"tier-primary": ["tier-zdr-only", "tier-backup-eu"]}]
    assert "models" not in req_body
    assert "provider" not in req_body

    await guardrail.async_pre_call_hook(user_api_key_dict=auth, data=req_body)

    raw_response: Final = await router.acompletion(
        model=str(req_body["model"]),
        messages=req_body["messages"],  # pyright: ignore[reportArgumentType]  # test dict messages list
        fallbacks=req_body["fallbacks"],  # pyright: ignore[reportArgumentType]  # test dict fallbacks list
        response_format=req_body["response_format"],  # pyright: ignore[reportArgumentType]  # test response_format dict
        metadata=req_body["metadata"],  # pyright: ignore[reportArgumentType]  # test metadata dict
    )
    restored: Final = await guardrail.async_post_call_success_hook(
        req_body,
        auth,
        raw_response,  # pyright: ignore[reportArgumentType]  # ModelResponse
    )
    final_response: Final = finalize_catalog_routing_response(
        data=req_body,
        response=restored,
        logging_obj=SimpleNamespace(
            model_call_details={
                "model": "openai/backup-eu",
                "model_id": "dep-backup-eu",
                "llm_provider": "anthropic",
            }
        ),
        llm_router=router,
        hidden_params={"model_id": "dep-backup-eu", "custom_llm_provider": "anthropic"},
    )

    called_models: Final = [item[0] for item in dispatched]
    assert called_models == ["primary-eu", "backup-eu"]
    assert "zdr-only-node" not in called_models
    assert dispatched[0][2] is False and dispatched[0][3] is False
    assert dispatched[1][2] is False and dispatched[1][3] is False
    assert "Acme Bank" in dispatched[0][1]
    assert "Acme Bank" not in dispatched[1][1]
    assert "Alice Woods" not in dispatched[1][1]

    assert isinstance(final_response, ModelResponse)
    dumped: Final = final_response.model_dump()
    receipt: Final = dumped["routing_receipt"]
    assert receipt["requested_model"] == "tier-primary"
    assert receipt["served_provider"] == "anthropic"
    assert receipt["served_model"] == "openai/backup-eu"
    assert receipt["no_retention_verified"] is True
    assert receipt["attempt_count"] == 2
    assert receipt["policy_version"] == "pol-v2.1"
    assert receipt["catalog_version"].startswith("cat-v1-")
    assert receipt["pricing_version"].startswith("price-v1-")

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=auth,
        request_data=req_body,
    )
    assert headers["x-litellm-served-provider"] == "anthropic"
    assert headers["x-litellm-served-model"] == "openai/backup-eu"
    assert headers["x-litellm-routing-attempts"] == "2"
    assert headers["x-litellm-policy-version"] == "pol-v2.1"
    assert headers["x-litellm-no-retention-verified"] == "true"

    legacy_body: dict[str, object] = {  # mutable-ok: legacy fallback_models test
        "model": "tier-primary",
        "fallback_models": ["tier-backup-eu"],
        "messages": [{"role": "user", "content": "Hello"}],
    }
    legacy_spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=legacy_body,
        user_api_key_dict=auth,
        llm_router=router,
    )
    assert legacy_spec is not None
    assert "fallback_models->models" in legacy_spec.adapted_legacy_fields
    assert legacy_body["fallbacks"] == [{"tier-primary": ["tier-backup-eu"]}]

"""Tests for Stage B catalog routing: In-Region enforcement, private endpoints, dedicated routers, and :latest aliases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Protocol

import pytest
from fastapi import HTTPException

import litellm
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.catalog_routing import (
    NoEligibleDeploymentError,
    build_admitted_private_deployment,
    build_callable_catalog_response,
    build_public_catalog_response,
    catalog_routing_headers_from_request_data,
    enforce_in_region_data_flow_boundaries,
    finalize_catalog_routing_response,
    infer_jurisdiction,
    precheck_request_catalog_routing_raw_body,
    prepare_catalog_routing_request,
    raise_http_for_no_eligible_deployment,
    resolve_effective_in_region_policy,
    resolve_latest_alias_target,
)
from litellm.proxy.common_request_processing import unwrap_no_eligible_deployment
from litellm.router import Router
from litellm.types.utils import Choices, Message, ModelResponse, Usage


class _HasAsyncRouterCall(Protocol):
    async def acompletion(self, **kwargs: object) -> object: ...


async def _call_router(router: object, body: Mapping[str, object]) -> object:
    if not has_attributes(router, _HasAsyncRouterCall, "acompletion"):
        raise TypeError("Router instance lacks callable acompletion")
    return await router.acompletion(**body)


def _hidden_params_of(response: object) -> Mapping[str, object] | None:
    return as_str_mapping(getattr(response, "_hidden_params", None))


def _http_error_code(exc: HTTPException) -> str:
    detail: Final = as_str_mapping(exc.detail)
    err: Final = as_str_mapping(detail.get("error")) if detail is not None else None
    return str(err.get("code") or "") if err is not None else ""


def _make_model_response(
    model_name: str,
    *,
    content: str = "verified response",
    deployment_id: str | None = None,
    provider: str = "openai",
) -> ModelResponse:
    resp: Final = ModelResponse(
        id="chatcmpl-adv-routing-test",
        model=model_name,
        choices=[Choices(index=0, message=Message(role="assistant", content=content), finish_reason="stop")],
        usage=Usage(prompt_tokens=16, completion_tokens=8, total_tokens=24),
    )
    hidden_payload: Final[dict[str, object]] = {  # mutable-ok: ModelResponse stores mutable hidden params
        "model": model_name,
        "custom_llm_provider": provider,
        **({"model_id": deployment_id} if deployment_id else {}),
    }
    setattr(resp, "_hidden_params", hidden_payload)
    return resp


def _public_or_regional_dep(
    *,
    model_name: str,
    upstream_model: str,
    deployment_id: str,
    provider: str,
    region: str,
    no_retention: bool = True,
    supports_response_schema: bool = True,
    supports_function_calling: bool = True,
    input_cost: float = 0.000001,
    output_cost: float = 0.000002,
    latency_ms: float | None = None,
    capability_tags: tuple[str, ...] = (),
    extra_model_info: Mapping[str, object] | None = None,
) -> dict[str, object]:  # mutable-ok: LiteLLM Router deployment list expects mutable dicts
    info: dict[str, object] = {  # mutable-ok: assembled per test fixture
        "id": deployment_id,
        "provider": provider,
        "recipient_id": provider,
        "region": region,
        "no_retention": no_retention,
        "privacy_authorized": True,
        "supports_response_schema": supports_response_schema,
        "supports_function_calling": supports_function_calling,
        "input_cost_per_token": input_cost,
        "output_cost_per_token": output_cost,
        "max_input_tokens": 128000,
        "max_output_tokens": 8192,
    }
    if latency_ms is not None:
        info["avg_latency_ms"] = latency_ms
    if capability_tags:
        info["capability_tags"] = list(capability_tags)
    if extra_model_info is not None:
        info.update(extra_model_info)
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": upstream_model,
            "api_key": "sk-test-key",
            "api_base": f"https://{provider}.example.test/v1",
            "custom_llm_provider": "openai",
        },
        "model_info": info,
    }


def test_in_region_jurisdiction_canonicalization_and_data_flow_boundaries() -> None:
    """Verify M-15/D-11 sovereign jurisdiction mapping, policy intersection, and ingress/storage/export boundaries."""
    assert infer_jurisdiction("eu-central-1") == "eu"
    assert infer_jurisdiction("europe-west4") == "eu"
    assert infer_jurisdiction("westeurope") == "eu"
    assert infer_jurisdiction("eu-west-2") == "uk"
    assert infer_jurisdiction("us-east-1") == "us"
    assert infer_jurisdiction("global") == ""
    assert infer_jurisdiction("") == ""

    ws_eu_key: Final = UserAPIKeyAuth(
        api_key="sk-ws-eu",
        team_id="ws-eu",
        allowed_model_region="eu",
    )
    effective: Final = resolve_effective_in_region_policy(
        data={"in_region": "eu-central-1", "metadata": {"in_region": "eu"}},
        provider_in_region=frozenset({"eu"}),
        user_api_key_dict=ws_eu_key,
        general_settings=None,
        headers={"X-LiteLLM-In-Region": "eu"},
    )
    assert effective == frozenset({"eu-central-1"})

    # Two mutually incompatible specific sub-regions within EU must also fail closed
    with pytest.raises(HTTPException) as sub_conflict_exc:
        resolve_effective_in_region_policy(
            data={"in_region": "eu-central-1"},
            provider_in_region=frozenset(),
            user_api_key_dict=ws_eu_key,
            general_settings=None,
            headers={"X-LiteLLM-In-Region": "europe-west4"},
        )
    assert sub_conflict_exc.value.status_code == 422
    assert _http_error_code(sub_conflict_exc.value) == "in_region_policy_conflict"

    # Workspace EU vs Request US conflicts must fail closed with HTTP 422 before dispatch
    with pytest.raises(HTTPException) as conflict_exc:
        resolve_effective_in_region_policy(
            data={"in_region": "us-east-1"},
            provider_in_region=frozenset(),
            user_api_key_dict=ws_eu_key,
            general_settings=None,
            headers=None,
        )
    assert conflict_exc.value.status_code == 422
    assert _http_error_code(conflict_exc.value) == "in_region_policy_conflict"

    # Conflicting derived storage or telemetry export sink outside EU must fail closed
    with pytest.raises(HTTPException) as storage_exc:
        enforce_in_region_data_flow_boundaries(
            effective_regions=frozenset({"eu"}),
            data={"store": True, "metadata": {"storage_region": "us-east-1"}},
            route_type="acompletion",
        )
    assert storage_exc.value.status_code == 422
    assert _http_error_code(storage_exc.value) == "in_region_derived_storage_violation"

    with pytest.raises(HTTPException) as export_exc:
        enforce_in_region_data_flow_boundaries(
            effective_regions=frozenset({"eu"}),
            data={"metadata": {"export_sink_regions": "eu-central-1,us-west-2"}},
            route_type="acompletion",
        )
    assert export_exc.value.status_code == 422
    assert _http_error_code(export_exc.value) == "in_region_derived_storage_violation"

    # Non-regional cache read/write is suppressed automatically on In-Region requests unless cache_region fits
    cache_body: dict[str, object] = {  # mutable-ok: boundary helper mutates cache field in place
        "cache": {"no-cache": False},
        "metadata": {"cache_region": "us-east-1"},
    }
    enforce_in_region_data_flow_boundaries(
        effective_regions=frozenset({"eu"}),
        data=cache_body,
        route_type="acompletion",
    )
    assert cache_body["caching"] is False
    cache_cfg = cache_body["cache"]
    assert isinstance(cache_cfg, dict)
    assert cache_cfg["no-cache"] is True
    assert cache_cfg["no-store"] is True


@pytest.mark.asyncio
async def test_ac1_in_region_blocks_cross_region_fallback_on_fault_and_honors_uk_us_distinction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-1: EU In-Region primary 503 failure must not fall back to US/UK/unspecified deployments."""
    router: Final = Router(
        model_list=[
            _public_or_regional_dep(
                model_name="sovereign-eu",
                upstream_model="openai/sovereign-eu-primary",
                deployment_id="dep-eu-1",
                provider="eu-provider",
                region="eu-central-1",
            ),
            _public_or_regional_dep(
                model_name="sovereign-us",
                upstream_model="openai/sovereign-us-fallback",
                deployment_id="dep-us-1",
                provider="us-provider",
                region="us-east-1",
            ),
            _public_or_regional_dep(
                model_name="sovereign-uk",
                upstream_model="openai/sovereign-uk-fallback",
                deployment_id="dep-uk-1",
                provider="uk-provider",
                region="eu-west-2",  # UK maps to uk, NOT eu
            ),
            _public_or_regional_dep(
                model_name="sovereign-global",
                upstream_model="openai/sovereign-global-fallback",
                deployment_id="dep-global-1",
                provider="global-provider",
                region="global",
            ),
        ],
        set_verbose=False,
        num_retries=0,
    )

    called_upstreams: Final = list[str]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        upstream = str(kwargs.get("model") or "")
        called_upstreams.append(upstream)
        if "eu-primary" in upstream:
            raise RuntimeError("503 upstream EU outage")
        return _make_model_response(upstream)

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    body: dict[str, object] = {  # mutable-ok: request payload mutated by routing hook
        "model": "sovereign-eu",
        "models": ["sovereign-eu", "sovereign-us", "sovereign-uk", "sovereign-global"],
        "messages": [{"role": "user", "content": "stay in EU"}],
        "provider": {"in_region": "eu", "allow_fallbacks": True},
    }
    precheck_request_catalog_routing_raw_body(body)
    spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=body,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-eu", models=["all-proxy-models"]),
        llm_router=router,
    )
    assert spec is not None
    assert spec.effective_in_region == frozenset({"eu"})
    assert spec.primary_model == "sovereign-eu"
    # US, UK (eu-west-2), and global fallbacks must all be excluded
    assert spec.fallback_models == ()

    with pytest.raises(litellm.APIConnectionError, match="503 upstream EU outage"):
        await _call_router(router, body)

    # Zero calls ever crossed into us, uk, or global deployments
    assert called_upstreams == ["sovereign-eu-primary"]


@pytest.mark.asyncio
async def test_ac1_private_enterprise_and_local_endpoints_workspace_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-1: Private enterprise & local on-prem L2 endpoints are visible/callable only in owning workspace."""
    priv_ws_a: Final = build_admitted_private_deployment(
        model_name="corp-private-llm",
        upstream_model="openai/corp-private-v1",
        workspace_id="ws-a",
        api_key="sk-priv-a",
        api_base="https://llm-priv.ws-a.internal/v1",
        region="eu-central-1",
        deployment_id="dep-priv-ws-a",
        provider="enterprise_private",
        is_local_on_prem=False,
    )
    local_on_prem_a: Final = build_admitted_private_deployment(
        model_name="onprem-l2-llama",
        upstream_model="openai/onprem-l2-80b",
        workspace_id="ws-a",
        api_key="sk-local-a",
        api_base="http://10.42.0.15:8000/v1",
        region="local",
        deployment_id="dep-local-ws-a",
        provider="onprem_l2",
        is_local_on_prem=True,
    )
    unhealthy_priv_a: Final = build_admitted_private_deployment(
        model_name="unhealthy-private-llm",
        upstream_model="openai/unhealthy-v1",
        workspace_id="ws-a",
        api_key="sk-unhealthy-a",
        api_base="https://unhealthy.ws-a.internal/v1",
        region="eu-central-1",
        deployment_id="dep-unhealthy-ws-a",
        health_status="unhealthy",
    )
    public_model: Final = _public_or_regional_dep(
        model_name="public-chat",
        upstream_model="openai/public-chat-v1",
        deployment_id="dep-pub-1",
        provider="open-provider",
        region="eu-central-1",
    )
    router: Final = Router(
        model_list=[priv_ws_a, local_on_prem_a, unhealthy_priv_a, public_model],
        set_verbose=False,
        num_retries=0,
    )

    # Missing workspace binding at admission must fail closed
    with pytest.raises(HTTPException) as missing_ws_exc:
        build_admitted_private_deployment(
            model_name="orphan-private",
            upstream_model="openai/orphan",
            workspace_id="   ",
            api_key="sk-x",
            api_base="https://orphan.internal/v1",
            region="eu",
            deployment_id="dep-orphan",
        )
    assert missing_ws_exc.value.status_code == 400
    assert _http_error_code(missing_ws_exc.value) == "private_endpoint_missing_workspace_binding"

    # Public catalog excludes all private & local endpoints
    pub_catalog: Final = build_public_catalog_response(llm_router=router)
    assert [entry.id for entry in pub_catalog.data] == ["public-chat"]

    # Workspace A sees corp-private-llm + onprem-l2-llama + public-chat, never unhealthy endpoint
    ws_a_key: Final = UserAPIKeyAuth(api_key="sk-a", team_id="ws-a", models=["all-proxy-models"])
    ws_a_catalog: Final = build_callable_catalog_response(user_api_key_dict=ws_a_key, llm_router=router)
    ws_a_ids: Final = {entry.id: entry for entry in ws_a_catalog.data}
    assert set(ws_a_ids.keys()) == {"corp-private-llm", "onprem-l2-llama", "public-chat"}
    assert ws_a_ids["corp-private-llm"].endpoints[0].private_endpoint is True
    assert ws_a_ids["corp-private-llm"].endpoints[0].endpoint_kind == "enterprise_private"
    assert ws_a_ids["corp-private-llm"].endpoints[0].workspace_id == "ws-a"
    assert ws_a_ids["onprem-l2-llama"].endpoints[0].endpoint_kind == "local_on_prem"

    # Workspace B cannot discover ws-a's private or local endpoints
    ws_b_key: Final = UserAPIKeyAuth(api_key="sk-b", team_id="ws-b", models=["all-proxy-models"])
    ws_b_catalog: Final = build_callable_catalog_response(user_api_key_dict=ws_b_key, llm_router=router)
    assert [entry.id for entry in ws_b_catalog.data] == ["public-chat"]

    dispatched_calls: Final = list[tuple[str, str]]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        upstream = str(kwargs.get("model") or "")
        api_base = str(kwargs.get("api_base") or "")
        dispatched_calls.append((upstream, api_base))
        return _make_model_response("onprem-l2-llama", deployment_id="dep-local-ws-a", provider="onprem_l2")

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    # Workspace B direct call to ws-a private endpoint -> 403 fail closed with zero outbound calls
    b_attack_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "corp-private-llm",
        "messages": [{"role": "user", "content": "cross-tenant probe"}],
    }
    precheck_request_catalog_routing_raw_body(b_attack_body)
    with pytest.raises(HTTPException) as denied_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=b_attack_body,
            user_api_key_dict=ws_b_key,
            llm_router=router,
        )
    assert denied_exc.value.status_code == 403
    assert _http_error_code(denied_exc.value) == "private_endpoint_access_denied"
    assert dispatched_calls == []

    # Workspace B spoofing metadata.workspace_id="ws-a" -> 403 mismatch
    b_spoof_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "public-chat",
        "metadata": {"workspace_id": "ws-a"},
        "messages": [{"role": "user", "content": "spoof ws-a"}],
    }
    precheck_request_catalog_routing_raw_body(b_spoof_body)
    with pytest.raises(HTTPException) as spoof_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=b_spoof_body,
            user_api_key_dict=ws_b_key,
            llm_router=router,
        )
    assert spoof_exc.value.status_code == 403
    assert _http_error_code(spoof_exc.value) == "private_endpoint_workspace_mismatch"
    assert dispatched_calls == []

    # Workspace A calling unhealthy private endpoint fails closed before dispatch
    unhealthy_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "unhealthy-private-llm",
        "messages": [{"role": "user", "content": "probe unhealthy"}],
    }
    precheck_request_catalog_routing_raw_body(unhealthy_body)
    with pytest.raises(HTTPException) as unhealthy_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=unhealthy_body,
            user_api_key_dict=ws_a_key,
            llm_router=router,
        )
    assert unhealthy_exc.value.status_code == 403
    assert dispatched_calls == []

    # Workspace A calling local on-prem L2 endpoint succeeds and emits private receipt metadata
    ok_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "onprem-l2-llama",
        "messages": [{"role": "user", "content": "run on local cluster"}],
        "provider": {"require_parameters": True},
        "metadata": {"user_api_key_team_id": "ws-a"},
    }
    precheck_request_catalog_routing_raw_body(ok_body)
    ok_spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=ok_body,
        user_api_key_dict=ws_a_key,
        llm_router=router,
    )
    assert ok_spec is not None
    raw_resp: Final = await _call_router(router, ok_body)
    final_resp: Final = finalize_catalog_routing_response(
        data=ok_body,
        response=raw_resp,
        llm_router=router,
        hidden_params=_hidden_params_of(raw_resp),
    )
    receipt: Final = getattr(final_resp, "routing_receipt", None)
    assert isinstance(receipt, dict)
    assert receipt["private_endpoint_used"] is True
    assert receipt["served_model"] == "onprem-l2-llama"
    assert dispatched_calls == [("onprem-l2-80b", "http://10.42.0.15:8000/v1")]


@pytest.mark.asyncio
async def test_ac2_dedicated_router_honors_hard_constraints_and_emits_concrete_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-2: Dedicated routers filter candidates by hard constraints, sort safely, and stamp concrete model."""
    router: Final = Router(
        model_list=[
            _public_or_regional_dep(
                model_name="fast-us-no-schema",
                upstream_model="openai/fast-us-no-schema",
                deployment_id="dep-fast-us",
                provider="us-fast",
                region="us-east-1",
                no_retention=True,
                supports_response_schema=False,
                latency_ms=80.0,
                capability_tags=("code",),
            ),
            _public_or_regional_dep(
                model_name="eu-coder-retained",
                upstream_model="openai/eu-coder-retained",
                deployment_id="dep-eu-ret",
                provider="eu-retained",
                region="eu-central-1",
                no_retention=False,
                supports_response_schema=True,
                latency_ms=110.0,
                capability_tags=("code",),
            ),
            _public_or_regional_dep(
                model_name="eu-coder-zdr-schema",
                upstream_model="openai/eu-coder-zdr-schema",
                deployment_id="dep-eu-zdr-code",
                provider="eu-sovereign",
                region="eu-central-1",
                no_retention=True,
                supports_response_schema=True,
                latency_ms=140.0,
                capability_tags=("code",),
            ),
            build_admitted_private_deployment(
                model_name="ws-other-private-coder",
                upstream_model="openai/ws-other-private-coder",
                workspace_id="ws-other",
                api_key="sk-other",
                api_base="https://other.internal/v1",
                region="eu-central-1",
                deployment_id="dep-other-ws",
                provider="private_other",
            ),
        ],
        set_verbose=False,
        num_retries=0,
    )

    callable_cat: Final = build_callable_catalog_response(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-user", team_id="ws-main", models=["all-proxy-models"]),
        llm_router=router,
        include_dedicated_routers=True,
    )
    assert "router/code" in {entry.id for entry in callable_cat.data}

    dispatched: Final = list[str]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        upstream = str(kwargs.get("model") or "")
        dispatched.append(upstream)
        return _make_model_response(
            "eu-coder-zdr-schema",
            deployment_id="dep-eu-zdr-code",
            provider="eu-sovereign",
        )

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    body: dict[str, object] = {  # mutable-ok: request payload mutated by routing hook
        "model": "router/code",
        "messages": [{"role": "user", "content": "write typed parser"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ParserOut", "schema": {"type": "object"}},
        },
        "provider": {"in_region": "eu", "sort": "latency", "require_parameters": True},
        "metadata": {"no_retention": True, "workspace_id": "ws-main"},
    }
    precheck_request_catalog_routing_raw_body(body)
    spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=body,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-user", team_id="ws-main", models=["all-proxy-models"]),
        llm_router=router,
    )
    assert spec is not None
    assert spec.original_requested_model == "router/code"
    assert spec.router_profile == "router/code"
    assert spec.resolved_primary_model == "eu-coder-zdr-schema"
    assert body["model"] == "eu-coder-zdr-schema"

    raw_resp: Final = await _call_router(router, body)
    final_resp: Final = finalize_catalog_routing_response(
        data=body,
        response=raw_resp,
        llm_router=router,
        hidden_params=_hidden_params_of(raw_resp),
    )
    assert getattr(final_resp, "model", None) == "eu-coder-zdr-schema"
    assert dispatched == ["eu-coder-zdr-schema"]

    receipt: Final = getattr(final_resp, "routing_receipt", None)
    assert isinstance(receipt, dict)
    assert receipt["requested_model"] == "router/code"
    assert receipt["resolved_model"] == "eu-coder-zdr-schema"
    assert receipt["served_model"] == "eu-coder-zdr-schema"
    assert receipt["served_provider"] == "eu-sovereign"
    assert receipt["router_profile"] == "router/code"
    assert receipt["in_region"] == "eu"

    hdrs: Final = catalog_routing_headers_from_request_data(body)
    assert hdrs["x-litellm-served-model"] == "eu-coder-zdr-schema"
    assert hdrs["x-litellm-requested-model"] == "router/code"
    assert hdrs["x-litellm-router-profile"] == "router/code"

    # When no candidate satisfies all hard constraints (e.g. CH region), fail closed before dispatch
    impossible_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "router/auto",
        "messages": [{"role": "user", "content": "impossible ch"}],
        "provider": {"in_region": "ch"},
    }
    precheck_request_catalog_routing_raw_body(impossible_body)
    with pytest.raises((NoEligibleDeploymentError, HTTPException)):
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=impossible_body,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-user", team_id="ws-main", models=["all-proxy-models"]),
            llm_router=router,
        )
    assert len(dispatched) == 1

    # Verify unwrap_no_eligible_deployment extracts NoEligibleDeploymentError cleanly into HTTPException 422
    wrapped_err: Final = RuntimeError("router failed: no eligible deployment")
    wrapped_err.__cause__ = NoEligibleDeploymentError(
        model="router/auto",
        reasons=("in_region_violation:eu-central-1",),
        code="no_eligible_deployment",
        status_code=422,
    )
    unwrapped: Final = unwrap_no_eligible_deployment(wrapped_err)
    assert isinstance(unwrapped, NoEligibleDeploymentError)
    with pytest.raises(HTTPException) as http_exc:
        raise_http_for_no_eligible_deployment(unwrapped)
    assert http_exc.value.status_code == 422


@pytest.mark.asyncio
async def test_ac3_latest_alias_dynamic_resolution_and_second_pass_readmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-3: :latest alias resolves dynamically and enforces full second-pass re-admission against stale v1 metadata."""
    # Alias placeholder claims stale v1 capabilities/low price/zdr/eu, while resolved v2 snapshot drifts
    alias_dep: Final = _public_or_regional_dep(
        model_name="assistant:latest",
        upstream_model="openai/assistant-v1-stale",
        deployment_id="dep-alias-placeholder",
        provider="eu-sovereign",
        region="eu-central-1",
        no_retention=True,
        supports_response_schema=True,
        input_cost=0.000001,
        output_cost=0.000002,
        extra_model_info={"is_latest_alias": True, "resolves_to": "assistant-202604"},
    )
    compliant_snap: Final = _public_or_regional_dep(
        model_name="assistant-202601",
        upstream_model="openai/assistant-202601",
        deployment_id="dep-snap-202601",
        provider="eu-sovereign",
        region="eu-central-1",
        no_retention=True,
        supports_response_schema=True,
        input_cost=0.000001,
        output_cost=0.000002,
    )
    drifted_expensive_snap: Final = _public_or_regional_dep(
        model_name="assistant-202604",
        upstream_model="openai/assistant-202604",
        deployment_id="dep-snap-202604",
        provider="eu-sovereign",
        region="eu-central-1",
        no_retention=False,  # Downgraded retention compared to alias placeholder!
        supports_response_schema=False,  # Missing schema capability!
        input_cost=0.0005,  # 500x price hike > max_price!
        output_cost=0.001,
    )
    us_shifted_snap: Final = _public_or_regional_dep(
        model_name="assistant-us-drift",
        upstream_model="openai/assistant-us-drift",
        deployment_id="dep-snap-us",
        provider="us-cloud",
        region="us-east-1",
        no_retention=True,
        supports_response_schema=True,
        input_cost=0.000001,
        output_cost=0.000002,
    )

    router: Final = Router(
        model_list=[alias_dep, compliant_snap, drifted_expensive_snap, us_shifted_snap],
        set_verbose=False,
        num_retries=0,
    )

    dispatched: Final = list[str]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        upstream = str(kwargs.get("model") or "")
        dispatched.append(upstream)
        return _make_model_response(upstream, deployment_id="dep-snap-202601", provider="eu-sovereign")

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    # 1. Compliant snapshot target assistant-202601 succeeds and stamps pinned snapshot in response + receipt
    gs_ok: dict[str, object] = {  # mutable-ok: test settings dict
        "latest_model_aliases": {"assistant:latest": "assistant-202601"},
    }
    ok_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "assistant:latest",
        "messages": [{"role": "user", "content": "hello snapshot"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "SnapOut", "schema": {"type": "object"}},
        },
        "provider": {"in_region": "eu", "max_price": {"prompt": 5.0}},
        "metadata": {"no_retention": True},
    }
    precheck_request_catalog_routing_raw_body(ok_body)
    ok_spec: Final = await prepare_catalog_routing_request(
        route_type="acompletion",
        data=ok_body,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-latest",
            max_budget=5.0,
            spend=0.0,
            models=["assistant:latest"],
        ),
        llm_router=router,
        general_settings=gs_ok,
    )
    assert ok_spec is not None
    assert ok_spec.original_requested_model == "assistant:latest"
    assert ok_spec.resolved_primary_model == "assistant-202601"
    assert ok_spec.latest_readmission_verified is True

    raw_resp: Final = await _call_router(router, ok_body)
    final_resp: Final = finalize_catalog_routing_response(
        data=ok_body,
        response=raw_resp,
        llm_router=router,
        hidden_params=_hidden_params_of(raw_resp),
    )
    assert getattr(final_resp, "model", None) == "assistant-202601"
    receipt: Final = getattr(final_resp, "routing_receipt", None)
    assert isinstance(receipt, dict)
    assert receipt["requested_model"] == "assistant:latest"
    assert receipt["resolved_model"] == "assistant-202601"
    assert receipt["latest_readmission_verified"] is True
    assert dispatched == ["assistant-202601"]

    # 2. Target flips dynamically to drifted snapshot assistant-202604: fails closed pre-call on price, schema, ZDR, budget
    assert resolve_latest_alias_target("assistant:latest", llm_router=router) == "assistant-202604"

    # 2a. Unit price exceeds max_price -> 422 latest_alias_readmission_failed, 0 calls
    price_hike_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "assistant:latest",
        "messages": [{"role": "user", "content": "price check"}],
        "provider": {"max_price": {"prompt": 5.0}},
    }
    precheck_request_catalog_routing_raw_body(price_hike_body)
    with pytest.raises(HTTPException) as price_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=price_hike_body,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-latest", models=["assistant:latest"]),
            llm_router=router,
        )
    assert price_exc.value.status_code == 422
    assert _http_error_code(price_exc.value) == "latest_alias_readmission_failed"

    # 2b. Remaining budget exceeded under drifted snapshot cost -> 422
    budget_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "assistant:latest",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "budget check"}],
    }
    precheck_request_catalog_routing_raw_body(budget_body)
    with pytest.raises(HTTPException) as budget_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=budget_body,
            user_api_key_dict=UserAPIKeyAuth(
                api_key="sk-low-budget",
                max_budget=0.05,
                spend=0.049,
                models=["assistant:latest"],
            ),
            llm_router=router,
        )
    assert budget_exc.value.status_code == 400
    assert _http_error_code(budget_exc.value) == "latest_alias_budget_exceeded"

    # 2c. Downgraded retention or missing response_schema -> 422
    schema_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "assistant:latest",
        "messages": [{"role": "user", "content": "zdr schema"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "X", "schema": {"type": "object"}}},
        "metadata": {"no_retention": True},
    }
    precheck_request_catalog_routing_raw_body(schema_body)
    with pytest.raises(HTTPException) as schema_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=schema_body,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-latest", models=["assistant:latest"]),
            llm_router=router,
        )
    assert schema_exc.value.status_code == 422
    assert _http_error_code(schema_exc.value) == "latest_alias_readmission_failed"

    # 2d. Out-of-region shift to US under In-Region EU -> 422
    region_drift_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "assistant:latest",
        "messages": [{"role": "user", "content": "stay eu"}],
        "provider": {"in_region": "eu"},
    }
    precheck_request_catalog_routing_raw_body(region_drift_body)
    with pytest.raises(HTTPException) as reg_exc:
        await prepare_catalog_routing_request(
            route_type="acompletion",
            data=region_drift_body,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-latest", models=["assistant:latest"]),
            llm_router=router,
            general_settings={"latest_model_aliases": {"assistant:latest": "assistant-us-drift"}},
        )
    assert reg_exc.value.status_code == 422
    assert _http_error_code(reg_exc.value) == "in_region_no_eligible_deployment"

    # All four failed re-admission attempts produced zero outbound upstream calls
    assert len(dispatched) == 1

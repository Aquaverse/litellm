"""Tests for multi-provider workspace BYOK state machine, dual-edition boundaries, and revocation circuit breaker."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from types import SimpleNamespace
from typing import Final, Protocol
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints.byok import (
    ByokAttemptResolution,
    ByokBindingCircuitState,
    ByokBindingUpsertRequest,
    ByokCredentialMode,
    ByokCredentialRotateRequest,
    ByokCredentialStatus,
    ByokCredentialUnavailableError,
    ByokCredentialUpsertRequest,
    ByokStateManager,
    ByokUnavailableReason,
    CredentialSourceKind,
    admit_byok_queued_batch_item,
    mark_byok_stream_output_delivered,
    prepare_byok_request_context,
    raise_http_for_byok_error,
    reset_byok_attempt_tracker,
    reset_byok_state_manager,
    set_byok_state_manager,
    submit_byok_queued_batch_item,
    unwrap_byok_credential_error,
)
from litellm.proxy.credential_endpoints.byok.endpoints import router as byok_router
from litellm.proxy.credential_endpoints.user_provider_credentials import (
    delete_workspace_provider_credential,
    get_workspace_provider_credential,
    list_workspace_provider_credentials,
    upsert_workspace_provider_credential,
)
from litellm.proxy.spend_tracking.budget_quarantine import (
    BudgetQuarantineCoordinator,
    BudgetQuarantineRefusalError,
    DeploymentBillingEdition,
    ScopeCapacityAndBudgetConfig,
)
from litellm.proxy.utils import PrismaClient
from litellm.router import Router
from litellm.types.proxy.management_endpoints.key_requests import LiteLLMKeyType
from litellm.types.utils import Choices, Message, ModelResponse, Usage


class _HasAsyncRouterCall(Protocol):
    async def acompletion(self, **kwargs: object) -> object: ...


async def _dispatch_router(router: object, body: Mapping[str, object]) -> object:
    if not has_attributes(router, _HasAsyncRouterCall, "acompletion"):
        raise TypeError("Router lacks async acompletion")
    return await router.acompletion(**body)


def _error_code(exc: HTTPException) -> str:
    detail: Final = as_str_mapping(exc.detail)
    err: Final = as_str_mapping(detail.get("error")) if detail is not None else None
    return str(err.get("code") or "") if err is not None else ""


def _extract_byok_resolution(body: Mapping[str, object]) -> ByokAttemptResolution:
    meta: Final = as_str_mapping(body.get("metadata")) or {}
    raw_res: Final[object] = meta.get("_byok_last_resolution")
    assert isinstance(raw_res, ByokAttemptResolution)
    return raw_res


def _make_prisma_stub(table: object) -> PrismaClient:
    db_holder: Final = SimpleNamespace(litellm_userprovidercredentials=table)
    client: Final = MagicMock(spec=PrismaClient)
    client.db = db_holder
    client.writer_db = db_holder
    return client


def _make_response(model_name: str, content: str = "ok") -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-byok-test",
        model=model_name,
        choices=[Choices(index=0, message=Message(role="assistant", content=content), finish_reason="stop")],
        usage=Usage(prompt_tokens=12, completion_tokens=6, total_tokens=18),
    )


class _FakeProviderCredentialsTable:
    def __init__(self) -> None:
        self._rows: Final[dict[tuple[str, str], dict[str, object]]] = {}  # mutable-ok: in-memory test DB table

    def dump_raw_text(self) -> str:
        return str(self._rows)

    async def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> SimpleNamespace:
        key_pair: Final = as_str_mapping(where.get("user_id_credential_name")) or {}
        row_key: Final = (str(key_pair.get("user_id") or ""), str(key_pair.get("credential_name") or ""))
        if row_key in self._rows:
            upd: Final = as_str_mapping(data.get("update")) or {}
            self._rows[row_key].update(upd)
        else:
            crt: Final = as_str_mapping(data.get("create")) or {}
            self._rows[row_key] = dict(crt)
        return SimpleNamespace(**self._rows[row_key])

    async def find_unique(self, *, where: Mapping[str, object]) -> SimpleNamespace | None:
        key_pair: Final = as_str_mapping(where.get("user_id_credential_name")) or {}
        row_key: Final = (str(key_pair.get("user_id") or ""), str(key_pair.get("credential_name") or ""))
        row: Final = self._rows.get(row_key)
        return SimpleNamespace(**row) if row is not None else None

    async def find_many(self, *, where: Mapping[str, object]) -> list[SimpleNamespace]:
        uid: Final = str(where.get("user_id") or "")
        return [SimpleNamespace(**row) for (r_uid, _), row in sorted(self._rows.items()) if r_uid == uid]

    async def delete_many(self, *, where: Mapping[str, object]) -> int:
        uid: Final = str(where.get("user_id") or "")
        cname: Final = str(where.get("credential_name") or "")
        existed: Final = (uid, cname) in self._rows
        self._rows.pop((uid, cname), None)
        return 1 if existed else 0


@pytest.fixture(autouse=True)
def clean_byok_singletons(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    orig_callbacks: Final = list(litellm.callbacks)
    reset_byok_state_manager()
    reset_byok_attempt_tracker()
    yield
    monkeypatch.setattr(litellm, "callbacks", orig_callbacks)
    reset_byok_state_manager()
    reset_byok_attempt_tracker()


@pytest.mark.asyncio
async def test_ac1_multi_vendor_byok_write_only_isolation_and_on_prem_zero_platform_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-1: Multi-vendor write-only encrypted storage, workspace isolation, and strict on-prem zero fallback."""
    coord: Final = BudgetQuarantineCoordinator()
    coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-onprem",
            edition=DeploymentBillingEdition.ON_PREM_LICENSE,
            local_token_quota_limit=100000,
        )
    )
    mgr: Final = ByokStateManager(signing_key="test-master-salt-key-001", budget_coordinator=coord)
    set_byok_state_manager(mgr)

    # 1. Gateway inference token confusion must be rejected cleanly
    gateway_token: Final = "sk-litellm-proxy-ws-a-token"
    mgr.register_gateway_inference_token(gateway_token)
    with pytest.raises(HTTPException) as gw_exc:
        mgr.upsert_credential(
            ByokCredentialUpsertRequest(
                workspace_id="ws-onprem",
                credential_name="bad-gw-key",
                provider="openai",
                api_key=gateway_token,
            ),
            actor_id="admin-ws-a",
            caller_gateway_token=gateway_token,
        )
    assert gw_exc.value.status_code == 400
    assert _error_code(gw_exc.value) == "byok_gateway_key_confusion_forbidden"

    # 2. Store encrypted credentials across multiple providers & persist via LiteLLM_UserProviderCredentials bridge
    raw_openai_secret: Final = "sk-cust-openai-unique-998877"
    raw_anthropic_secret: Final = "sk-ant-cust-unique-665544"
    env_openai: Final = mgr.upsert_credential(
        ByokCredentialUpsertRequest(
            workspace_id="ws-onprem",
            credential_name="openai-prod",
            provider="openai",
            api_key=raw_openai_secret,
            api_base="https://api.openai.example.test/v1",
        ),
        actor_id="admin-onprem",
    )
    env_anthropic: Final = mgr.upsert_credential(
        ByokCredentialUpsertRequest(
            workspace_id="ws-onprem",
            credential_name="anthropic-prod",
            provider="anthropic",
            api_key=raw_anthropic_secret,
        ),
        actor_id="admin-onprem",
    )
    assert raw_openai_secret not in env_openai.ciphertext
    assert raw_anthropic_secret not in env_anthropic.ciphertext

    # Verify DB bridge stores only ciphertext envelopes (zero plaintext)
    fake_table: Final = _FakeProviderCredentialsTable()
    fake_prisma: Final = _make_prisma_stub(fake_table)
    await upsert_workspace_provider_credential(fake_prisma, env_openai)
    await upsert_workspace_provider_credential(fake_prisma, env_anthropic)
    raw_db_dump: Final = fake_table.dump_raw_text()
    assert raw_openai_secret not in raw_db_dump
    assert raw_anthropic_secret not in raw_db_dump
    loaded_db: Final = await get_workspace_provider_credential(fake_prisma, "ws-onprem", "openai-prod")
    assert loaded_db is not None and loaded_db.version == 1
    assert len(await list_workspace_provider_credentials(fake_prisma, "ws-onprem")) == 2

    # Verify HTTP management surface enforces role separation & hides all secret material
    app: Final = FastAPI()
    app.include_router(byok_router)
    active_auth: dict[str, UserAPIKeyAuth] = {  # mutable-ok: swaps caller auth per HTTP request
        "user": UserAPIKeyAuth(
            api_key="sk-ws-b-admin",
            user_id="user-b",
            team_id="ws-other",
            user_role=LitellmUserRoles.INTERNAL_USER,
            key_type=LiteLLMKeyType.MANAGEMENT,
        )
    }

    async def override_auth() -> UserAPIKeyAuth:
        return active_auth["user"]

    app.dependency_overrides[user_api_key_auth] = override_auth
    client: Final = TestClient(app)

    # Workspace B cannot inspect Workspace A credentials
    cross_resp: Final = client.get("/management/v1/byok/credentials", params={"workspace_id": "ws-onprem"})
    assert cross_resp.status_code == 403
    assert cross_resp.json()["detail"]["error"]["code"] == "byok_cross_workspace_forbidden"

    # Inference-only key cannot manage BYOK credentials even inside same workspace
    active_auth["user"] = UserAPIKeyAuth(
        api_key="sk-infer-only",
        user_id="infer-1",
        team_id="ws-onprem",
        user_role=LitellmUserRoles.CUSTOMER,
        key_type=LiteLLMKeyType.LLM_API,
    )
    infer_resp: Final = client.get("/management/v1/byok/credentials", params={"workspace_id": "ws-onprem"})
    assert infer_resp.status_code == 403
    assert infer_resp.json()["detail"]["error"]["code"] == "management_authorization_required"

    # Workspace A admin sees sanitized view with zero secret material or substring
    active_auth["user"] = UserAPIKeyAuth(
        api_key="sk-ws-a-admin",
        user_id="admin-a",
        team_id="ws-onprem",
        user_role=LitellmUserRoles.INTERNAL_USER,
        key_type=LiteLLMKeyType.MANAGEMENT,
        metadata={"workspace_role": "owner"},
    )
    list_resp: Final = client.get("/management/v1/byok/credentials", params={"workspace_id": "ws-onprem"})
    assert list_resp.status_code == 200
    assert raw_openai_secret not in list_resp.text
    assert raw_openai_secret[-6:] not in list_resp.text
    assert raw_anthropic_secret not in list_resp.text

    # 3. On-Prem License edition forbids byok_then_platform at configuration time
    bad_bind: Final = client.post(
        "/management/v1/byok/bindings",
        json={
            "workspace_id": "ws-onprem",
            "scope_key": "chat",
            "provider": "openai",
            "credential_name": "openai-prod",
            "edition": "on_prem_license",
            "mode": "byok_then_platform",
            "platform_billing_disclosure_accepted": True,
        },
    )
    assert bad_bind.status_code == 422
    assert bad_bind.json()["detail"]["error"]["code"] == "on_prem_platform_fallback_prohibited"

    ok_bind: Final = client.post(
        "/management/v1/byok/bindings",
        json={
            "workspace_id": "ws-onprem",
            "scope_key": "chat",
            "provider": "openai",
            "credential_name": "openai-prod",
            "edition": "on_prem_license",
            "mode": "byok_only",
        },
    )
    assert ok_bind.status_code == 200

    # Configure Router with a platform deployment key that must NEVER be used on On-Prem failures
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-onprem-test",
                "litellm_params": {
                    "model": "openai/gpt-onprem-test",
                    "api_key": "sk-platform-forbidden",
                    "custom_llm_provider": "openai",
                },
            }
        ],
        set_verbose=False,
        num_retries=1,
    )

    used_keys: Final = list[str]()
    should_fail_byok: Final[list[bool]] = [False]  # mutable-ok: toggles upstream fault injection

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        api_key: Final = str(kwargs.get("api_key") or "")
        used_keys.append(api_key)
        if api_key == raw_openai_secret and should_fail_byok[0]:
            raise RuntimeError("401 invalid customer key")
        return _make_response("gpt-onprem-test")

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    # 4a. Approved customer BYOK call succeeds cleanly with zero platform receivable
    ok_req: dict[str, object] = {  # mutable-ok: request payload mutated by BYOK hook
        "model": "gpt-onprem-test",
        "messages": [{"role": "user", "content": "hello on-prem"}],
    }
    sub_ok: Final = prepare_byok_request_context(
        data=ok_req,
        workspace_id="ws-onprem",
        provider="openai",
        scope_key="chat",
        caller_workspace_id="ws-onprem",
        manager=mgr,
    )
    _ = await _dispatch_router(router, ok_req)
    ok_res: Final = _extract_byok_resolution(ok_req)
    _ = mgr.settle_attempt_cost(resolution=ok_res, request_id=sub_ok.work_id, actual_cost_usd="0.25")
    assert used_keys == [raw_openai_secret]

    # 4b. Customer BYOK upstream failure + retry must never switch to sk-platform-forbidden
    should_fail_byok[0] = True
    fail_req: dict[str, object] = {  # mutable-ok: request payload
        "model": "gpt-onprem-test",
        "messages": [{"role": "user", "content": "fail cleanly"}],
    }
    _ = prepare_byok_request_context(
        data=fail_req,
        workspace_id="ws-onprem",
        provider="openai",
        scope_key="chat",
        caller_workspace_id="ws-onprem",
        manager=mgr,
    )
    with pytest.raises((ByokCredentialUnavailableError, litellm.APIConnectionError)) as retry_exc:
        _ = await _dispatch_router(router, fail_req)
    unwrapped_onprem: Final = unwrap_byok_credential_error(retry_exc.value)
    assert unwrapped_onprem is not None
    assert unwrapped_onprem.code == "credential_unavailable"
    assert "sk-platform-forbidden" not in used_keys

    # 4c. On-Prem missing BYOK & queued Batch item after deletion both incur zero platform calls and zero receivables
    deleted: Final = await delete_workspace_provider_credential(fake_prisma, None, "ws-onprem", "openai-prod")
    assert deleted is True
    queued: Final = submit_byok_queued_batch_item(
        workspace_id="ws-onprem",
        provider="openai",
        scope_key="chat",
        caller_workspace_id="ws-onprem",
        manager=mgr,
    )
    mgr.revoke_credential(workspace_id="ws-onprem", credential_name="openai-prod", actor_id="admin-onprem")
    with pytest.raises(ByokCredentialUnavailableError) as q_exc:
        admit_byok_queued_batch_item(queued, caller_workspace_id="ws-onprem", manager=mgr)
    assert q_exc.value.code == "credential_unavailable"

    ledger: Final = mgr.get_workspace_ledger_summary(workspace_id="ws-onprem")
    assert ledger.total_platform_receivable_nanos == 0
    assert ledger.platform_fallback_attempt_count == 0
    assert ledger.total_external_vendor_direct_estimate_nanos == 250_000_000
    assert raw_openai_secret not in str(mgr.list_audit_events(workspace_id="ws-onprem"))


@pytest.mark.asyncio
async def test_ac2_saas_byok_only_default_vs_authorized_platform_fallback_and_dual_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-2: SaaS defaults to byok_only, authorizes platform fallback only with disclosure + budget, splits ledgers."""
    coord: Final = BudgetQuarantineCoordinator()
    coord.configure_scope(
        ScopeCapacityAndBudgetConfig(
            scope_id="ws-saas",
            edition=DeploymentBillingEdition.SAAS,
            hard_budget_limit_nanos=1_000_000_000,  # $1.00 platform budget
        )
    )
    mgr: Final = ByokStateManager(signing_key="test-saas-salt-key-002", budget_coordinator=coord)
    set_byok_state_manager(mgr)

    _ = mgr.upsert_credential(
        ByokCredentialUpsertRequest(
            workspace_id="ws-saas",
            credential_name="cust-openai",
            provider="openai",
            api_key="sk-cust-saas-v1",
        )
    )

    # Attempting to enable byok_then_platform without disclosure acceptance fails closed (422)
    with pytest.raises(HTTPException) as disc_exc:
        mgr.upsert_binding(
            ByokBindingUpsertRequest(
                workspace_id="ws-saas",
                scope_key="app-1",
                provider="openai",
                credential_name="cust-openai",
                edition=DeploymentBillingEdition.SAAS,
                mode=ByokCredentialMode.BYOK_THEN_PLATFORM,
                platform_billing_disclosure_accepted=False,
            )
        )
    assert disc_exc.value.status_code == 422
    assert _error_code(disc_exc.value) == "platform_billing_disclosure_required"

    # 1. Default byok_only blocks platform fallback when customer key fails upstream
    _ = mgr.upsert_binding(
        ByokBindingUpsertRequest(
            workspace_id="ws-saas",
            scope_key="app-1",
            provider="openai",
            credential_name="cust-openai",
            edition=DeploymentBillingEdition.SAAS,
            mode=ByokCredentialMode.BYOK_ONLY,
        )
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-saas-test",
                "litellm_params": {
                    "model": "openai/gpt-saas-test",
                    "api_key": "sk-platform-main",
                    "custom_llm_provider": "openai",
                },
            }
        ],
        set_verbose=False,
        num_retries=1,
    )

    seen_calls: Final = list[str]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        used_key: Final = str(kwargs.get("api_key") or "")
        seen_calls.append(used_key)
        if used_key == "sk-cust-saas-v1":
            raise RuntimeError("503 upstream provider rate limit")
        return _make_response("gpt-saas-test")

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    body_only: dict[str, object] = {  # mutable-ok: request payload
        "model": "gpt-saas-test",
        "messages": [{"role": "user", "content": "try byok_only"}],
    }
    _ = prepare_byok_request_context(
        data=body_only,
        workspace_id="ws-saas",
        provider="openai",
        scope_key="app-1",
        caller_workspace_id="ws-saas",
        estimated_platform_cost_usd="0.40",
        manager=mgr,
    )
    with pytest.raises((ByokCredentialUnavailableError, litellm.APIConnectionError)) as only_exc:
        _ = await _dispatch_router(router, body_only)
    assert unwrap_byok_credential_error(only_exc.value) is not None
    assert seen_calls == ["sk-cust-saas-v1"]

    # 2. Explicit byok_then_platform + disclosure switches Attempt 2 to sk-platform-main & settles receivable
    _ = mgr.upsert_binding(
        ByokBindingUpsertRequest(
            workspace_id="ws-saas",
            scope_key="app-1",
            provider="openai",
            credential_name="cust-openai",
            edition=DeploymentBillingEdition.SAAS,
            mode=ByokCredentialMode.BYOK_THEN_PLATFORM,
            platform_billing_disclosure_accepted=True,
        ),
        actor_id="ws-saas-owner",
    )
    reset_byok_attempt_tracker()

    body_fallback: dict[str, object] = {  # mutable-ok: request payload
        "model": "gpt-saas-test",
        "messages": [{"role": "user", "content": "allow platform fallback"}],
    }
    sub_fb: Final = prepare_byok_request_context(
        data=body_fallback,
        workspace_id="ws-saas",
        provider="openai",
        scope_key="app-1",
        caller_workspace_id="ws-saas",
        estimated_platform_cost_usd="0.40",
        manager=mgr,
    )
    _ = await _dispatch_router(router, body_fallback)
    assert seen_calls == ["sk-cust-saas-v1", "sk-cust-saas-v1", "sk-platform-main"]

    fb_res: Final = _extract_byok_resolution(body_fallback)
    _ = mgr.settle_attempt_cost(resolution=fb_res, request_id=sub_fb.work_id, actual_cost_usd="0.35")

    # Settle an earlier direct customer BYOK usage to verify ledger separates receivables vs direct vendor estimate
    sub_direct: Final = mgr.create_work_submission(workspace_id="ws-saas", provider="openai", scope_key="app-1")
    _ = mgr.settle_attempt_cost(
        resolution=fb_res.model_copy(
            update={
                "work_id": sub_direct.work_id,
                "attempt_id": "att-direct-1",
                "source": CredentialSourceKind.CUSTOMER_BYOK,
                "source_switched": False,
                "switch_reason": None,
                "platform_reservation_attempt_id": None,
            }
        ),
        request_id=sub_direct.work_id,
        actual_cost_usd="0.50",
    )

    ledger: Final = mgr.get_workspace_ledger_summary(workspace_id="ws-saas")
    assert ledger.total_platform_receivable_nanos == 350_000_000
    assert ledger.total_external_vendor_direct_estimate_nanos == 500_000_000
    assert any(evt.event_type == "credential_source_switch" for evt in mgr.list_audit_events(workspace_id="ws-saas"))

    # 3. Fallback must fail closed when output/tool delivery already started OR when platform budget is insufficient
    delivered_sub: Final = mgr.create_work_submission(workspace_id="ws-saas", provider="openai", scope_key="app-1")
    mark_byok_stream_output_delivered(delivered_sub.work_id, manager=mgr)
    with pytest.raises(ByokCredentialUnavailableError) as deliv_exc:
        _ = mgr.resolve_attempt_credential(
            submission=delivered_sub,
            attempt_index=2,
            prior_byok_failure=ByokUnavailableReason.PROVIDER_UNAVAILABLE,
            caller_workspace_id="ws-saas",
        )
    assert deliv_exc.value.code == "credential_unavailable"

    overbudget_sub: Final = mgr.create_work_submission(workspace_id="ws-saas", provider="openai", scope_key="app-1")
    with pytest.raises(BudgetQuarantineRefusalError):
        _ = mgr.resolve_attempt_credential(
            submission=overbudget_sub,
            attempt_index=2,
            prior_byok_failure=ByokUnavailableReason.PROVIDER_UNAVAILABLE,
            estimated_platform_cost_usd="5.00",  # Remaining budget is $0.65
            caller_workspace_id="ws-saas",
        )


@pytest.mark.asyncio
async def test_ac3_revocation_and_rotation_circuit_breaker_overrides_fallback_and_recovers_new_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-3: Normal rotation switches to v2; revocation/rotation_failed locks sync/queue/retry; rebind restores new only."""
    mgr: Final = ByokStateManager(signing_key="test-circuit-salt-key-003")
    set_byok_state_manager(mgr)

    _ = mgr.upsert_credential(
        ByokCredentialUpsertRequest(
            workspace_id="ws-cb",
            credential_name="primary-openai",
            provider="openai",
            api_key="sk-cust-v1",
        )
    )
    _ = mgr.upsert_binding(
        ByokBindingUpsertRequest(
            workspace_id="ws-cb",
            scope_key="agent",
            provider="openai",
            credential_name="primary-openai",
            edition=DeploymentBillingEdition.SAAS,
            mode=ByokCredentialMode.BYOK_THEN_PLATFORM,  # Even with platform fallback enabled!
            platform_billing_disclosure_accepted=True,
        ),
        actor_id="owner-cb",
    )

    # 1. Normal rotation v1 -> v2 immediately routes new attempts to v2 only
    rotated: Final = mgr.rotate_credential(
        workspace_id="ws-cb",
        credential_name="primary-openai",
        request=ByokCredentialRotateRequest(new_api_key="sk-cust-v2"),
        actor_id="owner-cb",
    )
    assert rotated.version == 2
    assert rotated.status == ByokCredentialStatus.ACTIVE
    sub_rot: Final = mgr.create_work_submission(workspace_id="ws-cb", provider="openai", scope_key="agent")
    res_v2: Final = mgr.resolve_attempt_credential(submission=sub_rot, caller_workspace_id="ws-cb")
    assert res_v2.credential_version == 2
    assert res_v2.resolved_api_key == "sk-cust-v2"

    # Pre-submit queued Batch item and pre-arm an in-flight Router retry scenario
    pre_lock_batch: Final = submit_byok_queued_batch_item(
        workspace_id="ws-cb",
        provider="openai",
        scope_key="agent",
        caller_workspace_id="ws-cb",
        manager=mgr,
    )

    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-cb-test",
                "litellm_params": {
                    "model": "openai/gpt-cb-test",
                    "api_key": "sk-platform-should-stay-blocked",
                    "custom_llm_provider": "openai",
                },
            }
        ],
        set_verbose=False,
        num_retries=1,
    )

    dispatched_keys: Final = list[str]()

    async def fake_acompletion(*args: object, **kwargs: object) -> ModelResponse:
        _ = args
        used_key: Final = str(kwargs.get("api_key") or "")
        dispatched_keys.append(used_key)
        if used_key == "sk-cust-v2":
            # Mid-retry admin revocation triggers while Attempt 1 fails!
            mgr.revoke_credential(workspace_id="ws-cb", credential_name="primary-openai", actor_id="sec-admin")
            raise RuntimeError("503 transient failure during revocation")
        return _make_response("gpt-cb-test")

    monkeypatch.setattr(litellm.openai_chat_completions, "acompletion", fake_acompletion)

    inflight_body: dict[str, object] = {  # mutable-ok: request payload
        "model": "gpt-cb-test",
        "messages": [{"role": "user", "content": "in-flight retry when revoked"}],
    }
    sub_inflight: Final = prepare_byok_request_context(
        data=inflight_body,
        workspace_id="ws-cb",
        provider="openai",
        scope_key="agent",
        caller_workspace_id="ws-cb",
        manager=mgr,
    )
    with pytest.raises((ByokCredentialUnavailableError, litellm.APIConnectionError)) as inflight_exc:
        _ = await _dispatch_router(router, inflight_body)
    byok_err: Final = unwrap_byok_credential_error(inflight_exc.value)
    assert byok_err is not None
    assert byok_err.code == "credential_unavailable"
    assert byok_err.circuit_state == ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED
    assert byok_err.unavailable_reason == ByokUnavailableReason.ADMIN_REVOKED
    assert dispatched_keys == ["sk-cust-v2"]  # Zero Attempt 2 platform fallback!

    with pytest.raises(HTTPException) as http_conv_exc:
        raise_http_for_byok_error(byok_err)
    assert http_conv_exc.value.status_code == 422

    # Queued Batch item and new sync request are BOTH blocked immediately while locked
    with pytest.raises(ByokCredentialUnavailableError) as batch_exc:
        _ = admit_byok_queued_batch_item(pre_lock_batch, caller_workspace_id="ws-cb", manager=mgr)
    assert batch_exc.value.code == "credential_unavailable"

    new_blocked_sub: Final = mgr.create_work_submission(workspace_id="ws-cb", provider="openai", scope_key="agent")
    with pytest.raises(ByokCredentialUnavailableError) as new_exc:
        _ = mgr.resolve_attempt_credential(submission=new_blocked_sub, caller_workspace_id="ws-cb")
    assert new_exc.value.code == "credential_unavailable"

    # Explicit admin recovery without acknowledge flag fails 409
    _ = mgr.upsert_credential(
        ByokCredentialUpsertRequest(
            workspace_id="ws-cb",
            credential_name="primary-openai-replacement",
            provider="openai",
            api_key="sk-cust-v3",
        )
    )
    with pytest.raises(HTTPException) as unack_exc:
        mgr.upsert_binding(
            ByokBindingUpsertRequest(
                workspace_id="ws-cb",
                scope_key="agent",
                provider="openai",
                credential_name="primary-openai-replacement",
                edition=DeploymentBillingEdition.SAAS,
                mode=ByokCredentialMode.BYOK_THEN_PLATFORM,
                platform_billing_disclosure_accepted=True,
                acknowledge_action_required_recovery=False,
            )
        )
    assert unack_exc.value.status_code == 409

    # Admin explicit recovery restores ONLY newly submitted work, NEVER pre-lock Batch items or prior failed work
    recovered: Final = mgr.upsert_binding(
        ByokBindingUpsertRequest(
            workspace_id="ws-cb",
            scope_key="agent",
            provider="openai",
            credential_name="primary-openai-replacement",
            edition=DeploymentBillingEdition.SAAS,
            mode=ByokCredentialMode.BYOK_THEN_PLATFORM,
            platform_billing_disclosure_accepted=True,
            acknowledge_action_required_recovery=True,
        ),
        actor_id="owner-cb",
    )
    assert recovered.circuit_state == ByokBindingCircuitState.ACTIVE

    with pytest.raises(ByokCredentialUnavailableError):
        _ = mgr.resolve_attempt_credential(submission=sub_inflight, caller_workspace_id="ws-cb")
    with pytest.raises(ByokCredentialUnavailableError):
        _ = admit_byok_queued_batch_item(pre_lock_batch, caller_workspace_id="ws-cb", manager=mgr)

    fresh_sub: Final = mgr.create_work_submission(workspace_id="ws-cb", provider="openai", scope_key="agent")
    fresh_res: Final = mgr.resolve_attempt_credential(submission=fresh_sub, caller_workspace_id="ws-cb")
    assert fresh_res.resolved_api_key == "sk-cust-v3"

    # Simulated rotation_failed also trips credential_action_required and overrides byok_then_platform
    with pytest.raises(HTTPException) as rot_fail_exc:
        _ = mgr.rotate_credential(
            workspace_id="ws-cb",
            credential_name="primary-openai-replacement",
            request=ByokCredentialRotateRequest(
                new_api_key="sk-cust-v4-bad",
                simulate_rotation_failure=True,
                failure_detail="upstream vault rejected key rotation",
            ),
            actor_id="owner-cb",
        )
    assert rot_fail_exc.value.status_code == 422
    assert _error_code(rot_fail_exc.value) == "byok_rotation_failed"

    post_rot_fail_sub: Final = mgr.create_work_submission(workspace_id="ws-cb", provider="openai", scope_key="agent")
    with pytest.raises(ByokCredentialUnavailableError) as lock_after_rot:
        _ = mgr.resolve_attempt_credential(submission=post_rot_fail_sub, caller_workspace_id="ws-cb")
    assert lock_after_rot.value.unavailable_reason == ByokUnavailableReason.ROTATION_FAILED
    assert lock_after_rot.value.circuit_state == ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED

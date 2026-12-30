"""Revalidate a managed dispatch against the current device, policy, and reservation."""

from __future__ import annotations

import asyncio
from typing import Final

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.llms.openai.chat_attempts import ChatAttempt

from .gateway_ledger import Snapshot, can_restore, denial, record_dispatches
from .gateway_providers import live_router
from .gateway_runtime import (
    Managed,
    admission_snapshot,
    admission_transaction,
)
from .gateway_setup import DeviceAccess
from .key_projection import device_models
from .store import GatewayDB


async def _device(db: GatewayDB, managed: Managed, org: str, model: str) -> DeviceAccess:
    if not await can_restore(db, managed.call_id, managed.key, managed.preference_key):
        raise HTTPException(403, "managed_policy_changed")
    rows: Final = await db.query_raw(
        """SELECT k.token, b.member_id, COALESCE(o.models, '{}') AS organization_models,
                  COALESCE(t.models, '{}') AS team_models, COALESCE(u.models, '{}') AS member_models
           FROM "AskPepio_InstanceKeyBinding" b
           JOIN "LiteLLM_VerificationToken" k ON k.token=b.key_id AND k.organization_id=b.org_id
               AND k.user_id=b.member_id AND k.team_id IS NOT DISTINCT FROM b.team_id
           JOIN "LiteLLM_OrganizationTable" o ON o.organization_id=b.org_id
           JOIN "LiteLLM_UserTable" u ON u.user_id=b.member_id AND u.organization_id=b.org_id
           LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id=b.team_id AND t.organization_id=b.org_id
           WHERE b.org_id=$1 AND b.key_id=$2 AND b.is_current AND b.status='active'
               AND $3=ANY(k.models) AND (b.team_id IS NULL OR (t.team_id IS NOT NULL AND NOT t.blocked))""",
        org,
        managed.key,
        model,
    )
    if not rows:
        raise HTTPException(403, "outside_model_scope")
    return DeviceAccess.model_validate(rows[0])


def _recipient(model: str) -> frozenset[str]:
    router: Final = live_router()
    if router is None:
        raise HTTPException(403, "managed_backup_unavailable")
    deployments: Final = router.registry().deployments(model, source="routable")
    if not deployments:
        raise HTTPException(403, "managed_backup_unavailable")
    params: Final = (as_str_mapping(deployment["litellm_params"]) or {} for deployment in deployments)
    return frozenset(str(row.get("api_base") or row.get("base_url") or "").rstrip("/") for row in params)


def _is_backup_reservation(attempt: ChatAttempt, model: str) -> bool:
    return attempt.kind == "fallback" and attempt.state == "reserved" and attempt.model_group == model


async def authorize(
    managed: Managed,
    org: str,
    model: str,
    *,
    attempts: tuple[ChatAttempt, ...] = (),
) -> None:
    switching: Final = model != managed.model
    if switching and (model != managed.fallback_model or managed.tools):
        raise HTTPException(403, "managed_backup_forbidden")
    if attempts and (not switching or not _is_backup_reservation(attempts[-1], model)):
        raise HTTPException(403, "managed_routing_mismatch")
    input_tokens: Final = (
        8
        + 12 * len(managed.messages)
        + await asyncio.to_thread(token_counter, model=model, text="\n".join(str(m.content) for m in managed.messages))
        if switching
        else 0
    )
    async with admission_transaction(managed.store, org, managed.call_id) as db:
        device: Final = await _device(db, managed, org, model)
        current: Final = await admission_snapshot(db, org, managed.key, managed.context_id, model)
        rule, details = current.model, current.details
        if rule is None or details is None:
            raise HTTPException(403, "outside_model_scope")
        if model not in device_models(
            current.catalog, device.member_id, device.organization_models, device.team_models, device.member_models
        ) or not current.catalog.permits_providers(device.member_id, details.providers):
            raise HTTPException(403, "outside_model_scope")
        if not switching:
            return
        primary: Final = await admission_snapshot(db, org, managed.key, managed.context_id, managed.model)
        recipients: Final = _recipient(model)
        if primary.model is None or primary.model.fallback_model != model or primary.details is None:
            raise HTTPException(403, "managed_backup_forbidden")
        if primary.details.providers != details.providers or details.providers not in (("openai",), ("chatgpt",)):
            raise HTTPException(403, "managed_backup_recipient_mismatch")
        if len(recipients) != 1 or recipients != _recipient(managed.model):
            raise HTTPException(403, "managed_backup_recipient_mismatch")
        rate: Final = details.rate
        output: Final = managed.output_limit or (rate.output_limit if rate else None)
        if details.max_input_tokens and input_tokens > details.max_input_tokens:
            raise HTTPException(422, "input_limit")
        if details.max_output_tokens and output and output > details.max_output_tokens:
            raise HTTPException(422, "output_limit")
        estimate: Final = rate.price(input_tokens, output or 0) if rate and (output or not rate.output_price) else None
        rejected: Final = await denial(
            db,
            org,
            device.member_id,
            model,
            rule.daily_limit,
            estimate,
            missing_limit=rate is not None and output is None,
            transferring_call=managed.call_id,
        )
        if rejected:
            raise HTTPException(429 if rejected in ("budget_exceeded", "daily_limit") else 403, rejected)
        if not attempts:
            return
        snapshot: Final = Snapshot(
            rate=rate,
            model_name=rule.name,
            catalog_version=current.catalog_version,
            usd_cny_rate=current.fx,
            provider_id=rule.provider_id,
            provider_name=", ".join(details.providers),
            provider_version=current.provider_version or None,
            upstream_code=rule.code,
        )
        updated: Final = await db.query_raw(
            """UPDATE "AskPepio_GatewayCall" SET model=$3, reserved=$4, snapshot=$5::jsonb,
            audit=jsonb_set(audit,'{requested_model}',to_jsonb(model))
            WHERE org_id=$1 AND call_id=$2 AND model=$6 AND status='pending' RETURNING call_id""",
            org,
            managed.call_id,
            model,
            estimate or 0,
            snapshot.model_dump_json(),
            managed.model,
        )
        if not updated:
            raise HTTPException(409, "managed_reservation_changed")
        await asyncio.wait_for(record_dispatches(db, org, managed.call_id, attempts), timeout=1)

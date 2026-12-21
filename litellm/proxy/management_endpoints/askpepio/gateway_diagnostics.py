"""Organization-scoped setup diagnostics without raw configuration or message content."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Final

from .gateway_ledger import Settings
from .gateway_providers import approvals_for
from .store import GatewayDB

EARLY_FAILURES: Final = (
    "gateway_not_configured",
    "managed_text_chat_required",
    "managed_payload_too_large",
    "provider_not_approved",
    "provider_disabled",
    "provider_model_not_approved",
    "provider_credential_unavailable",
    "invalid_provider_approvals",
    "unknown_provider",
    "output_limit",
    "conflicting_output_limits",
)
_FAILURES: Final = EARLY_FAILURES + (
    "model_disabled",
    "outside_model_scope",
    "privacy_blocked",
    "input_limit",
    "daily_limit",
    "missing_price",
    "budget_exceeded",
)


async def provider_details(
    db: GatewayDB, org: str, settings: Settings, candidates: tuple[str, ...]
) -> Mapping[str, object]:
    approvals: Final = approvals_for(org)
    results: Final = await db.query_raw(
        """SELECT DISTINCT ON (snapshot->>'provider_id',snapshot->>'approval_version')
        snapshot->>'provider_id' AS provider_id, snapshot->>'approval_version' AS approval_version,
        status, created_at FROM "AskPepio_GatewayCall"
        WHERE org_id=$1 AND status IN ('settled','unpriced','failed')
        AND snapshot->>'provider_version'=$2 AND snapshot->>'provider_id' IS NOT NULL
        ORDER BY snapshot->>'provider_id',snapshot->>'approval_version',created_at DESC""",
        org,
        str(settings.version),
    )
    return {
        **settings.model_dump(),
        "approvals": tuple(
            {
                "protocol": rule.protocol,
                "endpoint": rule.endpoint,
                "credential": rule.credential,
                "version": rule.version,
                "credential_ready": bool(os.getenv(rule.credential, "").strip()),
                "models": {model: code for model, code in rule.models.items() if model in candidates},
            }
            for rule in approvals
        ),
        "connections": results,
    }


async def diagnostics(db: GatewayDB, org: str) -> Mapping[str, object]:
    changes: Final = await db.query_raw(
        """WITH recent AS (
            SELECT resource,version,created_at,actor,operation_id,payload
            FROM "AskPepio_GatewayRevision"
            WHERE org_id=$1 AND (resource IN ('models','providers','privacy','budgets')
                                  OR resource LIKE 'admin-access/%')
            ORDER BY created_at DESC,resource,version DESC LIMIT 100
        )
        SELECT CASE WHEN n.resource LIKE 'admin-access/%' THEN 'permissions' ELSE n.resource END AS resource,
          n.version,n.created_at,n.actor,n.operation_id,
          jsonb_array_length(coalesce(n.payload->(CASE n.resource WHEN 'models' THEN 'models'
             WHEN 'providers' THEN 'items' WHEN 'privacy' THEN 'keywords' WHEN 'budgets' THEN 'rules'
             ELSE 'scopes' END),'[]'::jsonb)) AS item_count,
          ARRAY(SELECT key FROM jsonb_each(n.payload)
                WHERE key IN ('models','default','items','scope','rules','keywords','scopes')
                AND value IS DISTINCT FROM (p.payload->key) ORDER BY key) AS fields
        FROM recent n LEFT JOIN "AskPepio_GatewayRevision" p
        ON p.org_id=$1 AND p.resource=n.resource AND p.version=n.version-1
        ORDER BY n.created_at DESC,n.version DESC""",
        org,
    )
    failures: Final = await db.query_raw(
        """SELECT request_id,created_at,status,
          CASE WHEN audit->>'reason' IN (SELECT jsonb_array_elements_text($2::jsonb))
               THEN audit->>'reason' ELSE status END AS reason
        FROM "AskPepio_GatewayCall" WHERE org_id=$1 AND status IN ('blocked','denied','failed','unpriced')
        ORDER BY created_at DESC LIMIT 100""",
        org,
        json.dumps(_FAILURES),
    )
    return {"changes": changes, "failures": failures}

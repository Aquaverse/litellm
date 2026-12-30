"""Organization-scoped revisions, admissions and spend reconciliation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from itertools import chain
from typing import Final, Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import Field

from litellm.llms.openai.chat_attempts import ChatAttempt

from .gateway_policy import Budget, Budgets, Catalog, Contract, Identifier, Privacy, Rate, Revision
from .store import GatewayDB


class Settings(Contract):
    version: int = 0
    payload: Mapping[str, object] = Field(default_factory=dict)


class Identity(Contract):
    member_id: str
    instance_id: str


class Context(Identity):
    agent_id: Identifier
    request_id: Identifier
    run_id: Identifier | None = None
    messages_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    attachments: tuple[int, ...] = Field(default=(), max_length=128)

    def preference_key(self) -> str:
        return (
            "agent/"
            + hashlib.sha256(json.dumps((self.member_id, self.instance_id, self.agent_id)).encode()).hexdigest()
        )


class Snapshot(Contract):
    rate: Rate | None
    usd_cny_rate: Decimal | None = None
    model_name: str
    catalog_version: int
    provider_id: str | None = None
    provider_name: str | None = None
    provider_version: int | None = None
    approval_version: str | None = None
    upstream_code: str | None = None
    correction_version: int = 0
    manual_amount: bool = False


class Usage(Contract):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    attempts: int
    billable_tokens: int
    billable_input: int
    billable_output: int
    provider: str | None
    actual_model: str
    duration_ms: int | None


class Entry(Contract):
    call_id: str
    org_id: str
    member_id: str
    instance_id: str
    agent_id: str | None
    run_id: str | None
    request_id: str
    model: str
    created_at: datetime
    status: Literal["pending", "settled", "unpriced", "blocked", "denied", "failed"]
    reserved: int
    amount: int | None
    snapshot: Snapshot
    audit: Mapping[str, object]
    usage: Usage | None


class Balance(Budget):
    spent: int
    reserved: int
    available: int
    alert: bool


async def revision(db: GatewayDB, org: str, key: str) -> Settings:
    rows: Final = await db.query_raw(
        """SELECT version,payload FROM "AskPepio_GatewayRevision"
        WHERE org_id=$1 AND resource=$2 ORDER BY version DESC LIMIT 1""",
        org,
        key,
    )
    return Settings.model_validate(rows[0]) if rows else Settings()


async def publish(db: GatewayDB, org: str, key: str, actor: str, op: Revision, body: Contract) -> Settings:
    payload: Final = body.model_dump(mode="json")
    result: Final = Settings(version=op.expected_version + 1, payload=payload)
    prior: Final = await db.query_raw(
        """SELECT resource,actor,version,payload FROM "AskPepio_GatewayRevision"
        WHERE org_id=$1 AND operation_id=$2""",
        org,
        op.operation_id,
    )
    if prior:
        if prior[0] != {"resource": key, "actor": actor, **result.model_dump()}:
            raise HTTPException(409, "operation_conflict")
        return result
    existing: Final = await revision(db, org, key)
    if existing.version != op.expected_version:
        raise HTTPException(409, "revision_conflict")
    member_field: Final = (
        "member_providers" if isinstance(body, Catalog) else "members" if isinstance(body, Privacy) else None
    )
    if member_field and member_field not in body.model_fields_set and existing.payload.get(member_field):
        raise HTTPException(409, "missing_member_settings")
    if isinstance(body, Privacy) and "identifiers" not in body.model_fields_set and existing.payload.get("identifiers"):
        raise HTTPException(409, "missing_identifier_settings")
    members: Final[frozenset[str | None]] = (
        frozenset(chain(body.member_providers, chain.from_iterable(model.members or () for model in body.models)))
        if isinstance(body, Catalog)
        else frozenset(body.members)
        if isinstance(body, Privacy)
        else frozenset(b.target for b in body.rules if b.scope == "member")
        if isinstance(body, Budgets)
        else frozenset()
    )
    if members:
        valid: Final = await db.query_raw(
            """SELECT user_id FROM "LiteLLM_OrganizationMembership"
            WHERE organization_id=$1 AND user_id IN (SELECT jsonb_array_elements_text($2::jsonb))""",
            org,
            json.dumps(tuple(members)),
        )
        if len(valid) != len(members):
            raise HTTPException(422, "invalid_member")
    if isinstance(body, Catalog):
        previous: Final = Catalog.model_validate(existing.payload).models if existing.version else ()
        bindings: Final = {m.model: (m.provider_id, m.code) for m in previous}
        if any(bindings.get(m.model, (None, None)) != (m.provider_id, m.code) for m in body.models):
            raise HTTPException(409, "immutable_provider_binding")
    if isinstance(body, Budgets):
        current: Final = await revision(db, org, "models")
        names: Final[frozenset[str]] = (
            frozenset(m.model for m in Catalog.model_validate(current.payload).models)
            if current.version
            else frozenset()
        )
        if any(r.scope == "model" and r.target not in names for r in body.rules):
            raise HTTPException(422, "invalid_model")
    await db.query_raw(
        """INSERT INTO "AskPepio_GatewayRevision" (org_id,resource,actor,version,operation_id,payload)
        VALUES ($1,$2,$3,$4,$5,$6::jsonb) RETURNING version""",
        org,
        key,
        actor,
        result.version,
        op.operation_id,
        body.model_dump_json(),
    )
    return result


class Manifest(Identity):
    agent_id: Identifier
    request_ids: tuple[Identifier, ...] = Field(max_length=5000)


async def manifests(db: GatewayDB, org: str, ids: tuple[str, ...]) -> Mapping[str, Manifest]:
    rows: Final = await db.query_raw(
        """SELECT resource,payload FROM "AskPepio_GatewayRevision"
        WHERE org_id=$1 AND resource IN (SELECT 'run/' || jsonb_array_elements_text($2::jsonb))""",
        org,
        json.dumps(ids),
    )
    return {str(r["resource"])[4:]: Manifest.model_validate(r["payload"]) for r in rows}


async def close_run(db: GatewayDB, org: str, run_id: str, manifest: Manifest, op: Revision) -> Settings:
    if op.expected_version or len(manifest.request_ids) != len(set(manifest.request_ids)):
        raise HTTPException(409, "invalid_manifest")
    conflicts: Final = await db.query_raw(
        """SELECT 1 FROM "AskPepio_GatewayContext" WHERE org_id=$1 AND
       ((run_id=$2 AND (member_id!=$3 OR instance_id!=$4 OR agent_id!=$5 OR
        request_id NOT IN (SELECT jsonb_array_elements_text($6::jsonb)))) OR
       (run_id IS DISTINCT FROM $2 AND request_id IN (SELECT jsonb_array_elements_text($6::jsonb)))) LIMIT 1""",
        org,
        run_id,
        manifest.member_id,
        manifest.instance_id,
        manifest.agent_id,
        json.dumps(manifest.request_ids),
    )
    if conflicts:
        raise HTTPException(409, "run_owner_conflict")
    return await publish(db, org, "run/" + run_id, manifest.member_id, op, manifest)


async def model_counts(db: GatewayDB, org: str) -> Mapping[str, object]:
    await reconcile(db, org)
    rows: Final = await db.query_raw(
        """SELECT model,count(*) FILTER(WHERE status!='pending') AS used,
        count(*) FILTER(WHERE status='pending') AS reserved FROM "AskPepio_GatewayCall"
        WHERE org_id=$1 AND status IN ('pending','settled','unpriced')
        AND created_at>=date_trunc('day',now() AT TIME ZONE 'Asia/Shanghai') - interval '8 hours' GROUP BY model""",
        org,
    )
    return {str(r["model"]): {"used": r["used"], "reserved": r["reserved"]} for r in rows}


async def register(db: GatewayDB, org: str, context: Context) -> str:
    valid: Final = await db.query_raw(
        """SELECT 1 FROM "AskPepio_InstanceKeyBinding"
        WHERE org_id=$1 AND member_id=$2 AND instance_id=$3 AND status='active' AND is_current LIMIT 1""",
        org,
        context.member_id,
        context.instance_id,
    )
    if not valid:
        raise HTTPException(403, "inactive_instance")
    if context.run_id:
        closed: Final = (await manifests(db, org, (context.run_id,))).get(context.run_id)
        if closed and (
            (context.member_id, context.instance_id, context.agent_id)
            != (closed.member_id, closed.instance_id, closed.agent_id)
            or context.request_id not in closed.request_ids
        ):
            raise HTTPException(409, "run_closed")
        existing: Final = await db.query_raw(
            """SELECT member_id,instance_id,agent_id FROM "AskPepio_GatewayContext"
            WHERE org_id=$1 AND run_id=$2 LIMIT 1""",
            org,
            context.run_id,
        )
        if existing and any(
            existing[0][k] != v
            for k, v in (
                ("member_id", context.member_id),
                ("instance_id", context.instance_id),
                ("agent_id", context.agent_id),
            )
        ):
            raise HTTPException(409, "run_owner_conflict")
    result: Final = await db.query_raw(
        """INSERT INTO "AskPepio_GatewayContext"
        (context_id,org_id,member_id,instance_id,agent_id,request_id,run_id,expires_at,source)
        VALUES ($1,$2,$3,$4,$5,$6,$7,(now() AT TIME ZONE 'UTC') + interval '5 minutes',$8::jsonb)
        ON CONFLICT (org_id,request_id) DO NOTHING RETURNING context_id""",
        uuid4().hex,
        org,
        context.member_id,
        context.instance_id,
        context.agent_id,
        context.request_id,
        context.run_id,
        context.model_dump_json(),
    )
    if result:
        return str(result[0]["context_id"])
    original: Final = await db.query_raw(
        """SELECT context_id FROM "AskPepio_GatewayContext"
        WHERE org_id=$1 AND request_id=$2 AND source=$3::jsonb AND expires_at>now() AT TIME ZONE 'UTC' """,
        org,
        context.request_id,
        context.model_dump_json(),
    )
    if not original:
        raise HTTPException(409, "context_conflict")
    return str(original[0]["context_id"])


async def resolve(db: GatewayDB, org: str, key: str, context_id: str | None) -> tuple[Identity, Context | None]:
    result: Final = await db.query_raw(
        """SELECT b.member_id,b.instance_id,c.source
        FROM "AskPepio_InstanceKeyBinding" b
        JOIN "LiteLLM_VerificationToken" k ON k.token=b.key_id AND k.organization_id=b.org_id AND k.user_id=b.member_id
        JOIN "LiteLLM_OrganizationTable" o ON o.organization_id=b.org_id
        LEFT JOIN "AskPepio_GatewayContext" c ON c.org_id=b.org_id AND c.member_id=b.member_id
            AND c.instance_id=b.instance_id AND c.context_id=$3 AND c.expires_at>now() AT TIME ZONE 'UTC'
        WHERE b.org_id=$1 AND b.key_id=$2 AND b.is_current AND b.status='active' AND k.blocked IS NOT TRUE
            AND (k.expires IS NULL OR k.expires>now() AT TIME ZONE 'UTC')
            AND (o.metadata->>'askpepio_status') IS DISTINCT FROM 'disabled' """,
        org,
        key,
        context_id,
    )
    if not result or (context_id is not None and not result[0]["source"]):
        raise HTTPException(403, "invalid_instance_or_context")
    row: Final = result[0]
    return Identity(member_id=str(row["member_id"]), instance_id=str(row["instance_id"])), Context.model_validate(
        row["source"]
    ) if row["source"] else None


_CURRENT_BINDING: Final = """SELECT 1 FROM "AskPepio_GatewayCall" c
        JOIN "AskPepio_InstanceKeyBinding" b ON b.org_id=c.org_id AND b.member_id=c.member_id
            AND b.instance_id=c.instance_id AND b.is_current AND b.status='active'
        JOIN "LiteLLM_VerificationToken" k ON k.token=b.key_id AND k.organization_id=c.org_id
            AND k.user_id=c.member_id AND k.blocked IS NOT TRUE AND (k.expires IS NULL OR k.expires>now() AT TIME ZONE 'UTC')
        JOIN "LiteLLM_OrganizationTable" o ON o.organization_id=c.org_id
        WHERE c.call_id=$1 AND b.key_id=$2 AND (o.metadata->>'askpepio_status') IS DISTINCT FROM 'disabled'
            AND (SELECT max(version) FROM "AskPepio_GatewayRevision" WHERE org_id=c.org_id AND resource='privacy')
                =(c.audit->>'version')::int
            AND (SELECT max(version) FROM "AskPepio_GatewayRevision" WHERE org_id=c.org_id AND resource='models')
                =(c.snapshot->>'catalog_version')::int
            AND (c.snapshot->>'provider_version' IS NULL OR (SELECT max(version) FROM "AskPepio_GatewayRevision"
                WHERE org_id=c.org_id AND resource='providers')=(c.snapshot->>'provider_version')::int)
            AND coalesce((SELECT max(version) FROM "AskPepio_GatewayRevision" WHERE org_id=c.org_id AND resource=$3),0)
                =(c.audit->>'preference_version')::int LIMIT 1"""


async def can_restore(db: GatewayDB, call_id: str, key: str, preference_key: str | None) -> bool:
    """Only restore to a still-active binding under the same rules used at admission."""
    rows: Final = await db.query_raw(_CURRENT_BINDING, call_id, key, preference_key)
    return bool(rows)


async def reconcile(db: GatewayDB, org: str, *, request_id: str | None = None) -> int:
    updated: Final = await db.query_raw(
        """WITH attempts AS (
        SELECT c.call_id,s.request_id,s.prompt_tokens,s.completion_tokens,s.total_tokens,
            s.custom_llm_provider,s.model,s.request_duration_ms,s.status,s.spend,lower(s.cache_hit)='true' AS cache_hit,
            row_number() OVER (PARTITION BY c.call_id ORDER BY (s.status='success') DESC NULLS LAST,
              s."endTime" DESC,s.request_id) AS n
        FROM "AskPepio_GatewayCall" c JOIN "LiteLLM_SpendLogs" s ON
            s.organization_id=c.org_id AND s.litellm_call_id=c.call_id
        JOIN "AskPepio_InstanceKeyBinding" b ON b.org_id=c.org_id AND b.key_id=s.api_key
            AND b.instance_id=c.instance_id AND b.member_id=c.member_id
        WHERE c.org_id=$1 AND (($2::text IS NOT NULL AND c.request_id=$2
          AND c.status IN ('pending','failed','settled','unpriced')) OR ($2::text IS NULL AND (c.status='pending' OR
           (c.status IN ('failed','settled','unpriced') AND c.created_at >= (now() AT TIME ZONE 'UTC') - interval '24 hours'))))
    ), totals AS (
        SELECT call_id, SUM(prompt_tokens) AS input_tokens,SUM(completion_tokens) AS output_tokens,
        SUM(total_tokens) AS total_tokens,count(*) AS attempts FROM attempts GROUP BY call_id
    ), calc AS (
        SELECT t.call_id, jsonb_build_object('input_tokens',t.input_tokens,'output_tokens',t.output_tokens,
            'total_tokens',t.total_tokens,'attempts',t.attempts,'actual_model',a.model,
            'provider',a.custom_llm_provider,'duration_ms',a.request_duration_ms,
            'billable_tokens',CASE WHEN a.status='success' THEN a.total_tokens ELSE 0 END,
            'billable_input',CASE WHEN a.status='success' THEN a.prompt_tokens ELSE 0 END,
            'billable_output',CASE WHEN a.status='success' THEN a.completion_tokens ELSE 0 END) AS usage,
            a.status='success' AS success, a.prompt_tokens,a.completion_tokens,a.total_tokens,a.spend,a.cache_hit
        FROM totals t JOIN attempts a ON a.call_id=t.call_id AND a.n=1
    )
    UPDATE "AskPepio_GatewayCall" c SET usage=x.usage,
        status=CASE WHEN c.snapshot->>'manual_amount'='true' THEN 'settled' WHEN NOT x.success THEN 'failed'
            WHEN c.snapshot->>'usd_cny_rate' IS NOT NULL AND x.spend > 0 THEN 'settled'
            WHEN (c.snapshot->'rate'->>'version') IS NULL OR
            (x.total_tokens>0 AND x.prompt_tokens+x.completion_tokens=0) THEN 'unpriced' ELSE 'settled' END,
        amount=CASE WHEN c.snapshot->>'manual_amount'='true' THEN c.amount
            WHEN x.success AND c.snapshot->>'usd_cny_rate' IS NOT NULL
                AND (x.spend>0 OR (c.snapshot->'rate'->>'version' IS NOT NULL
                    AND (c.snapshot->'rate'->>'source' IS DISTINCT FROM 'openai_api' OR x.cache_hit)
                    AND (x.total_tokens=0 OR x.prompt_tokens+x.completion_tokens>0)))
            THEN round(x.spend::numeric*(c.snapshot->>'usd_cny_rate')::numeric*1000000)::bigint
            WHEN x.success AND (x.total_tokens=0 OR x.prompt_tokens+x.completion_tokens>0)
            THEN round(x.prompt_tokens*(c.snapshot->'rate'->>'input_price')::numeric+
                       x.completion_tokens*(c.snapshot->'rate'->>'output_price')::numeric)::bigint END,
        reserved=CASE WHEN x.success AND c.snapshot->>'usd_cny_rate' IS NOT NULL AND x.spend>0 THEN 0
            WHEN x.success AND x.total_tokens>0 AND x.prompt_tokens+x.completion_tokens=0 THEN c.reserved ELSE 0 END
    FROM calc x WHERE c.call_id=x.call_id AND x.success IS NOT NULL AND c.usage IS DISTINCT FROM x.usage
      AND (coalesce((c.usage->>'attempts')::bigint,0)<(x.usage->>'attempts')::bigint
           OR ($2::text IS NOT NULL AND (c.usage->>'attempts')::bigint=(x.usage->>'attempts')::bigint
              AND (c.status='failed' OR c.status='unpriced') AND x.success))
    RETURNING c.call_id""",
        org,
        request_id,
    )
    return len(updated)


async def balances(db: GatewayDB, org: str, *, transferring_call: str | None = None) -> tuple[Balance, ...]:
    rules: Final = await revision(db, org, "budgets")
    if not rules.version:
        return ()
    rows: Final = await db.query_raw(
        """SELECT r.value AS rule, coalesce(sum(c.amount),0)::bigint AS spent,
        coalesce(sum(c.reserved) FILTER (WHERE c.call_id IS DISTINCT FROM $3::text),0)::bigint AS reserved
        FROM jsonb_array_elements($2::jsonb) r LEFT JOIN "AskPepio_GatewayCall" c ON c.org_id=$1
        AND c.created_at >= date_trunc(CASE r.value->>'period' WHEN 'daily' THEN 'day' ELSE 'month' END,
            now() AT TIME ZONE 'Asia/Shanghai') - interval '8 hours'
        AND (r.value->>'scope'='organization' OR (r.value->>'scope'='member' AND c.member_id=r.value->>'target')
             OR (r.value->>'scope'='model' AND c.model=r.value->>'target'))
        GROUP BY r.value""",
        org,
        json.dumps(rules.payload["rules"]),
        transferring_call,
    )
    return tuple(_balance(r) for r in rows)


def _balance(row: Mapping[str, object]) -> Balance:
    rule: Final = Budget.model_validate(row["rule"])
    spent: Final = int(str(row["spent"]))
    reserved: Final = int(str(row["reserved"]))
    return Balance(
        scope=rule.scope,
        period=rule.period,
        target=rule.target,
        amount_micros=rule.amount_micros,
        threshold=rule.threshold,
        mode=rule.mode,
        spent=spent,
        reserved=reserved,
        available=max(0, rule.amount_micros - spent - reserved),
        alert=spent * 100 >= rule.amount_micros * rule.threshold,
    )


async def denial(
    db: GatewayDB,
    org: str,
    member: str,
    model: str,
    daily_limit: int,
    estimate: int | None,
    *,
    missing_limit: bool = False,
    transferring_call: str | None = None,
) -> str | None:
    await reconcile(db, org)
    if daily_limit:
        count: Final = await db.query_raw(
            """SELECT count(*) AS n FROM "AskPepio_GatewayCall"
            WHERE org_id=$1 AND model=$2 AND status IN ('pending','settled','unpriced')
            AND created_at>=date_trunc('day',now() AT TIME ZONE 'Asia/Shanghai') - interval '8 hours' """,
            org,
            model,
        )
        if int(str(count[0]["n"])) >= daily_limit:
            return "daily_limit"
    for budget in await balances(db, org, transferring_call=transferring_call):
        if budget.mode == "block" and budget.applies(member, model):
            if estimate is None:
                return "missing_output_limit" if missing_limit else "missing_price"
            if estimate + budget.spent + budget.reserved > budget.amount_micros:
                return "budget_exceeded"
    return None


def _utc_parameter(value: datetime, *, precision: Literal["milliseconds", "microseconds"] = "microseconds") -> str:
    utc: Final = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return utc.replace(tzinfo=None).isoformat(timespec=precision)


async def record(db: GatewayDB, entry: Entry) -> None:
    created: Final = await db.query_raw(
        """INSERT INTO "AskPepio_GatewayCall"
        (call_id,org_id,member_id,instance_id,agent_id,run_id,request_id,model,status,reserved,snapshot,audit,created_at)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb,$12::jsonb,$13::text::timestamp)
        ON CONFLICT (org_id,request_id) DO NOTHING RETURNING call_id""",
        entry.call_id,
        entry.org_id,
        entry.member_id,
        entry.instance_id,
        entry.agent_id,
        entry.run_id,
        entry.request_id,
        entry.model,
        entry.status,
        entry.reserved,
        entry.snapshot.model_dump_json(),
        json.dumps({**entry.audit, "outbound_attempts": []} if entry.status in ("blocked", "denied") else entry.audit),
        _utc_parameter(entry.created_at, precision="milliseconds"),
    )
    if not created:
        raise HTTPException(409, "request_already_admitted")


def _dispatch_record(values: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in values.items() if value is not None or key == "http_status"}


_RESERVE_DISPATCH: Final = (
    "WITH allowed AS ("
    + _CURRENT_BINDING
    + """), written AS (
        UPDATE "AskPepio_GatewayCall" SET audit=jsonb_set(audit,'{outbound_attempts}',$5::jsonb)
        WHERE org_id=$4 AND call_id=$1 AND status NOT IN ('blocked','denied')
          AND EXISTS (SELECT 1 FROM allowed) RETURNING call_id
    )
    SELECT EXISTS (SELECT 1 FROM allowed) AS authorized, EXISTS (SELECT 1 FROM written) AS saved
    FROM "AskPepio_GatewayCall" WHERE org_id=$4 AND call_id=$1 AND status NOT IN ('blocked','denied')"""
)


async def record_dispatches(
    db: GatewayDB,
    org: str,
    call_id: str,
    attempts: tuple[ChatAttempt, ...],
    *,
    reservation_key: str | None = None,
    preference_key: str | None = None,
) -> bool:
    # SpendLogs aggregate logical calls. Keep HTTP dispatches independent of usage and reconciliation.
    payload: Final = json.dumps(tuple(_dispatch_record(asdict(attempt)) for attempt in attempts))
    if reservation_key is not None:
        rows: Final = await db.query_raw(_RESERVE_DISPATCH, call_id, reservation_key, preference_key, org, payload)
        if rows and rows[0].get("authorized") is False:
            return False
        if not rows or rows[0].get("saved") is not True:
            raise RuntimeError("managed_dispatch_audit_missing")
        return True
    updated: Final = await db.query_raw(
        """UPDATE "AskPepio_GatewayCall" SET audit=jsonb_set(audit,'{outbound_attempts}',$3::jsonb)
        WHERE org_id=$1 AND call_id=$2 AND status NOT IN ('blocked','denied') RETURNING call_id""",
        org,
        call_id,
        payload,
    )
    if not updated:
        raise RuntimeError("managed_dispatch_audit_missing")
    return True


async def entries(
    db: GatewayDB,
    org: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    runs: Sequence[str] = (),
    request_id: str | None = None,
) -> tuple[Entry, ...]:
    await reconcile(db, org)
    # Bind optional bounds as text even when Prisma first prepares the statement with NULLs.
    rows: Final = await db.query_raw(
        """SELECT * FROM "AskPepio_GatewayCall" WHERE org_id=$1
        AND ($2::text IS NULL OR created_at>=$2::text::timestamp)
        AND ($3::text IS NULL OR created_at<$3::text::timestamp)
        AND ($4::jsonb IS NULL OR run_id IN (SELECT jsonb_array_elements_text($4::jsonb)))
        AND ($5::text IS NULL OR request_id=$5)
        ORDER BY created_at DESC,call_id DESC LIMIT 50001""",
        org,
        _utc_parameter(start) if start is not None else None,
        _utc_parameter(end) if end is not None else None,
        json.dumps(tuple(runs)) if runs else None,
        request_id,
    )
    if len(rows) > 50000:
        raise HTTPException(413, "narrow_report_range")
    return tuple(Entry.model_validate(row) for row in rows)

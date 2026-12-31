from datetime import date
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict
from typing_extensions import LiteralString

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

router: Final = APIRouter()


class QwenUsageRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: str
    channel: Literal["llm", "vision"]
    calls: int
    failures: int
    cache_hits: int
    coalesced: int
    latency_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class QwenUsageReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    rows: tuple[QwenUsageRow, ...]


def _counter(name: LiteralString) -> str:
    value: Final = f"(usage->(channel || '_{name}'))::text"
    return f"CASE WHEN {value} ~ '^[0-9]{{1,16}}$' THEN {value}::bigint END AS {name}"


# SpendLogs stores naive UTC timestamps. Keep the indexed time column bare in the range predicate.
_QWEN_USAGE: Final = f"""
WITH evaluations AS (
    SELECT (s."startTime" + interval '8 hours')::date AS day, channel, item->'guardrail_usage' AS usage
    FROM "LiteLLM_SpendLogs" s
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE jsonb_typeof(s.metadata->'guardrail_information')
            WHEN 'array' THEN s.metadata->'guardrail_information'
            WHEN 'object' THEN jsonb_build_array(s.metadata->'guardrail_information')
            ELSE '[]'::jsonb END
    ) item
    CROSS JOIN (VALUES ('llm'), ('vision')) AS sources(channel)
    WHERE s."startTime" >= $1::text::date - interval '8 hours'
      AND s."startTime" < $2::text::date + interval '16 hours'
      AND item->>'guardrail_provider' = 'local_presidio'
      AND item->>'detection_method' ~* ('(^|[+])' || channel || ':([^+]*/)?qwen([0-9._:+-]|$)')
), metrics AS (
    SELECT day, channel, {_counter("calls")}, {_counter("failures")}, {_counter("cache_hits")},
           {_counter("coalesced")}, {_counter("latency_ms")}, {_counter("prompt_tokens")},
           {_counter("completion_tokens")}, {_counter("total_tokens")}
    FROM evaluations
    OFFSET 0  -- Project the counters before sorting so large JSON documents stay out of the sort.
), daily AS (
    SELECT to_char(day, 'YYYY-MM-DD') AS day, channel,
           coalesce(sum(calls)::bigint, 0) AS calls,
           coalesce(sum(failures)::bigint, 0) AS failures,
           coalesce(sum(cache_hits)::bigint, 0) AS cache_hits,
           coalesce(sum(coalesced)::bigint, 0) AS coalesced,
           CASE WHEN NOT bool_or(calls > 0 AND latency_ms IS NULL) THEN sum(latency_ms)::bigint END AS latency_ms,
           sum(prompt_tokens)::bigint AS prompt_tokens,
           sum(completion_tokens)::bigint AS completion_tokens,
           sum(total_tokens)::bigint AS total_tokens
    FROM metrics
    GROUP BY day, channel
)
SELECT * FROM daily WHERE calls > 0 OR cache_hits > 0 OR coalesced > 0 ORDER BY day, channel
"""


@router.get("/guardrails/usage/qwen", tags=["Guardrails"])
async def qwen_usage(
    start_date: date, end_date: date, user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> QwenUsageReport:
    """Aggregate Qwen PII detector counters by channel and Beijing calendar day, inclusive, up to 31 days."""
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Proxy administrator access required")
    if not 0 <= (end_date - start_date).days < 31:
        raise HTTPException(status_code=400, detail="Select between 1 and 31 consecutive days")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Spend logs database unavailable")
    rows: Final = await prisma_client.db.query_raw(_QWEN_USAGE, start_date.isoformat(), end_date.isoformat())
    return QwenUsageReport(rows=tuple(QwenUsageRow.model_validate(row) for row in rows))

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from typing import Final

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.finalization import FinalizedCost, PreparedCost, finalize_cost
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.hooks.search_free_tier import SharedCounter, allocate_search_free_tier
from litellm.proxy.spend_tracking.cost_attribution import record_finalized_response_attribution
from litellm.proxy.spend_tracking.customer_cost_margin import (
    apply_customer_cost_margin,
    request_customer_attribution,
    request_customer_cost_margin,
)
from litellm.types.utils import CostBreakdown, StandardLoggingPayload

_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _request_fields(value: object) -> Mapping[str, object]:
    try:
        return _REQUEST_FIELDS.validate_python(value)
    except ValidationError:
        return {}


def _customer_attribution(logging_obj: Logging, payload: StandardLoggingPayload) -> Mapping[str, object]:
    return request_customer_attribution(
        logging_obj.model_call_details.get("litellm_params"), _request_fields(payload["metadata"])
    )


def prepare_response_cost(logging_obj: Logging, response: object, now: datetime) -> PreparedCost | None:
    try:
        return logging_obj.prepare_response_cost(response, now)
    except Exception:  # noqa: BLE001  # preparation must not prevent serving an already completed response
        verbose_proxy_logger.exception("Unable to prepare completed response cost for %s", logging_obj.litellm_call_id)
        return None


async def finalize_response_cost(
    logging_obj: Logging,
    response: object,
    counter: SharedCounter | None,
    now: datetime,
    guardrail_cost: float | None = None,
) -> FinalizedCost | None:
    """The finalized cost, or ``None`` when it cannot be known yet: the request is still served and the legacy
    callback path bills it, so a finalization failure never costs the client a response or the proxy a spend row."""
    try:
        return await _finalize_response_cost(logging_obj, response, counter, now, guardrail_cost)
    except Exception:  # noqa: BLE001  # the response was already paid for; billing falls back to the callback path
        verbose_proxy_logger.exception(
            "Cost finalization failed for %s, billing through the callback path", logging_obj.litellm_call_id
        )
        return None


def _bridge_cost_attribution(
    *,
    logging_obj: Logging,
    response: object,
    payload: StandardLoggingPayload,
    price_known: bool,
    finalized: FinalizedCost,
) -> None:
    try:
        raw_meta: Final[Mapping[str, object]] = _request_fields(payload["metadata"])
        req_meta: Final[Mapping[str, object]] = _request_fields(raw_meta.get("requester_metadata"))
        merged_meta: Final[Mapping[str, object]] = {**raw_meta, **req_meta}
        actual_model: Final[str] = str(payload["model"] or "unknown")
        actual_provider: Final[str] = str(payload["custom_llm_provider"] or "unknown")
        requested_model: Final[str] = str(payload["model_group"] or actual_model)
        call_id: Final[str | None] = logging_obj.litellm_call_id or payload["litellm_call_id"] or payload["id"]
        record_finalized_response_attribution(
            metadata=merged_meta,
            response=response,
            actual_model=actual_model,
            actual_provider=actual_provider,
            total_cost_usd=finalized.amount,
            cost_breakdown=finalized.breakdown,
            call_id=call_id,
            requested_model=requested_model,
            cache_hit=bool(payload["cache_hit"]),
            price_known=price_known,
        )
    except Exception:  # noqa: BLE001  # cost attribution must not interrupt finalized response delivery
        verbose_proxy_logger.debug(
            "Cost attribution bridge skipped for %s",
            logging_obj.litellm_call_id,
            exc_info=True,
        )


async def _finalize_response_cost(
    logging_obj: Logging,
    response: object,
    counter: SharedCounter | None,
    now: datetime,
    guardrail_cost: float | None,
) -> FinalizedCost | None:
    async with logging_obj.cost_finalization_lock:
        if logging_obj.finalized_cost is not None:
            return logging_obj.finalized_cost
        prepared: Final = prepare_response_cost(logging_obj, response, now)
        if prepared is None:
            return None
        payload: Final = prepared.payload
        amount: Final = payload["response_cost"] if guardrail_cost is None else prepared.amount + guardrail_cost
        breakdown: Final[CostBreakdown | None] = (
            payload["cost_breakdown"]
            if guardrail_cost is None or guardrail_cost == 0
            else {
                **(payload["cost_breakdown"] or {}),
                "guardrail_cost": guardrail_cost,
                "total_cost": amount,
            }
        )
        task: Final = asyncio.create_task(
            _finish_finalization(logging_obj, {"usage": prepared.usage}, payload, amount, breakdown, counter, now)
        )
        try:
            finalized: Final = await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(task)
            task.result()
            raise
        else:
            _bridge_cost_attribution(
                logging_obj=logging_obj,
                response=response,
                payload=payload,
                price_known=prepared.price_known,
                finalized=finalized,
            )
            return finalized


async def _finish_finalization(
    logging_obj: Logging,
    response: object,
    payload: StandardLoggingPayload,
    amount: float,
    breakdown: CostBreakdown | None,
    counter: SharedCounter | None,
    now: datetime,
) -> FinalizedCost:
    if logging_obj.cost_allowance_discount is None:
        allocation: Final = (
            await allocate_search_free_tier(payload, amount, response, counter, now)
            if litellm.apply_search_free_tier
            else None
        )
        logging_obj.cost_allowance_allocation = allocation  # rebind-ok: retain the allocation for durable capture
        logging_obj.cost_allowance_discount = (  # rebind-ok: retain allocation across snapshot retries
            allocation.discount if allocation is not None else 0.0
        )
    finalized: Final = apply_customer_cost_margin(
        finalize_cost(amount, breakdown, logging_obj.cost_allowance_discount),
        request_customer_cost_margin(_customer_attribution(logging_obj, payload)),
    )
    logging_obj.record_finalized_cost(finalized)
    return finalized


async def finalize_proxy_response_cost(
    logging_obj: Logging, response: object, guardrail_cost: float | None = None
) -> FinalizedCost | None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    return await finalize_response_cost(
        logging_obj,
        response,
        proxy_logging_obj.internal_usage_cache.dual_cache.redis_cache,
        datetime.now(timezone.utc),
        guardrail_cost,
    )

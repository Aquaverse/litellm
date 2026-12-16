"""Request admission, max_cost validation, and streaming disconnect hooks."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.proxy.spend_tracking.budget_quarantine.fixed_point import (
    usd_to_nanos_ceil,
    usd_to_nanos_exact,
)
from litellm.proxy.spend_tracking.budget_quarantine.ledger import (
    BudgetQuarantineCoordinator,
    get_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.budget_quarantine.models import (
    AttemptExecutionRecord,
    AttemptLiabilityStatus,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_TERMINAL_LIABILITY_STATES: Final[frozenset[AttemptLiabilityStatus]] = frozenset(
    {
        AttemptLiabilityStatus.SETTLED,
        AttemptLiabilityStatus.PLATFORM_WRITTEN_OFF,
    }
)


def _read_mapping_entry(mapping: object, key: str) -> object:
    if isinstance(mapping, Mapping):
        return mapping.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # untyped JSON dict boundary
    return None


def _read_token_metadata_str(valid_token: UserAPIKeyAuth, key: str) -> str | None:
    raw: Final[object] = valid_token.metadata.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # UserAPIKeyAuth.metadata is an untyped legacy dict
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _extract_raw_max_cost(request_body: Mapping[str, object]) -> object:
    top_level: Final[object] = request_body.get("max_cost")
    if top_level is not None:
        return top_level
    return _read_mapping_entry(request_body.get("metadata"), "max_cost")


def extract_request_max_cost_nanos(request_body: Mapping[str, object]) -> int | None:
    """Extract caller-supplied fixed-point max_cost ceiling in nano-USD when present."""
    raw_value: Final[object] = _extract_raw_max_cost(request_body)
    if raw_value is None:
        return None
    if isinstance(raw_value, bool) or not isinstance(raw_value, (Decimal, int, float, str)):
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "invalid_max_cost",
                    "message": f"Invalid max_cost value: {raw_value!r}",
                }
            },
        )
    try:
        return usd_to_nanos_exact(raw_value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "invalid_max_cost",
                    "message": str(exc),
                }
            },
        ) from exc


def _resolve_scope_id_for_key(
    key: str,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
) -> str | None:
    body_val: Final[object] = request_body.get(key)
    if isinstance(body_val, str) and body_val.strip():
        return body_val.strip()
    meta_val: Final[object] = _read_mapping_entry(request_body.get("metadata"), key)
    if isinstance(meta_val, str) and meta_val.strip():
        return meta_val.strip()
    if valid_token is not None:
        return _read_token_metadata_str(valid_token, key)
    return None


def _resolve_scope_id(
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
) -> str | None:
    for key in ("billing_scope_id", "governance_workspace_id", "workspace_id"):
        resolved = _resolve_scope_id_for_key(key, request_body, valid_token)
        if resolved is not None:
            return resolved
    return None


def should_preserve_reservation_on_cancel(
    budget_reservation: Mapping[str, object] | None,
    coordinator: BudgetQuarantineCoordinator | None = None,
) -> bool:
    """Transition unconfirmed attempts into quarantine on disconnect instead of freeing slots or funds."""
    if not budget_reservation:
        return False
    attempt_id_raw: Final[object] = budget_reservation.get("quarantine_attempt_id")
    if not isinstance(attempt_id_raw, str) or not attempt_id_raw.strip():
        return False

    coord: Final[BudgetQuarantineCoordinator] = coordinator or get_budget_quarantine_coordinator()
    attempt_id: Final[str] = attempt_id_raw.strip()
    if not coord.has_attempt(attempt_id):
        return False
    existing: Final[AttemptExecutionRecord] = coord.get_attempt(attempt_id)
    if existing.liability_status in _TERMINAL_LIABILITY_STATES:
        return False
    _ = coord.transition_on_disconnect_or_unknown(
        attempt_id=attempt_id,
        client_disconnected=True,
        upstream_confirmed_ended=False,
    )
    return True


def acquire_scoped_attempt_for_request(
    *,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
    estimated_cost_usd: Decimal | float | str,
    request_id: str,
    attempt_id: str,
    attempt_index: int = 1,
    estimated_tokens: int = 0,
    coordinator: BudgetQuarantineCoordinator | None = None,
) -> AttemptExecutionRecord | None:
    """Admit a request into scope budget/slot/quarantine tracking when its scope is configured."""
    coord: Final[BudgetQuarantineCoordinator] = coordinator or get_budget_quarantine_coordinator()
    scope_id: Final[str | None] = _resolve_scope_id(request_body, valid_token)
    if scope_id is None or not coord.has_scope(scope_id):
        return None
    request_max_cost_nanos: Final[int | None] = extract_request_max_cost_nanos(request_body)
    upper_bound_nanos: Final[int] = usd_to_nanos_ceil(estimated_cost_usd)
    return coord.acquire_attempt(
        scope_id=scope_id,
        request_id=request_id,
        attempt_id=attempt_id,
        attempt_index=attempt_index,
        estimated_upper_bound_nanos=upper_bound_nanos,
        estimated_tokens=estimated_tokens,
        request_max_cost_nanos=request_max_cost_nanos,
    )

"""Router pre-call deployment hook, batch admission helpers, and error unwrapping for BYOK."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from decimal import Decimal
from typing import Final, Never

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import CallTypes

from .models import (
    ByokAttemptResolution,
    ByokCredentialUnavailableError,
    ByokUnavailableReason,
    ByokWorkSubmission,
    CredentialSourceKind,
    raise_byok_http_error,
)
from .state_machine import ByokStateManager, get_byok_state_manager

_HOOK_LOCK: Final = threading.Lock()


class _WorkAttemptTracker:
    """Thread-safe tracker of per-work attempt count and last used credential version."""

    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._state: Final[dict[str, tuple[int, CredentialSourceKind, int | None]]] = {}  # mutable-ok: attempt tracker

    def next_attempt_info(
        self,
        work_id: str,
    ) -> tuple[int, CredentialSourceKind | None, int | None]:
        """Return (next_attempt_index, prior_source, prior_credential_version)."""
        with self._lock:
            prev: Final = self._state.get(work_id)
            if prev is None:
                return 1, None, None
            count, src, ver = prev
            return count + 1, src, ver

    def record_attempt(
        self,
        work_id: str,
        *,
        attempt_index: int,
        source: CredentialSourceKind,
        credential_version: int | None,
    ) -> None:
        with self._lock:
            self._state[work_id] = (attempt_index, source, credential_version)

    def clear(self) -> None:
        with self._lock:
            self._state.clear()


_ATTEMPT_TRACKER: Final = _WorkAttemptTracker()


def reset_byok_attempt_tracker() -> None:
    """Clear tracked per-work Router attempt counters between test cases."""
    _ATTEMPT_TRACKER.clear()


def _coerce_cost_decimal(raw: object) -> Decimal | float | str:
    if isinstance(raw, (Decimal, int, float)) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "0"


def _apply_resolution_to_kwargs(
    kwargs: dict[str, object],  # mutable-ok: Router pre-call deployment hook mutates outbound kwargs
    meta: dict[str, object],  # mutable-ok: stores original platform api_key and latest resolution receipt
    resolution: ByokAttemptResolution,
) -> None:
    if "_byok_platform_api_key" not in meta:
        meta["_byok_platform_api_key"] = kwargs.get("api_key")  # rebind-ok: preserve platform key for fallback
    if resolution.source == CredentialSourceKind.CUSTOMER_BYOK:
        kwargs["api_key"] = resolution.resolved_api_key  # rebind-ok: inject customer BYOK secret for this attempt
        if resolution.resolved_api_base:
            kwargs["api_base"] = resolution.resolved_api_base  # rebind-ok: apply credential api_base override
        if resolution.resolved_organization:
            kwargs["organization"] = resolution.resolved_organization  # rebind-ok: apply credential organization
        if resolution.resolved_extra_headers:
            existing_hdrs: Final = as_str_mapping(kwargs.get("extra_headers")) or {}
            kwargs["extra_headers"] = {**existing_hdrs, **resolution.resolved_extra_headers}  # rebind-ok: merge headers
    else:
        saved_platform_key: Final = meta.get("_byok_platform_api_key")
        if saved_platform_key is not None:
            kwargs["api_key"] = saved_platform_key  # rebind-ok: restore platform deployment credential for fallback
    meta["_byok_last_resolution"] = resolution  # rebind-ok: expose attempt resolution on request metadata


def _detect_prior_byok_failure(
    *,
    manager: ByokStateManager,
    submission: ByokWorkSubmission,
    meta_obj: Mapping[str, object],
    attempt_idx: int,
    prior_source: CredentialSourceKind | None,
    prior_ver: int | None,
) -> ByokUnavailableReason | None:
    if attempt_idx <= 1 or prior_source != CredentialSourceKind.CUSTOMER_BYOK:
        return None
    pinned_name: Final = str(meta_obj.get("_byok_credential_name") or "").strip()
    if pinned_name:
        try:
            cred_view: Final = manager.get_credential_view(
                workspace_id=submission.workspace_id,
                credential_name=pinned_name,
            )
        except Exception:  # noqa: BLE001  # falls back to provider scan if pinned credential lookup fails
            return ByokUnavailableReason.PROVIDER_UNAVAILABLE
        else:
            return ByokUnavailableReason.PROVIDER_UNAVAILABLE if cred_view.version == prior_ver else None
    views: Final = tuple(
        v
        for v in manager.list_credential_views(workspace_id=submission.workspace_id)
        if v.provider == submission.provider
    )
    latest_ver: Final = max(views, key=lambda v: v.updated_at_epoch).version if views else None
    if latest_ver is None or latest_ver == prior_ver:
        return ByokUnavailableReason.PROVIDER_UNAVAILABLE
    return None


def _parse_submission_from_meta(meta_obj: Mapping[str, object]) -> ByokWorkSubmission | None:
    sub_obj: Final[object] = meta_obj.get("_byok_work_submission")
    if isinstance(sub_obj, ByokWorkSubmission):
        return sub_obj
    if is_str_keyed_dict(sub_obj):
        return ByokWorkSubmission.model_validate(sub_obj)
    return None


def _ensure_metadata_dict(
    data: dict[str, object],  # mutable-ok: initializes metadata dict when absent or non-mapping
) -> dict[str, object]:  # mutable-ok: returns mutable metadata handle for caller stamping
    meta_raw: Final[object] = data.get("metadata")
    if is_str_keyed_dict(meta_raw):
        return meta_raw
    created: Final[dict[str, object]] = {}  # mutable-ok: new metadata dict attached to request
    data["metadata"] = created  # rebind-ok: initializes metadata dict on caller request body
    return created


class ByokRouterDeploymentHook(CustomLogger):
    """CustomLogger hook resolving workspace BYOK or authorized platform credentials per Router attempt."""

    def __init__(self, manager: ByokStateManager | None = None) -> None:
        super().__init__()
        self._explicit_manager: Final[ByokStateManager | None] = manager

    def _manager(self) -> ByokStateManager:
        return self._explicit_manager or get_byok_state_manager()

    async def async_pre_call_deployment_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger pre-deployment hook contract
        call_type: CallTypes | None,
    ) -> dict[str, object] | None:  # mutable-ok: CustomLogger pre-deployment hook return contract
        _ = call_type
        meta_obj: Final[object] = kwargs.get("metadata")
        if not is_str_keyed_dict(meta_obj):
            return kwargs
        submission: Final = _parse_submission_from_meta(meta_obj)
        if submission is None:
            return kwargs

        manager: Final = self._manager()
        attempt_idx, prior_source, prior_ver = _ATTEMPT_TRACKER.next_attempt_info(submission.work_id)
        prior_failure: Final = _detect_prior_byok_failure(
            manager=manager,
            submission=submission,
            meta_obj=meta_obj,
            attempt_idx=attempt_idx,
            prior_source=prior_source,
            prior_ver=prior_ver,
        )

        caller_ws_raw: Final = meta_obj.get("_byok_caller_workspace_id")
        caller_ws: Final = str(caller_ws_raw) if isinstance(caller_ws_raw, str) else None
        caller_is_admin: Final = meta_obj.get("_byok_caller_is_admin") is True
        est_cost: Final = _coerce_cost_decimal(meta_obj.get("_byok_estimated_platform_cost_usd"))
        req_id: Final = str(kwargs.get("litellm_call_id") or submission.work_id)

        resolution: Final = manager.resolve_attempt_credential(
            submission=submission,
            attempt_index=attempt_idx,
            request_id=req_id,
            prior_byok_failure=prior_failure,
            estimated_platform_cost_usd=est_cost,
            caller_workspace_id=caller_ws,
            caller_is_admin=caller_is_admin,
        )
        _ATTEMPT_TRACKER.record_attempt(
            submission.work_id,
            attempt_index=attempt_idx,
            source=resolution.source,
            credential_version=resolution.credential_version,
        )
        _apply_resolution_to_kwargs(kwargs, meta_obj, resolution)
        return kwargs


_BYOK_HOOK_HOLDER: Final[list[ByokRouterDeploymentHook | None]] = [None]  # mutable-ok: hook singleton


def ensure_byok_router_hook_registered(manager: ByokStateManager | None = None) -> ByokRouterDeploymentHook:
    """Register ByokRouterDeploymentHook once in litellm.callbacks and return it."""
    import litellm

    with _HOOK_LOCK:
        if manager is not None:
            litellm.callbacks = [cb for cb in litellm.callbacks if not isinstance(cb, ByokRouterDeploymentHook)]
            hook: Final = ByokRouterDeploymentHook(manager=manager)
            litellm.callbacks = [*litellm.callbacks, hook]
            _BYOK_HOOK_HOLDER[0] = hook
            return hook
        existing: Final = _BYOK_HOOK_HOLDER[0]
        if existing is None or not any(isinstance(cb, ByokRouterDeploymentHook) for cb in litellm.callbacks):
            hook_default: Final = ByokRouterDeploymentHook()
            litellm.callbacks = [*litellm.callbacks, hook_default]
            _BYOK_HOOK_HOLDER[0] = hook_default
            return hook_default
        return existing


def prepare_byok_request_context(
    *,
    data: dict[str, object],  # mutable-ok: stamps BYOK submission context into request metadata
    workspace_id: str,
    provider: str,
    scope_key: str = "default",
    caller_workspace_id: str | None = None,
    caller_is_admin: bool = False,
    estimated_platform_cost_usd: Decimal | float | str = "0",
    work_id: str | None = None,
    manager: ByokStateManager | None = None,
) -> ByokWorkSubmission:
    """Authorize caller scope, mint ByokWorkSubmission, attach metadata, and arm Router BYOK hook."""
    mgr: Final = manager or get_byok_state_manager()
    mgr.assert_workspace_access(
        target_workspace_id=workspace_id,
        caller_workspace_id=caller_workspace_id,
        caller_is_admin=caller_is_admin,
    )
    submission: Final = mgr.create_work_submission(
        workspace_id=workspace_id,
        provider=provider,
        scope_key=scope_key,
        is_queued_batch_item=False,
        work_id=work_id,
    )
    meta: Final = _ensure_metadata_dict(data)

    meta["_byok_work_submission"] = submission
    meta["_byok_caller_workspace_id"] = caller_workspace_id or workspace_id
    meta["_byok_caller_is_admin"] = caller_is_admin
    meta["_byok_estimated_platform_cost_usd"] = str(estimated_platform_cost_usd)
    _ = ensure_byok_router_hook_registered(manager=manager)
    return submission


def submit_byok_queued_batch_item(
    *,
    workspace_id: str,
    provider: str,
    scope_key: str = "default",
    work_id: str | None = None,
    caller_workspace_id: str | None = None,
    caller_is_admin: bool = False,
    manager: ByokStateManager | None = None,
) -> ByokWorkSubmission:
    """Create a queued Batch item admission token locked to the submission binding epoch."""
    mgr: Final = manager or get_byok_state_manager()
    mgr.assert_workspace_access(
        target_workspace_id=workspace_id,
        caller_workspace_id=caller_workspace_id,
        caller_is_admin=caller_is_admin,
    )
    return mgr.create_work_submission(
        workspace_id=workspace_id,
        provider=provider,
        scope_key=scope_key,
        is_queued_batch_item=True,
        work_id=work_id,
    )


def admit_byok_queued_batch_item(
    submission: ByokWorkSubmission,
    *,
    attempt_index: int = 1,
    request_id: str | None = None,
    prior_byok_failure: ByokUnavailableReason | None = None,
    estimated_platform_cost_usd: Decimal | float | str = "0",
    caller_workspace_id: str | None = None,
    caller_is_admin: bool = False,
    manager: ByokStateManager | None = None,
) -> ByokAttemptResolution:
    """Perform live credential and circuit admission immediately before dispatching a queued Batch item."""
    mgr: Final = manager or get_byok_state_manager()
    return mgr.resolve_attempt_credential(
        submission=submission,
        attempt_index=attempt_index,
        request_id=request_id,
        prior_byok_failure=prior_byok_failure,
        estimated_platform_cost_usd=estimated_platform_cost_usd,
        caller_workspace_id=caller_workspace_id,
        caller_is_admin=caller_is_admin,
    )


def mark_byok_stream_output_delivered(work_id: str, manager: ByokStateManager | None = None) -> None:
    """Record client output/tool delivery so a subsequent mid-stream fault cannot trigger platform fallback."""
    (manager or get_byok_state_manager()).mark_output_or_tool_delivered(work_id)


def unwrap_byok_credential_error(error: BaseException) -> ByokCredentialUnavailableError | None:
    """Walk exception cause/context chains to extract a ByokCredentialUnavailableError."""
    seen: Final[set[int]] = set()  # mutable-ok: prevents cycles when inspecting exception chain
    stack: Final[list[BaseException | None]] = [error]  # mutable-ok: bounded iterative chain traversal
    while stack and len(seen) < 8:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ByokCredentialUnavailableError):
            return current
        stack.append(getattr(current, "__cause__", None))
        stack.append(getattr(current, "__context__", None))
    return None


def raise_http_for_byok_error(err: ByokCredentialUnavailableError) -> Never:
    """Convert ByokCredentialUnavailableError into an OpenAI-style FastAPI HTTPException."""
    raise_byok_http_error(
        code=err.code,
        message=err.message,
        status_code=err.status_code,
        unavailable_reason=err.unavailable_reason.value if err.unavailable_reason else None,
        circuit_state=err.circuit_state.value,
    )

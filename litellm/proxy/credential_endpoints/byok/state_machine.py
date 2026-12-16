"""Workspace BYOK state machine, dual-edition credential boundaries, and revocation circuit breaker."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from decimal import Decimal
from typing import Final
from uuid import uuid4

from litellm.proxy.spend_tracking.budget_quarantine.fixed_point import usd_to_nanos_ceil
from litellm.proxy.spend_tracking.budget_quarantine.ledger import (
    BudgetQuarantineCoordinator,
    get_budget_quarantine_coordinator,
)
from litellm.proxy.spend_tracking.budget_quarantine.models import (
    BudgetQuarantineRefusalError,
    DeploymentBillingEdition,
)

from .models import (
    ByokAttemptResolution,
    ByokAuditEvent,
    ByokBindingCircuitState,
    ByokBindingRecord,
    ByokBindingUpsertRequest,
    ByokCredentialDeleteResponse,
    ByokCredentialMode,
    ByokCredentialPublicView,
    ByokCredentialRotateRequest,
    ByokCredentialStatus,
    ByokCredentialUnavailableError,
    ByokCredentialUpsertRequest,
    ByokSettlementRecord,
    ByokUnavailableReason,
    ByokWorkspaceLedgerSummary,
    ByokWorkSubmission,
    CredentialSourceKind,
    raise_byok_http_error,
)
from .storage import (
    WorkspaceByokSecretPayload,
    WorkspaceByokStoredEnvelope,
    compute_secret_fingerprint,
    decrypt_byok_secret,
    encrypt_byok_secret,
    resolve_byok_signing_key,
)

_GATEWAY_KEY_PREFIXES: Final[tuple[str, ...]] = ("litellm-vwk-", "sk-litellm-proxy-")


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _normalize_provider(provider: str) -> str:
    clean: Final = provider.strip().lower()
    if not clean:
        raise_byok_http_error(
            code="invalid_byok_provider", message="Provider identifier must not be empty.", status_code=400
        )
    return clean


def _normalize_scope(scope_key: str) -> str:
    clean: Final = scope_key.strip()
    if not clean:
        raise_byok_http_error(code="invalid_byok_scope", message="Scope key must not be empty.", status_code=400)
    return clean


def _validate_binding_mode_and_disclosure(req: ByokBindingUpsertRequest) -> None:
    if req.edition == DeploymentBillingEdition.ON_PREM_LICENSE and req.mode == ByokCredentialMode.BYOK_THEN_PLATFORM:
        raise_byok_http_error(
            code="on_prem_platform_fallback_prohibited",
            message="On-premises license deployments must only use approved customer BYOK credentials.",
            status_code=422,
        )
    if (
        req.edition == DeploymentBillingEdition.SAAS
        and req.mode == ByokCredentialMode.BYOK_THEN_PLATFORM
        and not req.platform_billing_disclosure_accepted
    ):
        raise_byok_http_error(
            code="platform_billing_disclosure_required",
            message="Enabling byok_then_platform requires explicit platform billing disclosure acceptance.",
            status_code=422,
        )


def _build_locked_binding(
    binding: ByokBindingRecord,
    *,
    reason: ByokUnavailableReason,
    now: float,
    actor_id: str,
) -> ByokBindingRecord:
    return binding.model_copy(
        update={
            "circuit_state": ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED,
            "unavailable_reason": reason,
            "binding_epoch": binding.binding_epoch + 1,
            "updated_at_epoch": now,
            "updated_by": actor_id,
        }
    )


def _binding_matches_credential(binding: ByokBindingRecord, *, provider: str, credential_name: str) -> bool:
    if binding.provider != provider:
        return False
    if binding.credential_name is None:
        return True
    return binding.credential_name == credential_name


class ByokStateManager:
    """Thread-safe coordinator managing encrypted workspace BYOK credentials, bindings, and dual ledgers."""

    def __init__(
        self,
        *,
        signing_key: str | None = None,
        budget_coordinator: BudgetQuarantineCoordinator | None = None,
    ) -> None:
        self._lock: Final = threading.Lock()
        self._explicit_signing_key: Final[str | None] = signing_key
        self._budget_coordinator: Final[BudgetQuarantineCoordinator | None] = budget_coordinator
        self._gateway_token_hashes: Final[set[str]] = set()  # mutable-ok: tracks known gateway virtual key hashes
        self._credentials: Final[dict[tuple[str, str], WorkspaceByokStoredEnvelope]] = {}  # mutable-ok: encrypted store
        self._bindings: Final[dict[tuple[str, str, str], ByokBindingRecord]] = {}  # mutable-ok: binding state map
        self._terminated_works: Final[set[str]] = set()  # mutable-ok: permanently blocked failed/locked work IDs
        self._delivered_output_works: Final[set[str]] = set()  # mutable-ok: tracks work IDs with streamed/tool output
        self._settlements: Final[list[ByokSettlementRecord]] = []  # mutable-ok: dual-ledger settlement log
        self._blocked_attempts_by_ws: Final[dict[str, int]] = {}  # mutable-ok: blocked counter per workspace
        self._audit_events: Final[deque[ByokAuditEvent]] = deque(maxlen=4096)  # mutable-ok: bounded audit log

    def _signing_key(self) -> str:
        return resolve_byok_signing_key(self._explicit_signing_key)

    def _coordinator(self) -> BudgetQuarantineCoordinator:
        return self._budget_coordinator or get_budget_quarantine_coordinator()

    def register_gateway_inference_token(self, token: str) -> None:
        """Register an inference or management Gateway key hash to reject BYOK key confusion."""
        clean: Final = token.strip()
        if not clean:
            return
        with self._lock:
            self._gateway_token_hashes.add(_token_digest(clean))

    def _reject_if_gateway_key(self, api_key: str, *, caller_gateway_token: str | None) -> None:
        clean: Final = api_key.strip()
        if not clean:
            raise_byok_http_error(
                code="invalid_byok_secret", message="Upstream API key cannot be empty.", status_code=400
            )
        digest: Final = _token_digest(clean)
        caller_matches: Final = bool(caller_gateway_token and clean == caller_gateway_token.strip())
        if clean.startswith(_GATEWAY_KEY_PREFIXES) or caller_matches or digest in self._gateway_token_hashes:
            raise_byok_http_error(
                code="byok_gateway_key_confusion_forbidden",
                message="Gateway inference credentials cannot be registered as upstream BYOK secrets.",
                status_code=400,
            )

    @staticmethod
    def assert_workspace_access(
        *,
        target_workspace_id: str,
        caller_workspace_id: str | None,
        caller_is_admin: bool,
    ) -> None:
        """Enforce strict workspace isolation for all non-global-admin callers."""
        if caller_is_admin:
            return
        if not caller_workspace_id or caller_workspace_id.strip() != target_workspace_id.strip():
            raise_byok_http_error(
                code="byok_cross_workspace_forbidden",
                message=f"Caller is not authorized to access BYOK resources for workspace '{target_workspace_id}'.",
                status_code=403,
            )

    def _emit_audit(
        self,
        *,
        event_type: str,
        workspace_id: str,
        scope_key: str,
        provider: str,
        credential_name: str | None,
        credential_version: int | None,
        edition: str,
        mode: str,
        circuit_state: str,
        reason: str | None,
        actor_id: str,
        work_id: str | None = None,
    ) -> None:
        self._audit_events.append(
            ByokAuditEvent(
                event_id=f"byok-evt-{uuid4().hex[:12]}",
                event_type=event_type,
                workspace_id=workspace_id,
                scope_key=scope_key,
                provider=provider,
                credential_name=credential_name,
                credential_version=credential_version,
                edition=edition,
                mode=mode,
                circuit_state=circuit_state,
                reason=reason,
                actor_id=actor_id,
                work_id=work_id,
                created_at_epoch=time.time(),
            )
        )

    def _lock_matching_bindings_unlocked(
        self,
        *,
        workspace_id: str,
        provider: str,
        credential_name: str,
        reason: ByokUnavailableReason,
        actor_id: str,
    ) -> int:
        now: Final = time.time()
        locked_count = 0  # rebind-ok: counts newly or actively locked bindings
        for bkey, binding in tuple(self._bindings.items()):
            if bkey[0] != workspace_id or not _binding_matches_credential(
                binding, provider=provider, credential_name=credential_name
            ):
                continue
            updated_binding = _build_locked_binding(binding, reason=reason, now=now, actor_id=actor_id)
            self._bindings[bkey] = updated_binding
            locked_count += 1
            self._emit_audit(
                event_type="binding_circuit_locked",
                workspace_id=workspace_id,
                scope_key=binding.scope_key,
                provider=binding.provider,
                credential_name=credential_name,
                credential_version=None,
                edition=binding.edition.value,
                mode=binding.mode.value,
                circuit_state=updated_binding.circuit_state.value,
                reason=reason.value,
                actor_id=actor_id,
            )
        return locked_count

    def _select_credential_unlocked(
        self,
        *,
        workspace_id: str,
        provider: str,
        credential_name: str | None,
    ) -> WorkspaceByokStoredEnvelope | None:
        if credential_name is not None:
            return self._credentials.get((workspace_id, credential_name))
        candidates: Final = tuple(
            env for (ws_id, _), env in self._credentials.items() if ws_id == workspace_id and env.provider == provider
        )
        if not candidates:
            return None
        active: Final = tuple(env for env in candidates if env.status == ByokCredentialStatus.ACTIVE)
        if active:
            return max(active, key=lambda env: env.updated_at_epoch)
        return max(candidates, key=lambda env: env.updated_at_epoch)

    def upsert_credential(
        self,
        request: ByokCredentialUpsertRequest,
        *,
        actor_id: str = "system",
        caller_gateway_token: str | None = None,
    ) -> WorkspaceByokStoredEnvelope:
        """Create or update an encrypted workspace provider BYOK credential without retaining plaintext."""
        ws_id: Final = request.workspace_id.strip()
        cred_name: Final = request.credential_name.strip()
        provider: Final = _normalize_provider(request.provider)
        signing_key: Final = self._signing_key()
        self._reject_if_gateway_key(request.api_key, caller_gateway_token=caller_gateway_token)

        ciphertext: Final = encrypt_byok_secret(
            WorkspaceByokSecretPayload(api_key=request.api_key, extra_headers=dict(request.extra_headers)),
            signing_key=signing_key,
        )
        fingerprint: Final = compute_secret_fingerprint(request.api_key)
        now: Final = time.time()

        with self._lock:
            existing: Final = self._credentials.get((ws_id, cred_name))
            next_version: Final = (existing.version + 1) if existing is not None else 1
            created_at: Final = existing.created_at_epoch if existing is not None else now
            cred_id: Final = existing.credential_id if existing is not None else f"byok-{uuid4().hex[:12]}"
            envelope: Final = WorkspaceByokStoredEnvelope(
                credential_id=cred_id,
                workspace_id=ws_id,
                credential_name=cred_name,
                provider=provider,
                version=next_version,
                secret_fingerprint=fingerprint,
                ciphertext=ciphertext,
                api_base=request.api_base.strip() if request.api_base else None,
                organization=request.organization.strip() if request.organization else None,
                status=ByokCredentialStatus.ACTIVE,
                unavailable_reason=None,
                created_at_epoch=created_at,
                updated_at_epoch=now,
                updated_by=actor_id,
            )
            self._credentials[(ws_id, cred_name)] = envelope
            self._emit_audit(
                event_type="credential_upserted",
                workspace_id=ws_id,
                scope_key="*",
                provider=provider,
                credential_name=cred_name,
                credential_version=next_version,
                edition="*",
                mode="*",
                circuit_state="active",
                reason=None,
                actor_id=actor_id,
            )
            return envelope

    def rotate_credential(
        self,
        *,
        workspace_id: str,
        credential_name: str,
        request: ByokCredentialRotateRequest,
        actor_id: str = "system",
        caller_gateway_token: str | None = None,
    ) -> WorkspaceByokStoredEnvelope:
        """Atomically rotate a BYOK secret to version+1, or lock all bindings on rotation failure."""
        ws_id: Final = workspace_id.strip()
        cred_name: Final = credential_name.strip()
        signing_key: Final = self._signing_key()
        self._reject_if_gateway_key(request.new_api_key, caller_gateway_token=caller_gateway_token)

        with self._lock:
            existing: Final = self._credentials.get((ws_id, cred_name))
            if existing is None:
                raise_byok_http_error(
                    code="byok_credential_not_found",
                    message=f"BYOK credential '{cred_name}' was not found in workspace '{ws_id}'.",
                    status_code=404,
                )
            now: Final = time.time()
            if request.simulate_rotation_failure:
                failed_env: Final = existing.model_copy(
                    update={
                        "ciphertext": "",
                        "status": ByokCredentialStatus.ROTATION_FAILED,
                        "unavailable_reason": ByokUnavailableReason.ROTATION_FAILED,
                        "updated_at_epoch": now,
                        "updated_by": actor_id,
                    }
                )
                self._credentials[(ws_id, cred_name)] = failed_env
                _ = self._lock_matching_bindings_unlocked(
                    workspace_id=ws_id,
                    provider=existing.provider,
                    credential_name=cred_name,
                    reason=ByokUnavailableReason.ROTATION_FAILED,
                    actor_id=actor_id,
                )
                self._emit_audit(
                    event_type="credential_rotation_failed",
                    workspace_id=ws_id,
                    scope_key="*",
                    provider=existing.provider,
                    credential_name=cred_name,
                    credential_version=existing.version,
                    edition="*",
                    mode="*",
                    circuit_state=ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED.value,
                    reason=request.failure_detail or ByokUnavailableReason.ROTATION_FAILED.value,
                    actor_id=actor_id,
                )
                raise_byok_http_error(
                    code="byok_rotation_failed",
                    message=request.failure_detail or f"Credential rotation failed for '{cred_name}'.",
                    status_code=422,
                    unavailable_reason=ByokUnavailableReason.ROTATION_FAILED.value,
                    circuit_state=ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED.value,
                )

            prev_payload: Final = (
                decrypt_byok_secret(existing.ciphertext, signing_key=signing_key) if existing.ciphertext else None
            )
            new_headers: Final = (
                dict(request.new_extra_headers)
                if request.new_extra_headers is not None
                else (dict(prev_payload.extra_headers) if prev_payload is not None else {})
            )
            new_ciphertext: Final = encrypt_byok_secret(
                WorkspaceByokSecretPayload(api_key=request.new_api_key, extra_headers=new_headers),
                signing_key=signing_key,
            )
            next_version: Final = existing.version + 1
            rotated: Final = existing.model_copy(
                update={
                    "version": next_version,
                    "secret_fingerprint": compute_secret_fingerprint(request.new_api_key),
                    "ciphertext": new_ciphertext,
                    "api_base": request.new_api_base if request.new_api_base is not None else existing.api_base,
                    "organization": (
                        request.new_organization if request.new_organization is not None else existing.organization
                    ),
                    "status": ByokCredentialStatus.ACTIVE,
                    "unavailable_reason": None,
                    "updated_at_epoch": now,
                    "updated_by": actor_id,
                }
            )
            self._credentials[(ws_id, cred_name)] = rotated
            self._emit_audit(
                event_type="credential_rotated",
                workspace_id=ws_id,
                scope_key="*",
                provider=existing.provider,
                credential_name=cred_name,
                credential_version=next_version,
                edition="*",
                mode="*",
                circuit_state="active",
                reason=None,
                actor_id=actor_id,
            )
            return rotated

    def revoke_credential(
        self,
        *,
        workspace_id: str,
        credential_name: str,
        reason: str = "admin_revoked",
        actor_id: str = "system",
    ) -> WorkspaceByokStoredEnvelope:
        """Actively revoke a workspace BYOK credential, wipe ciphertext, and lock bound traffic."""
        ws_id: Final = workspace_id.strip()
        cred_name: Final = credential_name.strip()
        with self._lock:
            existing: Final = self._credentials.get((ws_id, cred_name))
            if existing is None:
                raise_byok_http_error(
                    code="byok_credential_not_found",
                    message=f"BYOK credential '{cred_name}' was not found in workspace '{ws_id}'.",
                    status_code=404,
                )
            revoked: Final = existing.model_copy(
                update={
                    "ciphertext": "",
                    "status": ByokCredentialStatus.ADMIN_REVOKED,
                    "unavailable_reason": ByokUnavailableReason.ADMIN_REVOKED,
                    "updated_at_epoch": time.time(),
                    "updated_by": actor_id,
                }
            )
            self._credentials[(ws_id, cred_name)] = revoked
            _ = self._lock_matching_bindings_unlocked(
                workspace_id=ws_id,
                provider=existing.provider,
                credential_name=cred_name,
                reason=ByokUnavailableReason.ADMIN_REVOKED,
                actor_id=actor_id,
            )
            self._emit_audit(
                event_type="credential_revoked",
                workspace_id=ws_id,
                scope_key="*",
                provider=existing.provider,
                credential_name=cred_name,
                credential_version=existing.version,
                edition="*",
                mode="*",
                circuit_state=ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED.value,
                reason=reason or ByokUnavailableReason.ADMIN_REVOKED.value,
                actor_id=actor_id,
            )
            return revoked

    def delete_credential(
        self,
        *,
        workspace_id: str,
        credential_name: str,
        actor_id: str = "system",
    ) -> ByokCredentialDeleteResponse:
        """Delete an encrypted workspace BYOK credential and lock any referencing bindings."""
        ws_id: Final = workspace_id.strip()
        cred_name: Final = credential_name.strip()
        with self._lock:
            existing: Final = self._credentials.pop((ws_id, cred_name), None)
            if existing is None:
                raise_byok_http_error(
                    code="byok_credential_not_found",
                    message=f"BYOK credential '{cred_name}' was not found in workspace '{ws_id}'.",
                    status_code=404,
                )
            locked: Final = self._lock_matching_bindings_unlocked(
                workspace_id=ws_id,
                provider=existing.provider,
                credential_name=cred_name,
                reason=ByokUnavailableReason.ADMIN_REVOKED,
                actor_id=actor_id,
            )
            self._emit_audit(
                event_type="credential_deleted",
                workspace_id=ws_id,
                scope_key="*",
                provider=existing.provider,
                credential_name=cred_name,
                credential_version=existing.version,
                edition="*",
                mode="*",
                circuit_state=ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED.value if locked else "active",
                reason=ByokUnavailableReason.ADMIN_REVOKED.value,
                actor_id=actor_id,
            )
            return ByokCredentialDeleteResponse(
                workspace_id=ws_id,
                credential_name=cred_name,
                deleted=True,
                circuit_locked_bindings=locked,
            )

    def get_credential_view(self, *, workspace_id: str, credential_name: str) -> ByokCredentialPublicView:
        """Return the sanitized non-secret public view for a workspace credential."""
        ws_id: Final = workspace_id.strip()
        cred_name: Final = credential_name.strip()
        with self._lock:
            existing: Final = self._credentials.get((ws_id, cred_name))
            if existing is None:
                raise_byok_http_error(
                    code="byok_credential_not_found",
                    message=f"BYOK credential '{cred_name}' was not found in workspace '{ws_id}'.",
                    status_code=404,
                )
            return existing.to_public_view()

    def list_credential_views(self, *, workspace_id: str) -> tuple[ByokCredentialPublicView, ...]:
        """List sanitized non-secret BYOK credentials belonging strictly to workspace_id."""
        ws_id: Final = workspace_id.strip()
        with self._lock:
            return tuple(
                env.to_public_view() for (row_ws, _), env in sorted(self._credentials.items()) if row_ws == ws_id
            )

    def upsert_binding(
        self,
        request: ByokBindingUpsertRequest,
        *,
        actor_id: str = "system",
    ) -> ByokBindingRecord:
        """Configure or recover a workspace scope provider BYOK binding."""
        ws_id: Final = request.workspace_id.strip()
        scope_key: Final = _normalize_scope(request.scope_key)
        provider: Final = _normalize_provider(request.provider)
        _validate_binding_mode_and_disclosure(request)

        now: Final = time.time()
        with self._lock:
            key: Final = (ws_id, scope_key, provider)
            existing: Final = self._bindings.get(key)
            recovering_locked: Final = (
                existing is not None and existing.circuit_state == ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED
            )
            if (
                existing is not None
                and existing.circuit_state == ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED
                and not request.acknowledge_action_required_recovery
            ):
                raise_byok_http_error(
                    code="credential_action_required_ack_needed",
                    message="Binding is locked pending explicit admin rebind recovery acknowledgement.",
                    status_code=409,
                    unavailable_reason=existing.unavailable_reason.value if existing.unavailable_reason else None,
                    circuit_state=existing.circuit_state.value,
                )

            cred_name: Final = request.credential_name.strip() if request.credential_name else None
            if recovering_locked and request.mode == ByokCredentialMode.BYOK_ONLY:
                target_env: Final = self._select_credential_unlocked(
                    workspace_id=ws_id,
                    provider=provider,
                    credential_name=cred_name,
                )
                if target_env is None or target_env.status != ByokCredentialStatus.ACTIVE:
                    raise_byok_http_error(
                        code="byok_recovery_target_invalid",
                        message="Recovering a locked BYOK binding requires an active BYOK credential or platform mode.",
                        status_code=422,
                    )

            prev_epoch: Final = existing.binding_epoch if existing is not None else 0
            new_epoch: Final = prev_epoch + 1
            prev_min_epoch: Final = existing.recovered_min_epoch if existing is not None else 1
            new_min_epoch: Final = new_epoch if recovering_locked else prev_min_epoch
            billing_scope: Final = (request.billing_scope_id or ws_id).strip()
            disclosure_actor: Final = actor_id if request.platform_billing_disclosure_accepted else None
            disclosure_ts: Final = now if request.platform_billing_disclosure_accepted else None

            record: Final = ByokBindingRecord(
                workspace_id=ws_id,
                scope_key=scope_key,
                provider=provider,
                credential_name=cred_name,
                edition=request.edition,
                mode=request.mode,
                platform_billing_disclosure_accepted=request.platform_billing_disclosure_accepted,
                disclosure_accepted_by=disclosure_actor,
                disclosure_accepted_at_epoch=disclosure_ts,
                circuit_state=ByokBindingCircuitState.ACTIVE,
                unavailable_reason=None,
                binding_epoch=new_epoch,
                recovered_min_epoch=new_min_epoch,
                billing_scope_id=billing_scope,
                updated_at_epoch=now,
                updated_by=actor_id,
            )
            self._bindings[key] = record
            self._emit_audit(
                event_type="binding_recovered" if recovering_locked else "binding_configured",
                workspace_id=ws_id,
                scope_key=scope_key,
                provider=provider,
                credential_name=cred_name,
                credential_version=None,
                edition=record.edition.value,
                mode=record.mode.value,
                circuit_state=record.circuit_state.value,
                reason=None,
                actor_id=actor_id,
            )
            return record

    def list_bindings(self, *, workspace_id: str) -> tuple[ByokBindingRecord, ...]:
        """List all BYOK bindings scoped to workspace_id."""
        ws_id: Final = workspace_id.strip()
        with self._lock:
            return tuple(rec for (row_ws, _, _), rec in sorted(self._bindings.items()) if row_ws == ws_id)

    def create_work_submission(
        self,
        *,
        workspace_id: str,
        provider: str,
        scope_key: str = "default",
        is_queued_batch_item: bool = False,
        work_id: str | None = None,
    ) -> ByokWorkSubmission:
        """Mint a submission token stamped with the binding epoch at submission time."""
        ws_id: Final = workspace_id.strip()
        clean_scope: Final = _normalize_scope(scope_key)
        clean_provider: Final = _normalize_provider(provider)
        with self._lock:
            binding: Final = self._bindings.get((ws_id, clean_scope, clean_provider))
            epoch: Final = binding.binding_epoch if binding is not None else 1
            return ByokWorkSubmission(
                work_id=work_id or f"byok-work-{uuid4().hex[:12]}",
                workspace_id=ws_id,
                scope_key=clean_scope,
                provider=clean_provider,
                submitted_binding_epoch=epoch,
                is_queued_batch_item=is_queued_batch_item,
            )

    def mark_output_or_tool_delivered(self, work_id: str) -> None:
        """Record that output or tool calls reached the client, disabling mid-request platform fallback."""
        with self._lock:
            self._delivered_output_works.add(work_id)

    def is_output_or_tool_delivered(self, work_id: str) -> bool:
        """Return whether output or tool calls were already delivered for work_id."""
        with self._lock:
            return work_id in self._delivered_output_works

    def _fail_blocked_attempt_unlocked(
        self,
        *,
        submission: ByokWorkSubmission,
        binding: ByokBindingRecord,
        cred_name: str | None,
        cred_version: int | None,
        reason: ByokUnavailableReason,
        circuit_state: ByokBindingCircuitState,
        message: str,
    ) -> None:
        self._terminated_works.add(submission.work_id)
        self._blocked_attempts_by_ws[submission.workspace_id] = (
            self._blocked_attempts_by_ws.get(submission.workspace_id, 0) + 1
        )
        self._emit_audit(
            event_type="credential_blocked",
            workspace_id=submission.workspace_id,
            scope_key=submission.scope_key,
            provider=submission.provider,
            credential_name=cred_name,
            credential_version=cred_version,
            edition=binding.edition.value,
            mode=binding.mode.value,
            circuit_state=circuit_state.value,
            reason=reason.value,
            actor_id="runtime",
            work_id=submission.work_id,
        )
        raise ByokCredentialUnavailableError(
            message=message,
            code="credential_unavailable",
            status_code=422,
            unavailable_reason=reason,
            circuit_state=circuit_state,
            workspace_id=submission.workspace_id,
            provider=submission.provider,
        )

    def _resolve_platform_fallback_unlocked(
        self,
        *,
        submission: ByokWorkSubmission,
        binding: ByokBindingRecord,
        env: WorkspaceByokStoredEnvelope | None,
        attempt_id: str,
        attempt_index: int,
        prior_byok_failure: ByokUnavailableReason | None,
    ) -> tuple[ByokAttemptResolution, str]:
        ws_id: Final = submission.workspace_id.strip()
        env_name: Final = env.credential_name if env is not None else binding.credential_name
        env_ver: Final = env.version if env is not None else None
        unavail_reason: Final = prior_byok_failure or (
            ByokUnavailableReason.NOT_CONFIGURED if env is None else ByokUnavailableReason.PROVIDER_UNAVAILABLE
        )
        if binding.edition == DeploymentBillingEdition.ON_PREM_LICENSE:
            self._fail_blocked_attempt_unlocked(
                submission=submission,
                binding=binding,
                cred_name=env_name,
                cred_version=env_ver,
                reason=unavail_reason,
                circuit_state=binding.circuit_state,
                message="On-premises license deployments forbid platform credential fallback.",
            )
        if binding.mode != ByokCredentialMode.BYOK_THEN_PLATFORM or not binding.platform_billing_disclosure_accepted:
            self._fail_blocked_attempt_unlocked(
                submission=submission,
                binding=binding,
                cred_name=env_name,
                cred_version=env_ver,
                reason=unavail_reason,
                circuit_state=binding.circuit_state,
                message=f"Customer BYOK unavailable ({unavail_reason.value}) and binding mode is {binding.mode.value}.",
            )
        if submission.work_id in self._delivered_output_works:
            self._fail_blocked_attempt_unlocked(
                submission=submission,
                binding=binding,
                cred_name=env_name,
                cred_version=env_ver,
                reason=unavail_reason,
                circuit_state=binding.circuit_state,
                message="Platform credential fallback is prohibited after output or tool delivery began.",
            )
        resolution: Final = ByokAttemptResolution(
            work_id=submission.work_id,
            attempt_id=attempt_id,
            attempt_index=attempt_index,
            workspace_id=ws_id,
            scope_key=submission.scope_key,
            provider=submission.provider,
            edition=binding.edition,
            source=CredentialSourceKind.PLATFORM,
            credential_name=env_name,
            credential_version=env_ver,
            source_switched=True,
            switch_reason=unavail_reason,
            platform_reservation_attempt_id=attempt_id,
        )
        return resolution, binding.billing_scope_id

    def resolve_attempt_credential(
        self,
        *,
        submission: ByokWorkSubmission,
        attempt_index: int = 1,
        request_id: str | None = None,
        prior_byok_failure: ByokUnavailableReason | None = None,
        estimated_platform_cost_usd: Decimal | float | str = "0",
        caller_workspace_id: str | None = None,
        caller_is_admin: bool = False,
        explicit_caller_scope_checked: bool = False,
    ) -> ByokAttemptResolution:
        """Resolve the exact credential to use before an upstream attempt, queue dispatch, or retry."""
        if not explicit_caller_scope_checked:
            self.assert_workspace_access(
                target_workspace_id=submission.workspace_id,
                caller_workspace_id=caller_workspace_id,
                caller_is_admin=caller_is_admin,
            )

        signing_key: Final = self._signing_key()
        ws_id: Final = submission.workspace_id.strip()
        scope_key: Final = _normalize_scope(submission.scope_key)
        provider: Final = _normalize_provider(submission.provider)
        eff_req_id: Final = request_id or submission.work_id
        attempt_id: Final = f"{eff_req_id}:att:{attempt_index}:{uuid4().hex[:8]}"

        reservation_needed: Final[list[tuple[str, int]]] = []  # mutable-ok: passes reserve params outside lock

        with self._lock:
            binding: Final = self._bindings.get((ws_id, scope_key, provider)) or ByokBindingRecord(
                workspace_id=ws_id,
                scope_key=scope_key,
                provider=provider,
                credential_name=None,
                edition=DeploymentBillingEdition.SAAS,
                mode=ByokCredentialMode.BYOK_ONLY,
                platform_billing_disclosure_accepted=False,
                disclosure_accepted_by=None,
                disclosure_accepted_at_epoch=None,
                circuit_state=ByokBindingCircuitState.ACTIVE,
                unavailable_reason=None,
                binding_epoch=1,
                recovered_min_epoch=1,
                billing_scope_id=ws_id,
                updated_at_epoch=time.time(),
                updated_by="system",
            )
            env: Final = self._select_credential_unlocked(
                workspace_id=ws_id,
                provider=provider,
                credential_name=binding.credential_name,
            )
            env_name: Final = env.credential_name if env is not None else binding.credential_name
            env_ver: Final = env.version if env is not None else None

            if (
                submission.work_id in self._terminated_works
                or submission.submitted_binding_epoch < binding.recovered_min_epoch
            ):
                stale_reason: Final = binding.unavailable_reason or ByokUnavailableReason.ADMIN_REVOKED
                self._fail_blocked_attempt_unlocked(
                    submission=submission,
                    binding=binding,
                    cred_name=env_name,
                    cred_version=env_ver,
                    reason=stale_reason,
                    circuit_state=binding.circuit_state,
                    message="Previously failed or pre-recovery work cannot be re-dispatched after circuit lock.",
                )

            if binding.circuit_state == ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED or (
                env is not None
                and env.status in {ByokCredentialStatus.ADMIN_REVOKED, ByokCredentialStatus.ROTATION_FAILED}
            ):
                lock_reason: Final = (
                    (env.unavailable_reason if env is not None else None)
                    or binding.unavailable_reason
                    or ByokUnavailableReason.ADMIN_REVOKED
                )
                self._fail_blocked_attempt_unlocked(
                    submission=submission,
                    binding=binding,
                    cred_name=env_name,
                    cred_version=env_ver,
                    reason=lock_reason,
                    circuit_state=ByokBindingCircuitState.CREDENTIAL_ACTION_REQUIRED,
                    message=f"Credential circuit locked ({lock_reason.value}); admin rebind required before new calls.",
                )

            decrypted: Final = (
                decrypt_byok_secret(env.ciphertext, signing_key=signing_key)
                if env is not None and env.status == ByokCredentialStatus.ACTIVE and env.ciphertext
                else None
            )

            if prior_byok_failure is None and env is not None and decrypted is not None:
                return ByokAttemptResolution(
                    work_id=submission.work_id,
                    attempt_id=attempt_id,
                    attempt_index=attempt_index,
                    workspace_id=ws_id,
                    scope_key=scope_key,
                    provider=provider,
                    edition=binding.edition,
                    source=CredentialSourceKind.CUSTOMER_BYOK,
                    credential_name=env.credential_name,
                    credential_version=env.version,
                    resolved_api_key=decrypted.api_key,
                    resolved_api_base=env.api_base,
                    resolved_organization=env.organization,
                    resolved_extra_headers=decrypted.extra_headers,
                )

            resolution_candidate, bill_scope = self._resolve_platform_fallback_unlocked(
                submission=submission,
                binding=binding,
                env=env,
                attempt_id=attempt_id,
                attempt_index=attempt_index,
                prior_byok_failure=prior_byok_failure,
            )
            reservation_needed.append((bill_scope, usd_to_nanos_ceil(estimated_platform_cost_usd)))

        if reservation_needed:
            scope_id, est_nanos = reservation_needed[0]
            coord: Final = self._coordinator()
            if coord.has_scope(scope_id):
                try:
                    _ = coord.acquire_attempt(
                        scope_id=scope_id,
                        request_id=eff_req_id,
                        attempt_id=attempt_id,
                        attempt_index=attempt_index,
                        estimated_upper_bound_nanos=est_nanos,
                    )
                except BudgetQuarantineRefusalError:
                    with self._lock:
                        self._terminated_works.add(submission.work_id)
                        self._blocked_attempts_by_ws[ws_id] = self._blocked_attempts_by_ws.get(ws_id, 0) + 1
                    raise

            with self._lock:
                self._emit_audit(
                    event_type="credential_source_switch",
                    workspace_id=ws_id,
                    scope_key=scope_key,
                    provider=provider,
                    credential_name=resolution_candidate.credential_name,
                    credential_version=resolution_candidate.credential_version,
                    edition=resolution_candidate.edition.value,
                    mode=ByokCredentialMode.BYOK_THEN_PLATFORM.value,
                    circuit_state=ByokBindingCircuitState.ACTIVE.value,
                    reason=(
                        resolution_candidate.switch_reason.value
                        if resolution_candidate.switch_reason
                        else ByokUnavailableReason.PROVIDER_UNAVAILABLE.value
                    ),
                    actor_id="runtime",
                    work_id=submission.work_id,
                )

        return resolution_candidate

    def settle_attempt_cost(
        self,
        *,
        resolution: ByokAttemptResolution,
        request_id: str,
        actual_cost_usd: Decimal | float | str,
        billing_scope_id: str | None = None,
    ) -> ByokSettlementRecord:
        """Record separated receivables (platform) vs direct vendor estimates (customer BYOK / on-prem)."""
        actual_nanos: Final = usd_to_nanos_ceil(actual_cost_usd)
        is_platform_billable: Final = (
            resolution.edition == DeploymentBillingEdition.SAAS and resolution.source == CredentialSourceKind.PLATFORM
        )
        platform_nanos: Final = actual_nanos if is_platform_billable else 0
        vendor_direct_nanos: Final = 0 if is_platform_billable else actual_nanos

        if is_platform_billable and resolution.platform_reservation_attempt_id:
            coord: Final = self._coordinator()
            eff_scope: Final = billing_scope_id or resolution.workspace_id
            if coord.has_scope(eff_scope) and coord.has_attempt(resolution.platform_reservation_attempt_id):
                _ = coord.reconcile_attempt_settlement(
                    f"reconcile-{resolution.platform_reservation_attempt_id}",
                    attempt_id=resolution.platform_reservation_attempt_id,
                    actual_cost_nanos=actual_nanos,
                    upstream_confirmed_ended=True,
                )

        settlement: Final = ByokSettlementRecord(
            settlement_id=f"byok-stl-{uuid4().hex[:12]}",
            request_id=request_id,
            work_id=resolution.work_id,
            attempt_id=resolution.attempt_id,
            workspace_id=resolution.workspace_id,
            provider=resolution.provider,
            edition=resolution.edition,
            credential_source=resolution.source,
            credential_version=resolution.credential_version,
            platform_receivable_nanos=platform_nanos,
            external_vendor_direct_estimate_nanos=vendor_direct_nanos,
            credential_source_switch=resolution.source_switched,
            switch_reason=resolution.switch_reason.value if resolution.switch_reason else None,
            settled_at_epoch=time.time(),
        )
        with self._lock:
            self._settlements.append(settlement)
        return settlement

    def get_workspace_ledger_summary(self, *, workspace_id: str) -> ByokWorkspaceLedgerSummary:
        """Return aggregated dual-ledger totals for workspace_id separating platform vs vendor direct."""
        ws_id: Final = workspace_id.strip()
        with self._lock:
            ws_settlements: Final = tuple(s for s in self._settlements if s.workspace_id == ws_id)
            ws_bindings: Final = tuple(rec for (b_ws, _, _), rec in self._bindings.items() if b_ws == ws_id)
            edition: Final = (
                ws_settlements[-1].edition if ws_settlements else (ws_bindings[0].edition if ws_bindings else None)
            )
            return ByokWorkspaceLedgerSummary(
                workspace_id=ws_id,
                edition=edition,
                total_platform_receivable_nanos=sum(s.platform_receivable_nanos for s in ws_settlements),
                total_external_vendor_direct_estimate_nanos=sum(
                    s.external_vendor_direct_estimate_nanos for s in ws_settlements
                ),
                byok_attempt_count=sum(
                    1 for s in ws_settlements if s.credential_source == CredentialSourceKind.CUSTOMER_BYOK
                ),
                platform_fallback_attempt_count=sum(
                    1 for s in ws_settlements if s.credential_source == CredentialSourceKind.PLATFORM
                ),
                blocked_attempt_count=self._blocked_attempts_by_ws.get(ws_id, 0),
                settlements=ws_settlements,
            )

    def list_audit_events(self, *, workspace_id: str | None = None) -> tuple[ByokAuditEvent, ...]:
        """Return secret-free BYOK audit events, optionally filtered to one workspace."""
        with self._lock:
            if workspace_id is None:
                return tuple(self._audit_events)
            ws_id: Final = workspace_id.strip()
            return tuple(evt for evt in self._audit_events if evt.workspace_id == ws_id)


_BYOK_MANAGER_HOLDER: Final[list[ByokStateManager | None]] = [None]  # mutable-ok: singleton holder
_MANAGER_LOCK: Final = threading.Lock()


def get_byok_state_manager() -> ByokStateManager:
    """Return the process-wide ByokStateManager singleton."""
    with _MANAGER_LOCK:
        existing: Final = _BYOK_MANAGER_HOLDER[0]
        if existing is None:
            created: Final = ByokStateManager()
            _BYOK_MANAGER_HOLDER[0] = created
            return created
        return existing


def set_byok_state_manager(manager: ByokStateManager) -> None:
    """Override the process-wide ByokStateManager singleton."""
    with _MANAGER_LOCK:
        _BYOK_MANAGER_HOLDER[0] = manager


def reset_byok_state_manager() -> None:
    """Reset the process-wide ByokStateManager singleton cleanly between test runs."""
    with _MANAGER_LOCK:
        _BYOK_MANAGER_HOLDER[0] = None

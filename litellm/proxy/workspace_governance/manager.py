"""Manager, snapshot/rollback persistence, and resource checker for workspace governance."""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from litellm.proxy.workspace_governance.models import (
    ConfigRollbackRequest,
    EffectiveGovernancePolicy,
    GovernanceAuditListResponse,
    GovernanceAuditRecord,
    GovernanceConfigSnapshot,
    GovernanceConfigVersionResponse,
    GovernanceDecisionOutcome,
    GovernanceHealthResponse,
    GovernanceKeyIssueRequest,
    GovernanceKeyRecord,
    GovernanceKeyResponse,
    GovernanceKeyRevokeRequest,
    GovernanceKeyRotateRequest,
    HistoricalAccessCheckRequest,
    HistoricalAccessCheckResponse,
    HistoricalResourceRecord,
    HistoricalResourceRegisterRequest,
    PolicyLayerBundle,
    QuotaCounterState,
    WorkspacePolicyUpdateRequest,
    WorkspaceRecord,
    WorkspaceResponse,
    WorkspaceUpsertRequest,
    raise_workspace_governance_http_error,
)
from litellm.proxy.workspace_governance.policy_intersection import (
    evaluate_four_dimensional_resource_access,
    intersect_admission_policies,
    intersect_budget_policies,
    intersect_content_policies,
)
from litellm.proxy.workspace_governance.shared_backend import (
    InMemorySharedGovernanceBackend,
    SharedGovernanceBackendError,
    SharedGovernanceKVBackend,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_V = TypeVar("_V")
HistoricalAccessGuard: TypeAlias = Callable[[str, GovernanceKeyRecord, HistoricalResourceRecord], str | None]

_LATEST_SNAPSHOT_KEY: Final[str] = "gov:snapshot:latest"
_SNAPSHOT_VERSION_KEY_PREFIX: Final[str] = "gov:snapshot:v:"
_AUDIT_LOG_KEY: Final[str] = "gov:audit:log"
_REDACTED_VALUE: Final[str] = "***REDACTED***"
_SECRET_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(secret|token|password|passwd|api_key|apikey|authorization|private_key|credential|raw_key)",
    re.IGNORECASE,
)


def _with_mapping_entry(source: Mapping[str, _V], key: str, value: _V) -> Mapping[str, _V]:
    return {**source, key: value}


def _merged_str_mapping(left: Mapping[str, str], right: Mapping[str, str]) -> Mapping[str, str]:
    return {**left, **right}


def hash_governance_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest for a raw governance or inference token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def redact_audit_value(value: object) -> object:
    """Recursively mask sensitive fields before writing audit records."""
    if isinstance(value, Mapping):
        return {
            str(key): _REDACTED_VALUE if _SECRET_KEY_PATTERN.search(str(key)) else redact_audit_value(item)  # pyright: ignore[reportUnknownArgumentType]  # untyped audit dict item
            for key, item in value.items()  # pyright: ignore[reportUnknownVariableType]  # untyped audit dict pair
        }
    if isinstance(value, (list, tuple)):
        return tuple(
            redact_audit_value(item)  # pyright: ignore[reportUnknownArgumentType]  # untyped audit sequence item
            for item in value  # pyright: ignore[reportUnknownVariableType]  # untyped audit sequence
        )
    return value


def redact_audit_mapping(details: Mapping[str, object]) -> Mapping[str, object]:
    """Redact sensitive keys from a top-level audit mapping."""
    result: Final[object] = redact_audit_value(details)
    if isinstance(result, Mapping):
        return {
            str(k): v  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]  # redacted JSON dict entry
            for k, v in result.items()  # pyright: ignore[reportUnknownVariableType]  # redacted JSON dict pair
        }
    return {}


def read_auth_metadata_entry(valid_token: UserAPIKeyAuth, key: str) -> object:
    """Safely extract one metadata entry from legacy untyped UserAPIKeyAuth."""
    return valid_token.metadata.get(key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # UserAPIKeyAuth.metadata is an untyped legacy dict


def resolve_governance_key_for_auth(
    valid_token: UserAPIKeyAuth,
    manager: WorkspaceGovernanceManager,
) -> GovernanceKeyRecord | None:
    """Resolve a WorkspaceGovernance KeyRecord from UserAPIKeyAuth via token, metadata, or id."""
    if valid_token.api_key:
        by_token: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_token(valid_token.api_key)
        if by_token is not None:
            return by_token
    gov_key_id: Final[object] = read_auth_metadata_entry(valid_token, "governance_key_id")
    if isinstance(gov_key_id, str) and gov_key_id:
        by_meta_id: Final[GovernanceKeyRecord | None] = manager.resolve_key_by_id(gov_key_id)
        if by_meta_id is not None:
            return by_meta_id
    if valid_token.token:
        return manager.resolve_key_by_id(valid_token.token)
    return None


class WorkspaceGovernanceManager:
    """Thread-safe workspace governance coordinator backed by a shared KV/quota store."""

    def __init__(
        self,
        *,
        backend: SharedGovernanceKVBackend | None = None,
        user_api_key_cache: object | None = None,
    ) -> None:
        self._backend: Final[SharedGovernanceKVBackend] = backend or InMemorySharedGovernanceBackend()
        self._user_api_key_cache: object | None = user_api_key_cache
        self._lock: Final[threading.RLock] = threading.RLock()
        self._token_hash_to_key_id: Final = dict[str, str]()
        self._token_hash_to_raw_eviction: Final = dict[str, str]()
        self._historical_access_guards: Final = list[HistoricalAccessGuard]()
        self._snapshot: GovernanceConfigSnapshot = self._load_or_init_snapshot()

    def register_historical_access_guard(self, guard: HistoricalAccessGuard) -> None:
        """Register an additional live permission or security guard for historical access checks."""
        with self._lock:
            if guard not in self._historical_access_guards:
                self._historical_access_guards.append(guard)

    def attach_user_api_key_cache(self, cache: object | None) -> None:
        """Attach proxy API key cache so revocations and rotations evict stale tokens immediately."""
        with self._lock:
            self._user_api_key_cache = cache

    def _load_or_init_snapshot(self) -> GovernanceConfigSnapshot:
        raw: Final[Mapping[str, object] | None] = self._backend.get_json(_LATEST_SNAPSHOT_KEY)
        if raw is None:
            initial: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=0,
                created_at_epoch=time.time(),
                created_by="system",
            )
            serialized: Final[Mapping[str, object]] = initial.model_dump(mode="json")
            self._backend.set_json(_LATEST_SNAPSHOT_KEY, serialized)
            self._backend.set_json(f"{_SNAPSHOT_VERSION_KEY_PREFIX}0", serialized)
            return initial
        loaded: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot.model_validate(raw)
        self._rebuild_token_index(loaded)
        return loaded

    def reload_from_backend(self) -> GovernanceConfigSnapshot:
        """Reload active snapshot and derived token indexes from the shared backend."""
        with self._lock:
            raw: Final[Mapping[str, object] | None] = self._backend.get_json(_LATEST_SNAPSHOT_KEY)
            if raw is None:
                return self._snapshot
            loaded: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot.model_validate(raw)
            self._snapshot = loaded
            self._rebuild_token_index(loaded)
            return loaded

    def _rebuild_token_index(self, snapshot: GovernanceConfigSnapshot) -> None:
        self._token_hash_to_key_id.clear()
        for key_id, key_record in snapshot.keys.items():
            self._token_hash_to_key_id[key_record.token_hash] = key_id

    def _evict_auth_cache_for_key(self, key_record: GovernanceKeyRecord) -> None:
        cache: Final[object | None] = self._user_api_key_cache
        if cache is None:
            return
        delete_fn: Final[object | None] = getattr(cache, "delete_cache", None)
        if not callable(delete_fn):
            return
        raw_token: Final[str | None] = self._token_hash_to_raw_eviction.get(key_record.token_hash)
        candidates: Final[tuple[str, ...]] = (
            (key_record.key_id, key_record.token_hash, raw_token, hash_governance_token(raw_token))
            if raw_token is not None
            else (key_record.key_id, key_record.token_hash)
        )
        for candidate in candidates:
            _ = delete_fn(candidate)

    def _persist_snapshot_and_audit(
        self,
        *,
        next_snapshot: GovernanceConfigSnapshot,
        actor_subject_id: str,
        actor_key_id: str,
        action: str,
        target_workspace_id: str | None,
        details: Mapping[str, object],
    ) -> None:
        serialized: Final[Mapping[str, object]] = next_snapshot.model_dump(mode="json")
        self._backend.set_json(f"{_SNAPSHOT_VERSION_KEY_PREFIX}{next_snapshot.version}", serialized)
        self._backend.set_json(_LATEST_SNAPSHOT_KEY, serialized)
        self._snapshot = next_snapshot
        self._rebuild_token_index(next_snapshot)

        raw_log: Final[Mapping[str, object] | None] = self._backend.get_json(_AUDIT_LOG_KEY)
        existing_entries_raw: Final[object] = raw_log.get("entries", []) if raw_log else []
        existing_entries: Final[tuple[object, ...]] = (  # pyright: ignore[reportUnknownVariableType]  # deserialized JSON audit list
            tuple(existing_entries_raw)  # pyright: ignore[reportUnknownArgumentType]  # deserialized JSON audit list
            if isinstance(existing_entries_raw, list)
            else ()
        )
        entry: Final[GovernanceAuditRecord] = GovernanceAuditRecord(
            audit_id=f"aud_{uuid.uuid4().hex[:12]}",
            version=next_snapshot.version,
            actor_subject_id=actor_subject_id,
            actor_key_id=actor_key_id,
            action=action,
            target_workspace_id=target_workspace_id,
            timestamp_epoch=time.time(),
            details=redact_audit_mapping(details),
        )
        updated_entries: Final[tuple[object, ...]] = (*existing_entries, entry.model_dump(mode="json"))
        self._backend.set_json(_AUDIT_LOG_KEY, {"entries": updated_entries})

    @property
    def current_version(self) -> int:
        """Return latest committed governance configuration version."""
        with self._lock:
            return self._snapshot.version

    def resolve_workspace(self, workspace_id: str) -> WorkspaceRecord | None:
        """Look up a workspace record after syncing latest state from shared backend."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        return snapshot.workspaces.get(workspace_id)

    def resolve_key_by_id(self, key_id: str) -> GovernanceKeyRecord | None:
        """Look up a governance credential record by key_id."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        return snapshot.keys.get(key_id)

    def resolve_key_by_token_hash(self, token_hash: str) -> GovernanceKeyRecord | None:
        """Look up a governance credential record by SHA-256 token digest."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        key_id: Final[str | None] = self._token_hash_to_key_id.get(token_hash)
        if key_id is None:
            return None
        return snapshot.keys.get(key_id)

    def resolve_key_by_token(self, raw_token: str) -> GovernanceKeyRecord | None:
        """Look up a governance credential record by raw bearer token or pre-hashed SHA-256 digest."""
        by_raw_digest: Final[GovernanceKeyRecord | None] = self.resolve_key_by_token_hash(
            hash_governance_token(raw_token),
        )
        if by_raw_digest is not None:
            return by_raw_digest
        return self.resolve_key_by_token_hash(raw_token)

    def resolve_effective_policy(
        self,
        workspace_id: str,
        key: GovernanceKeyRecord | None = None,
    ) -> EffectiveGovernancePolicy:
        """Compute Org ∩ Workspace ∩ Key effective policy for the given workspace."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        workspace: Final[WorkspaceRecord | None] = snapshot.workspaces.get(workspace_id)
        if workspace is None:
            raise_workspace_governance_http_error(
                404,
                "workspace_not_found",
                f"Workspace '{workspace_id}' does not exist.",
            )
        org_bundle: Final[PolicyLayerBundle | None] = snapshot.organization_policies.get(
            workspace.organization_id,
        )
        effective_budget: Final = intersect_budget_policies(
            [
                org_bundle.budget if org_bundle else None,
                workspace.budget_policy,
                key.budget_policy if key else None,
            ]
        )
        effective_admission: Final = intersect_admission_policies(
            [
                org_bundle.admission if org_bundle else None,
                workspace.admission_policy,
                key.admission_policy if key else None,
            ]
        )
        effective_content: Final = intersect_content_policies(
            [
                org_bundle.content if org_bundle else None,
                workspace.content_policy,
                key.content_policy if key else None,
            ]
        )
        return EffectiveGovernancePolicy(
            workspace_id=workspace_id,
            budget=effective_budget,
            admission=effective_admission,
            content=effective_content,
            config_version=snapshot.version,
        )

    def upsert_workspace(
        self,
        request: WorkspaceUpsertRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> WorkspaceResponse:
        """Create or update an isolated workspace and optional organization policy."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            now_epoch: Final[float] = time.time()
            existing: Final[WorkspaceRecord | None] = current.workspaces.get(request.workspace_id)
            workspace: Final[WorkspaceRecord] = WorkspaceRecord(
                workspace_id=request.workspace_id,
                organization_id=request.organization_id,
                name=request.name,
                created_at_epoch=existing.created_at_epoch if existing else now_epoch,
                budget_policy=request.budget_policy,
                admission_policy=request.admission_policy,
                content_policy=request.content_policy,
                active=request.active,
            )
            next_orgs: Final[Mapping[str, PolicyLayerBundle]] = (
                _with_mapping_entry(
                    current.organization_policies,
                    request.organization_id,
                    request.organization_policy,
                )
                if request.organization_policy is not None
                else current.organization_policies
            )
            next_workspaces: Final[Mapping[str, WorkspaceRecord]] = _with_mapping_entry(
                current.workspaces,
                request.workspace_id,
                workspace,
            )
            next_secrets: Final[Mapping[str, str]] = _merged_str_mapping(
                current.config_secrets,
                request.config_secrets,
            )

            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=now_epoch,
                created_by=actor_subject_id,
                organization_policies=next_orgs,
                workspaces=next_workspaces,
                keys=current.keys,
                historical_resources=current.historical_resources,
                config_secrets=next_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="workspace_upsert",
                target_workspace_id=request.workspace_id,
                details={
                    "workspace_id": request.workspace_id,
                    "organization_id": request.organization_id,
                    "active": request.active,
                    "config_secrets": request.config_secrets,
                },
            )
            return WorkspaceResponse(workspace=workspace, config_version=next_snapshot.version)

    def update_workspace_policy(
        self,
        request: WorkspacePolicyUpdateRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> EffectiveGovernancePolicy:
        """Update decoupled budget, admission, or content rules for a workspace or organization."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            workspace: Final[WorkspaceRecord | None] = current.workspaces.get(request.workspace_id)
            if workspace is None:
                raise_workspace_governance_http_error(
                    404,
                    "workspace_not_found",
                    f"Workspace '{request.workspace_id}' does not exist.",
                )
            org_id: Final[str] = request.organization_id or workspace.organization_id
            next_orgs: Final[Mapping[str, PolicyLayerBundle]] = (
                _with_mapping_entry(current.organization_policies, org_id, request.organization_policy)
                if request.organization_policy is not None
                else current.organization_policies
            )
            updated_workspace: Final[WorkspaceRecord] = WorkspaceRecord(
                workspace_id=workspace.workspace_id,
                organization_id=workspace.organization_id,
                name=workspace.name,
                created_at_epoch=workspace.created_at_epoch,
                budget_policy=request.budget_policy if request.budget_policy is not None else workspace.budget_policy,
                admission_policy=(
                    request.admission_policy if request.admission_policy is not None else workspace.admission_policy
                ),
                content_policy=request.content_policy
                if request.content_policy is not None
                else workspace.content_policy,
                active=workspace.active,
            )
            next_workspaces: Final[Mapping[str, WorkspaceRecord]] = _with_mapping_entry(
                current.workspaces,
                workspace.workspace_id,
                updated_workspace,
            )

            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=time.time(),
                created_by=actor_subject_id,
                organization_policies=next_orgs,
                workspaces=next_workspaces,
                keys=current.keys,
                historical_resources=current.historical_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="workspace_policy_update",
                target_workspace_id=workspace.workspace_id,
                details={
                    "workspace_id": workspace.workspace_id,
                    "organization_id": org_id,
                    "updated_budget": request.budget_policy is not None,
                    "updated_admission": request.admission_policy is not None,
                    "updated_content": request.content_policy is not None,
                },
            )
            return self.resolve_effective_policy(workspace.workspace_id)

    def issue_key(
        self,
        request: GovernanceKeyIssueRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> GovernanceKeyResponse:
        """Issue a workspace-scoped management or inference credential."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            workspace: Final[WorkspaceRecord | None] = current.workspaces.get(request.workspace_id)
            if workspace is None:
                raise_workspace_governance_http_error(
                    404,
                    "workspace_not_found",
                    f"Workspace '{request.workspace_id}' does not exist.",
                )
            if workspace.organization_id != request.organization_id:
                raise_workspace_governance_http_error(
                    403,
                    "cross_workspace_access_forbidden",
                    "Credential organization does not match target workspace organization.",
                )

            raw_token: Final[str] = request.raw_token or f"sk-gov-{secrets.token_urlsafe(16)}"
            token_hash: Final[str] = hash_governance_token(raw_token)
            now_epoch: Final[float] = request.created_at_epoch if request.created_at_epoch is not None else time.time()
            key_record: Final[GovernanceKeyRecord] = GovernanceKeyRecord(
                key_id=request.key_id,
                token_hash=token_hash,
                key_kind=request.key_kind,
                organization_id=request.organization_id,
                workspace_id=request.workspace_id,
                subject_id=request.subject_id,
                created_at_epoch=now_epoch,
                allowed_scopes=request.allowed_scopes,
                history_access_from_epoch=now_epoch,
                inherit_history_from_epoch=None,
                explicit_history_migration=False,
                rotated_from_key_id=None,
                revoked=False,
                revoked_at_epoch=None,
                budget_policy=request.budget_policy,
                admission_policy=request.admission_policy,
                content_policy=request.content_policy,
                allowed_resource_ids=request.allowed_resource_ids,
            )
            self._token_hash_to_raw_eviction[token_hash] = raw_token

            next_keys: Final[Mapping[str, GovernanceKeyRecord]] = _with_mapping_entry(
                current.keys,
                key_record.key_id,
                key_record,
            )
            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=now_epoch,
                created_by=actor_subject_id,
                organization_policies=current.organization_policies,
                workspaces=current.workspaces,
                keys=next_keys,
                historical_resources=current.historical_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="key_issue",
                target_workspace_id=request.workspace_id,
                details={
                    "key_id": request.key_id,
                    "key_kind": request.key_kind.value,
                    "subject_id": request.subject_id,
                    "raw_token": raw_token,
                },
            )
            return GovernanceKeyResponse(
                key=key_record,
                issued_token=raw_token,
                config_version=next_snapshot.version,
            )

    def rotate_key(
        self,
        request: GovernanceKeyRotateRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> GovernanceKeyResponse:
        """Rotate a credential with explicit same-subject history migration semantics."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            source: Final[GovernanceKeyRecord | None] = current.keys.get(request.source_key_id)
            if source is None:
                raise_workspace_governance_http_error(
                    404,
                    "source_key_not_found",
                    f"Source key '{request.source_key_id}' does not exist.",
                )
            if source.revoked:
                raise_workspace_governance_http_error(
                    403,
                    "source_key_revoked",
                    "Cannot rotate a revoked credential.",
                )

            target_subject: Final[str] = request.actor_subject_id or source.subject_id
            if request.explicit_history_migration and target_subject != source.subject_id:
                raise_workspace_governance_http_error(
                    403,
                    "cross_subject_history_migration_forbidden",
                    "History migration is only permitted for the exact same subject.",
                )

            raw_token: Final[str] = request.new_raw_token or f"sk-gov-{secrets.token_urlsafe(16)}"
            token_hash: Final[str] = hash_governance_token(raw_token)
            now_epoch: Final[float] = request.rotated_at_epoch if request.rotated_at_epoch is not None else time.time()
            base_scopes: Final[tuple[str, ...]] = (
                request.allowed_scopes if request.allowed_scopes is not None else source.allowed_scopes
            )
            same_subject_migration: Final[bool] = (
                request.explicit_history_migration and target_subject == source.subject_id
            )
            inherit_from_epoch: Final[float | None] = (
                (
                    source.inherit_history_from_epoch
                    if source.inherit_history_from_epoch is not None
                    else source.history_access_from_epoch
                )
                if same_subject_migration
                else None
            )
            new_key: Final[GovernanceKeyRecord] = GovernanceKeyRecord(
                key_id=request.new_key_id,
                token_hash=token_hash,
                key_kind=source.key_kind,
                organization_id=source.organization_id,
                workspace_id=source.workspace_id,
                subject_id=target_subject,
                created_at_epoch=now_epoch,
                allowed_scopes=base_scopes,
                history_access_from_epoch=now_epoch,
                inherit_history_from_epoch=inherit_from_epoch,
                explicit_history_migration=same_subject_migration,
                rotated_from_key_id=source.key_id,
                revoked=False,
                revoked_at_epoch=None,
                budget_policy=source.budget_policy,
                admission_policy=source.admission_policy,
                content_policy=source.content_policy,
                allowed_resource_ids=source.allowed_resource_ids,
            )
            self._token_hash_to_raw_eviction[token_hash] = raw_token

            with_source_update: Final[Mapping[str, GovernanceKeyRecord]] = (
                _with_mapping_entry(
                    current.keys,
                    source.key_id,
                    source.model_copy(update={"revoked": True, "revoked_at_epoch": now_epoch}),
                )
                if request.revoke_previous
                else current.keys
            )
            if request.revoke_previous:
                self._evict_auth_cache_for_key(source)
            next_keys: Final[Mapping[str, GovernanceKeyRecord]] = _with_mapping_entry(
                with_source_update,
                new_key.key_id,
                new_key,
            )

            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=now_epoch,
                created_by=actor_subject_id,
                organization_policies=current.organization_policies,
                workspaces=current.workspaces,
                keys=next_keys,
                historical_resources=current.historical_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="key_rotate",
                target_workspace_id=source.workspace_id,
                details={
                    "source_key_id": source.key_id,
                    "new_key_id": new_key.key_id,
                    "explicit_history_migration": same_subject_migration,
                    "new_raw_token": raw_token,
                },
            )
            return GovernanceKeyResponse(
                key=new_key,
                issued_token=raw_token,
                config_version=next_snapshot.version,
            )

    def revoke_key(
        self,
        request: GovernanceKeyRevokeRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> GovernanceKeyResponse:
        """Immediately revoke a credential and evict cached authentication entries."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            target: Final[GovernanceKeyRecord | None] = current.keys.get(request.key_id)
            if target is None:
                raise_workspace_governance_http_error(
                    404,
                    "key_not_found",
                    f"Credential '{request.key_id}' does not exist.",
                )
            now_epoch: Final[float] = time.time()
            revoked_key: Final[GovernanceKeyRecord] = target.model_copy(
                update={"revoked": True, "revoked_at_epoch": now_epoch}
            )
            self._evict_auth_cache_for_key(target)

            next_keys: Final[Mapping[str, GovernanceKeyRecord]] = _with_mapping_entry(
                current.keys,
                target.key_id,
                revoked_key,
            )
            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=now_epoch,
                created_by=actor_subject_id,
                organization_policies=current.organization_policies,
                workspaces=current.workspaces,
                keys=next_keys,
                historical_resources=current.historical_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="key_revoke",
                target_workspace_id=target.workspace_id,
                details={"key_id": target.key_id, "reason": request.reason},
            )
            return GovernanceKeyResponse(key=revoked_key, issued_token=None, config_version=next_snapshot.version)

    def register_historical_resource(
        self,
        request: HistoricalResourceRegisterRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> HistoricalResourceRecord:
        """Register a historical resource subject to four-dimensional access intersection."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            workspace: Final[WorkspaceRecord | None] = current.workspaces.get(request.workspace_id)
            if workspace is None:
                raise_workspace_governance_http_error(
                    404,
                    "workspace_not_found",
                    f"Workspace '{request.workspace_id}' does not exist.",
                )
            now_epoch: Final[float] = request.created_at_epoch if request.created_at_epoch is not None else time.time()
            record: Final[HistoricalResourceRecord] = HistoricalResourceRecord(
                resource_id=request.resource_id,
                resource_type=request.resource_type,
                organization_id=request.organization_id,
                workspace_id=request.workspace_id,
                owner_subject_id=request.owner_subject_id,
                grantor_key_id=request.grantor_key_id,
                created_at_epoch=now_epoch,
                authorized_subjects=request.authorized_subjects,
                authorized_key_ids=request.authorized_key_ids,
                grant_revoked=request.grant_revoked,
                sensitivity_level=request.sensitivity_level,
                metadata=request.metadata,
            )
            next_resources: Final[Mapping[str, HistoricalResourceRecord]] = _with_mapping_entry(
                current.historical_resources,
                record.resource_id,
                record,
            )
            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=now_epoch,
                created_by=actor_subject_id,
                organization_policies=current.organization_policies,
                workspaces=current.workspaces,
                keys=current.keys,
                historical_resources=next_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="resource_register",
                target_workspace_id=record.workspace_id,
                details={
                    "resource_id": record.resource_id,
                    "resource_type": record.resource_type.value,
                    "owner_subject_id": record.owner_subject_id,
                },
            )
            return record

    def revoke_resource_grant(
        self,
        resource_id: str,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> HistoricalResourceRecord:
        """Revoke direct resource authorization grant."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            resource: Final[HistoricalResourceRecord | None] = current.historical_resources.get(resource_id)
            if resource is None:
                raise_workspace_governance_http_error(
                    404,
                    "resource_not_found",
                    f"Historical resource '{resource_id}' does not exist.",
                )
            updated: Final[HistoricalResourceRecord] = resource.model_copy(update={"grant_revoked": True})
            next_resources: Final[Mapping[str, HistoricalResourceRecord]] = _with_mapping_entry(
                current.historical_resources,
                resource_id,
                updated,
            )
            next_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=time.time(),
                created_by=actor_subject_id,
                organization_policies=current.organization_policies,
                workspaces=current.workspaces,
                keys=current.keys,
                historical_resources=next_resources,
                config_secrets=current.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=next_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="resource_grant_revoke",
                target_workspace_id=resource.workspace_id,
                details={"resource_id": resource_id},
            )
            return updated

    def check_historical_access(self, request: HistoricalAccessCheckRequest) -> HistoricalAccessCheckResponse:
        """Evaluate four-dimensional access intersection for a historical resource read."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        resource: Final[HistoricalResourceRecord | None] = snapshot.historical_resources.get(request.resource_id)
        if resource is None:
            raise_workspace_governance_http_error(
                404,
                "resource_not_found",
                f"Historical resource '{request.resource_id}' does not exist.",
            )
        key: Final[GovernanceKeyRecord | None] = snapshot.keys.get(request.key_id)
        if key is None:
            return HistoricalAccessCheckResponse(
                outcome=GovernanceDecisionOutcome.DENY,
                allowed=False,
                reason_code="credential_not_found",
                resource_id=resource.resource_id,
                workspace_id=resource.workspace_id,
                key_id=request.key_id,
            )
        workspace: Final[WorkspaceRecord | None] = snapshot.workspaces.get(resource.workspace_id)
        if workspace is None:
            raise_workspace_governance_http_error(
                404,
                "workspace_not_found",
                f"Workspace '{resource.workspace_id}' does not exist.",
            )
        with self._lock:
            guards: Final[tuple[HistoricalAccessGuard, ...]] = tuple(self._historical_access_guards)
        for guard in guards:
            denial_reason: str | None = guard(request.actor_subject_id, key, resource)
            if denial_reason is not None:
                return HistoricalAccessCheckResponse(
                    outcome=GovernanceDecisionOutcome.DENY,
                    allowed=False,
                    reason_code=denial_reason,
                    resource_id=resource.resource_id,
                    workspace_id=resource.workspace_id,
                    key_id=key.key_id,
                )
        effective: Final[EffectiveGovernancePolicy] = self.resolve_effective_policy(
            resource.workspace_id,
            key=key,
        )
        return evaluate_four_dimensional_resource_access(
            actor_subject_id=request.actor_subject_id,
            key=key,
            workspace=workspace,
            effective_policy=effective,
            resource=resource,
        )

    def rollback_to_version(
        self,
        request: ConfigRollbackRequest,
        *,
        actor_subject_id: str,
        actor_key_id: str,
    ) -> GovernanceConfigVersionResponse:
        """Rollback configuration snapshot to target_version while preserving shared quotas."""
        with self._lock:
            current: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
            target_raw: Final[Mapping[str, object] | None] = self._backend.get_json(
                f"{_SNAPSHOT_VERSION_KEY_PREFIX}{request.target_version}"
            )
            if target_raw is None:
                raise_workspace_governance_http_error(
                    404,
                    "config_version_not_found",
                    f"Config version {request.target_version} does not exist.",
                )
            target_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot.model_validate(target_raw)
            rolled_snapshot: Final[GovernanceConfigSnapshot] = GovernanceConfigSnapshot(
                version=current.version + 1,
                created_at_epoch=time.time(),
                created_by=actor_subject_id,
                organization_policies=target_snapshot.organization_policies,
                workspaces=target_snapshot.workspaces,
                keys=target_snapshot.keys,
                historical_resources=target_snapshot.historical_resources,
                config_secrets=target_snapshot.config_secrets,
            )
            self._persist_snapshot_and_audit(
                next_snapshot=rolled_snapshot,
                actor_subject_id=actor_subject_id,
                actor_key_id=actor_key_id,
                action="config_rollback",
                target_workspace_id=None,
                details={
                    "rolled_back_from_version": current.version,
                    "restored_from_version": request.target_version,
                    "reason": request.reason,
                },
            )
            return GovernanceConfigVersionResponse(
                version=rolled_snapshot.version,
                rolled_back_from_version=current.version,
                restored_from_version=request.target_version,
            )

    def list_audit_entries(self) -> GovernanceAuditListResponse:
        """Return redacted control-plane audit records ordered chronologically."""
        snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        raw_log: Final[Mapping[str, object] | None] = self._backend.get_json(_AUDIT_LOG_KEY)
        raw_entries: Final[object] = raw_log.get("entries", []) if raw_log else []
        entries: Final[tuple[GovernanceAuditRecord, ...]] = (
            tuple(
                GovernanceAuditRecord.model_validate(item)
                for item in raw_entries  # pyright: ignore[reportUnknownVariableType]  # JSON audit entries list
            )
            if isinstance(raw_entries, list)
            else ()
        )
        return GovernanceAuditListResponse(entries=entries, current_version=snapshot.version)

    def get_quota_state(self, workspace_id: str) -> QuotaCounterState:
        """Return current shared quota counters for workspace_id."""
        return self._backend.get_quota(workspace_id)

    def consume_and_verify_quota(
        self,
        *,
        workspace_id: str,
        effective_policy: EffectiveGovernancePolicy,
        add_spend_usd: float = 0.0,
        add_requests: int = 1,
        add_tokens: int = 0,
    ) -> QuotaCounterState:
        """Atomically verify workspace budget/request/token limits and increment counters."""
        try:
            allowed, next_state, reason = self._backend.atomic_consume_quota(
                workspace_id=workspace_id,
                add_spend_usd=add_spend_usd,
                add_requests=add_requests,
                add_tokens=add_tokens,
                max_budget_usd=effective_policy.budget.max_budget_usd,
                max_requests=effective_policy.budget.max_requests,
                max_tokens=effective_policy.budget.max_tokens,
                deny_over_budget=effective_policy.budget.deny_over_budget,
            )
        except SharedGovernanceBackendError as exc:
            raise_workspace_governance_http_error(
                503,
                "shared_governance_backend_unavailable",
                str(exc),
            )
        if not allowed:
            raise_workspace_governance_http_error(
                429,
                reason or "workspace_quota_exceeded",
                f"Workspace '{workspace_id}' quota limit reached ({reason}).",
                details={"workspace_id": workspace_id, "quota_state": next_state.model_dump(mode="json")},
            )
        return next_state

    def check_health(self) -> GovernanceHealthResponse:
        """Verify shared backend connectivity and report current governance health."""
        if not self._backend.ping():
            raise_workspace_governance_http_error(
                503,
                "shared_governance_backend_unavailable",
                "Shared governance backend ping failed.",
            )
        try:
            snapshot: Final[GovernanceConfigSnapshot] = self.reload_from_backend()
        except SharedGovernanceBackendError as exc:
            raise_workspace_governance_http_error(
                503,
                "shared_governance_backend_unavailable",
                str(exc),
            )
        return GovernanceHealthResponse(
            status="ok",
            backend_healthy=True,
            config_version=snapshot.version,
            workspace_count=len(snapshot.workspaces),
        )


class WorkspaceManagedResourceAccessChecker:
    """Adapter implementing LiteLLM ManagedResourceAccessChecker over workspace governance."""

    def __init__(self, manager: WorkspaceGovernanceManager) -> None:
        self._manager: Final[WorkspaceGovernanceManager] = manager

    async def can_user_call_unified_file_id(
        self,
        unified_file_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        """Evaluate four-dimensional access for a unified file identifier."""
        return self._evaluate_unified_resource(unified_file_id, user_api_key_dict)

    async def can_user_call_unified_object_id(
        self,
        unified_object_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        """Evaluate four-dimensional access for a unified batch or response object identifier."""
        return self._evaluate_unified_resource(unified_object_id, user_api_key_dict)

    def _evaluate_unified_resource(
        self,
        resource_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        snapshot: Final[GovernanceConfigSnapshot] = self._manager.reload_from_backend()
        if resource_id not in snapshot.historical_resources:
            return True
        resolved_key: Final[GovernanceKeyRecord | None] = resolve_governance_key_for_auth(
            user_api_key_dict,
            self._manager,
        )
        if resolved_key is None:
            return False
        actor_subject: Final[str] = str(user_api_key_dict.user_id or resolved_key.subject_id)
        decision: Final[HistoricalAccessCheckResponse] = self._manager.check_historical_access(
            HistoricalAccessCheckRequest(
                resource_id=resource_id,
                key_id=resolved_key.key_id,
                actor_subject_id=actor_subject,
            )
        )
        return decision.allowed


_MANAGER_LOCK: Final[threading.RLock] = threading.RLock()
_MANAGER_HOLDER: Final = dict[str, WorkspaceGovernanceManager]()


def get_workspace_governance_manager() -> WorkspaceGovernanceManager:
    """Return the process-wide WorkspaceGovernanceManager singleton."""
    with _MANAGER_LOCK:
        existing: Final[WorkspaceGovernanceManager | None] = _MANAGER_HOLDER.get("default")
        if existing is not None:
            return existing
        created: Final[WorkspaceGovernanceManager] = WorkspaceGovernanceManager()
        _MANAGER_HOLDER["default"] = created
        return created


def set_workspace_governance_manager(manager: WorkspaceGovernanceManager) -> None:
    """Install a custom WorkspaceGovernanceManager (for example Redis-backed or test instance)."""
    with _MANAGER_LOCK:
        _MANAGER_HOLDER["default"] = manager


def reset_workspace_governance_manager() -> None:
    """Reset singleton state for isolated unit tests."""
    with _MANAGER_LOCK:
        _MANAGER_HOLDER.pop("default", None)

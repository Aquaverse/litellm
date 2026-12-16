"""Deny-first policy intersection and four-dimensional resource access evaluator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

from litellm.proxy.workspace_governance.models import (
    PII_MODE_STRICTNESS,
    SENSITIVITY_ORDER,
    AdmissionPolicySpec,
    BudgetQuotaPolicySpec,
    ContentProtectionPolicySpec,
    CredentialKind,
    EffectiveGovernancePolicy,
    GovernanceDecisionOutcome,
    GovernanceKeyRecord,
    HistoricalAccessCheckResponse,
    HistoricalResourceRecord,
    WorkspaceRecord,
)


def _min_optional_float(values: Sequence[float | None]) -> float | None:
    present: Final[tuple[float, ...]] = tuple(value for value in values if value is not None)
    if not present:
        return None
    return min(present)


def _min_optional_int(values: Sequence[int | None]) -> int | None:
    present: Final[tuple[int, ...]] = tuple(value for value in values if value is not None)
    if not present:
        return None
    return min(present)


def _collect_denied_items(
    layers: Sequence[AdmissionPolicySpec],
    get_denied: Callable[[AdmissionPolicySpec], tuple[str, ...]],
) -> frozenset[str]:
    collected: Final = set[str]()
    for layer in layers:
        for item in get_denied(layer):
            collected.add(item)
    return frozenset(collected)


def _merge_admission_dimension(
    layers: Sequence[AdmissionPolicySpec],
    get_allowed: Callable[[AdmissionPolicySpec], tuple[str, ...]],
    get_denied: Callable[[AdmissionPolicySpec], tuple[str, ...]],
    is_configured: Callable[[AdmissionPolicySpec], bool],
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    denied_set: Final[frozenset[str]] = _collect_denied_items(layers, get_denied)
    allow_sets: Final[tuple[frozenset[str], ...]] = tuple(
        frozenset(get_allowed(layer)) for layer in layers if get_allowed(layer) or is_configured(layer)
    )
    if not allow_sets:
        return ((), tuple(sorted(denied_set)), False)

    intersected: Final[frozenset[str]] = allow_sets[0].intersection(*allow_sets[1:]) - denied_set
    return (tuple(sorted(intersected)), tuple(sorted(denied_set)), True)


def intersect_budget_policies(
    layers: Sequence[BudgetQuotaPolicySpec | None],
) -> BudgetQuotaPolicySpec:
    """Intersect decoupled budget policies across hierarchy tiers (strictest limit wins)."""
    active: Final[tuple[BudgetQuotaPolicySpec, ...]] = tuple(layer for layer in layers if layer is not None)
    if not active:
        return BudgetQuotaPolicySpec()

    return BudgetQuotaPolicySpec(
        max_budget_usd=_min_optional_float([layer.max_budget_usd for layer in active]),
        max_requests=_min_optional_int([layer.max_requests for layer in active]),
        max_tokens=_min_optional_int([layer.max_tokens for layer in active]),
        deny_over_budget=any(layer.deny_over_budget for layer in active),
    )


def intersect_admission_policies(
    layers: Sequence[AdmissionPolicySpec | None],
) -> AdmissionPolicySpec:
    """Intersect model, provider, and route admission policies with deny-first precedence."""
    active: Final[tuple[AdmissionPolicySpec, ...]] = tuple(layer for layer in layers if layer is not None)
    if not active:
        return AdmissionPolicySpec()

    models_allowed, models_denied, models_configured = _merge_admission_dimension(
        active,
        lambda layer: layer.allowed_models,
        lambda layer: layer.denied_models,
        lambda layer: layer.models_allowlist_configured,
    )
    providers_allowed, providers_denied, providers_configured = _merge_admission_dimension(
        active,
        lambda layer: layer.allowed_providers,
        lambda layer: layer.denied_providers,
        lambda layer: layer.providers_allowlist_configured,
    )
    routes_allowed, routes_denied, routes_configured = _merge_admission_dimension(
        active,
        lambda layer: layer.allowed_routes,
        lambda layer: layer.denied_routes,
        lambda layer: layer.routes_allowlist_configured,
    )
    return AdmissionPolicySpec(
        allowed_models=models_allowed,
        denied_models=models_denied,
        models_allowlist_configured=models_configured,
        allowed_providers=providers_allowed,
        denied_providers=providers_denied,
        providers_allowlist_configured=providers_configured,
        allowed_routes=routes_allowed,
        denied_routes=routes_denied,
        routes_allowlist_configured=routes_configured,
    )


def _collect_required_guardrails(layers: Sequence[ContentProtectionPolicySpec]) -> tuple[str, ...]:
    names: Final = set[str]()
    for layer in layers:
        names.update(layer.required_guardrails)
    return tuple(sorted(names))


def intersect_content_policies(
    layers: Sequence[ContentProtectionPolicySpec | None],
) -> ContentProtectionPolicySpec:
    """Intersect content protection policies using strictest security posture."""
    active: Final[tuple[ContentProtectionPolicySpec, ...]] = tuple(layer for layer in layers if layer is not None)
    if not active:
        return ContentProtectionPolicySpec()

    required_guardrails: Final[tuple[str, ...]] = _collect_required_guardrails(active)
    strictest_mode: Final[str] = max(
        active,
        key=lambda layer: PII_MODE_STRICTNESS.get(layer.pii_redaction_mode, 2),
    ).pii_redaction_mode
    lowest_sensitivity: Final[str] = min(
        active,
        key=lambda layer: SENSITIVITY_ORDER.get(layer.max_sensitivity_level, 2),
    ).max_sensitivity_level

    return ContentProtectionPolicySpec(
        require_guardrails=any(layer.require_guardrails for layer in active),
        required_guardrails=required_guardrails,
        prohibited_guardrails_bypass=any(layer.prohibited_guardrails_bypass for layer in active),
        pii_redaction_mode=strictest_mode,
        allow_unredacted_history=all(layer.allow_unredacted_history for layer in active),
        max_sensitivity_level=lowest_sensitivity,
    )


def check_admission_target(
    policy: AdmissionPolicySpec,
    *,
    model: str | None = None,
    provider: str | None = None,
    route: str | None = None,
) -> tuple[bool, str | None]:
    """Evaluate a request target against a deny-first admission policy intersection."""
    if model is not None:
        if model in policy.denied_models:
            return (False, "admission_model_denied")
        if policy.models_allowlist_configured and model not in policy.allowed_models:
            return (False, "admission_model_not_allowed")

    if provider is not None:
        if provider in policy.denied_providers:
            return (False, "admission_provider_denied")
        if policy.providers_allowlist_configured and provider not in policy.allowed_providers:
            return (False, "admission_provider_not_allowed")

    if route is not None:
        if route in policy.denied_routes:
            return (False, "admission_route_denied")
        if policy.routes_allowlist_configured and route not in policy.allowed_routes:
            return (False, "admission_route_not_allowed")

    return (True, None)


def _deny_access(
    resource: HistoricalResourceRecord,
    key: GovernanceKeyRecord,
    reason_code: str,
) -> HistoricalAccessCheckResponse:
    return HistoricalAccessCheckResponse(
        outcome=GovernanceDecisionOutcome.DENY,
        allowed=False,
        reason_code=reason_code,
        resource_id=resource.resource_id,
        workspace_id=resource.workspace_id,
        key_id=key.key_id,
    )


def _has_resource_scope(key: GovernanceKeyRecord, resource: HistoricalResourceRecord) -> bool:
    resource_scope: Final[str] = f"resource:{resource.resource_type.value}:read"
    has_scope: Final[bool] = "history:read" in key.allowed_scopes or resource_scope in key.allowed_scopes
    if not has_scope:
        return False
    return not (key.allowed_resource_ids and resource.resource_id not in key.allowed_resource_ids)


def _passes_key_grant_check(key: GovernanceKeyRecord, resource: HistoricalResourceRecord) -> bool:
    if not resource.authorized_key_ids:
        return True
    if key.key_id in resource.authorized_key_ids:
        return True
    return (
        key.explicit_history_migration
        and key.rotated_from_key_id is not None
        and key.rotated_from_key_id in resource.authorized_key_ids
    )


def evaluate_four_dimensional_resource_access(
    *,
    actor_subject_id: str,
    key: GovernanceKeyRecord,
    workspace: WorkspaceRecord,
    effective_policy: EffectiveGovernancePolicy,
    resource: HistoricalResourceRecord,
) -> HistoricalAccessCheckResponse:
    """Evaluate Subject ∩ Workspace Policy ∩ Credential Scopes ∩ Resource Grant."""
    if key.revoked:
        return _deny_access(resource, key, "credential_revoked")

    if key.key_kind in {CredentialKind.MANAGEMENT, CredentialKind.ADMIN_VIEW_ONLY}:
        return _deny_access(resource, key, "management_credential_payload_forbidden")

    if key.workspace_id != resource.workspace_id or workspace.workspace_id != resource.workspace_id:
        return _deny_access(resource, key, "cross_workspace_access_forbidden")

    if not workspace.active:
        return _deny_access(resource, key, "workspace_inactive")

    subject_matches_key: Final[bool] = actor_subject_id == key.subject_id
    subject_authorized: Final[bool] = (
        actor_subject_id == resource.owner_subject_id or actor_subject_id in resource.authorized_subjects
    )
    if not subject_matches_key or not subject_authorized:
        return _deny_access(resource, key, "subject_permission_denied")

    resource_sensitivity: Final[int] = SENSITIVITY_ORDER.get(resource.sensitivity_level, 2)
    policy_max_sensitivity: Final[int] = SENSITIVITY_ORDER.get(
        effective_policy.content.max_sensitivity_level,
        2,
    )
    if resource_sensitivity > policy_max_sensitivity:
        return _deny_access(resource, key, "workspace_sensitivity_denied")

    if resource.grant_revoked:
        return _deny_access(resource, key, "resource_grant_revoked")

    if not _passes_key_grant_check(key, resource):
        return _deny_access(resource, key, "resource_key_grant_denied")

    if not _has_resource_scope(key, resource):
        return _deny_access(resource, key, "credential_scope_denied")

    if resource.created_at_epoch >= key.history_access_from_epoch:
        return HistoricalAccessCheckResponse(
            outcome=GovernanceDecisionOutcome.ALLOW,
            allowed=True,
            reason_code="allowed",
            resource_id=resource.resource_id,
            workspace_id=resource.workspace_id,
            key_id=key.key_id,
        )

    migration_inherited: Final[bool] = (
        key.explicit_history_migration
        and key.rotated_from_key_id is not None
        and "history:migrate" in key.allowed_scopes
        and key.inherit_history_from_epoch is not None
        and resource.created_at_epoch >= key.inherit_history_from_epoch
    )
    if migration_inherited:
        return HistoricalAccessCheckResponse(
            outcome=GovernanceDecisionOutcome.ALLOW,
            allowed=True,
            reason_code="allowed_via_explicit_migration",
            resource_id=resource.resource_id,
            workspace_id=resource.workspace_id,
            key_id=key.key_id,
        )

    if key.rotated_from_key_id is not None:
        return _deny_access(resource, key, "unmigrated_rotation_history_denied")
    return _deny_access(resource, key, "pre_creation_history_denied")

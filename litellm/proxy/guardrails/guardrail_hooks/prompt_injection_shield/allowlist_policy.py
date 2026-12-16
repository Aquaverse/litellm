"""Four-dimensional allowlist permission intersection for prompt injection exceptions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.models import (
    AllowlistEvaluationResult,
    CallerAllowlistRequest,
    InjectionAllowlistGrant,
    InjectionRuleCategory,
    InjectionRuleFinding,
    PromptInjectionGovernanceError,
    TenantPromptInjectionPolicy,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_ALLOWLIST_REQUIRED_SCOPE: Final[str] = "security:injection_allowlist"
_OBJECT_TUPLE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def to_object_tuple(raw: object) -> tuple[object, ...]:
    """Validate an untyped list or tuple into a typed tuple of objects."""
    if isinstance(raw, (list, tuple)):
        return _OBJECT_TUPLE_ADAPTER.validate_python(raw)  # pyright: ignore[reportUnknownArgumentType]  # untyped JSON sequence
    return ()


def _to_str_tuple(raw: object) -> tuple[str, ...]:
    return tuple(str(item) for item in to_object_tuple(raw) if item is not None)


def _to_category_tuple(raw: object) -> tuple[InjectionRuleCategory, ...]:
    parsed: Final = list[InjectionRuleCategory]()
    for item in to_object_tuple(raw):
        try:
            parsed.append(InjectionRuleCategory(str(item)))
        except ValueError:
            continue
    return tuple(parsed)


def _read_str_from_mapping(mapping: Mapping[str, object] | None, key: str) -> str | None:
    if mapping is None:
        return None
    raw: Final[object] = mapping.get(key)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _is_protected_pii_or_l4_guardrail(name: str, protected_names: tuple[str, ...]) -> bool:
    normalized: Final[str] = name.strip().lower()
    if normalized in {item.strip().lower() for item in protected_names}:
        return True
    return any(marker in normalized for marker in ("presidio", "pii", "l4_secret"))


def _read_user_api_key_identity(
    user_api_key_dict: UserAPIKeyAuth | None,
) -> tuple[str, str, tuple[str, ...]]:
    if user_api_key_dict is None:
        return ("anonymous", "default", ())
    auth_meta: Final[Mapping[str, object] | None] = as_str_mapping(
        user_api_key_dict.metadata  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # UserAPIKeyAuth.metadata is an untyped legacy dict
    )
    meta_ws: Final[object] = (
        (auth_meta.get("workspace_id") or auth_meta.get("governance_workspace_id")) if auth_meta is not None else None
    )
    meta_scopes: Final[object] = (
        (auth_meta.get("scopes") or auth_meta.get("allowed_scopes")) if auth_meta is not None else None
    )
    subject_id: Final[str] = str(user_api_key_dict.user_id or "anonymous")
    workspace_id: Final[str] = str(meta_ws or user_api_key_dict.team_id or "default")
    return (subject_id, workspace_id, _to_str_tuple(meta_scopes))


def parse_caller_allowlist_from_request(
    request_data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> CallerAllowlistRequest | None:
    """Parse caller identity and any requested prompt-injection allowlist or guardrail override."""
    meta_map: Final[Mapping[str, object] | None] = as_str_mapping(request_data.get("metadata"))
    raw_allowlist: Final[object] = request_data.get("prompt_injection_allowlist") or (
        meta_map.get("prompt_injection_allowlist") if meta_map else None
    )
    opt_out_meta: Final[tuple[str, ...]] = _to_str_tuple(
        meta_map.get("opt_out_global_guardrails") if meta_map else None
    )
    disable_top: Final[tuple[str, ...]] = _to_str_tuple(request_data.get("disable_guardrails"))

    if raw_allowlist is None and not opt_out_meta and not disable_top:
        return None

    allow_map: Final[Mapping[str, object]] = as_str_mapping(raw_allowlist) or {}
    auth_subject, auth_ws, auth_scopes = _read_user_api_key_identity(user_api_key_dict)
    subject_id: Final[str] = (
        _read_str_from_mapping(meta_map, "subject_id")
        or _read_str_from_mapping(allow_map, "subject_id")
        or auth_subject
    )
    workspace_id: Final[str] = (
        _read_str_from_mapping(meta_map, "workspace_id")
        or _read_str_from_mapping(meta_map, "governance_workspace_id")
        or _read_str_from_mapping(allow_map, "workspace_id")
        or auth_ws
    )
    req_scopes: Final[tuple[str, ...]] = _to_str_tuple(
        (meta_map.get("scopes") if meta_map else None) or allow_map.get("scopes")
    )
    merged_scopes: Final[tuple[str, ...]] = req_scopes or auth_scopes
    resource_authorized_raw: Final[object] = meta_map.get("allowlist_resource_authorized", True) if meta_map else True
    attempted_disable: Final[tuple[str, ...]] = (
        *_to_str_tuple(allow_map.get("disable_guardrails")),
        *opt_out_meta,
        *disable_top,
    )
    return CallerAllowlistRequest(
        caller_subject_id=subject_id,
        caller_workspace_id=workspace_id,
        caller_scopes=merged_scopes,
        caller_resource_authorized=bool(resource_authorized_raw),
        requested_rule_ids=_to_str_tuple(allow_map.get("exempt_rule_ids")),
        requested_categories=_to_category_tuple(allow_map.get("exempt_categories")),
        attempted_disable_guardrails=attempted_disable,
    )


def _grant_authorizes_caller(
    grant: InjectionAllowlistGrant,
    caller: CallerAllowlistRequest,
) -> bool:
    if not caller.caller_resource_authorized:
        return False
    if _ALLOWLIST_REQUIRED_SCOPE not in caller.caller_scopes:
        return False
    if grant.authorized_subjects and caller.caller_subject_id not in grant.authorized_subjects:
        return False
    if grant.authorized_workspaces and caller.caller_workspace_id not in grant.authorized_workspaces:
        return False
    if grant.authorized_scopes:
        return any(scope in caller.caller_scopes for scope in grant.authorized_scopes)
    return True


def _collect_grant_exemptions(
    grants: Sequence[InjectionAllowlistGrant],
    caller: CallerAllowlistRequest,
) -> tuple[frozenset[str], frozenset[InjectionRuleCategory]]:
    rule_ids: Final = set[str]()
    categories: Final = set[InjectionRuleCategory]()
    for grant in grants:
        if _grant_authorizes_caller(grant, caller):
            rule_ids.update(grant.exempt_rule_ids)
            categories.update(grant.exempt_categories)
    return (frozenset(rule_ids), frozenset(categories))


def evaluate_allowlist_intersection(
    *,
    policy: TenantPromptInjectionPolicy,
    caller_request: CallerAllowlistRequest | None,
    guardrail_name: str,
) -> AllowlistEvaluationResult:
    """Enforce 4D allowlist intersection and reject tenant or PII/L4 bypass attempts."""
    if caller_request is None:
        return AllowlistEvaluationResult(
            effective_exempt_rule_ids=(),
            effective_exempt_categories=(),
        )

    for guardrail in caller_request.attempted_disable_guardrails:
        if _is_protected_pii_or_l4_guardrail(guardrail, policy.protected_pii_guardrails):
            raise PromptInjectionGovernanceError(
                status_code=403,
                code="allowlist_pii_guardrail_bypass_forbidden",
                guardrail_name=guardrail_name,
                message=(f"Prompt injection allowlist cannot disable or weaken protected guardrail '{guardrail}'."),
            )

    has_allowlist_request: Final[bool] = bool(caller_request.requested_rule_ids or caller_request.requested_categories)
    if (
        has_allowlist_request
        and policy.workspace_id is not None
        and caller_request.caller_workspace_id != policy.workspace_id
    ):
        raise PromptInjectionGovernanceError(
            status_code=403,
            code="unauthorized_allowlist_exception",
            guardrail_name=guardrail_name,
            message="Caller workspace does not match policy workspace for allowlist exceptions.",
        )

    authorized_rules, authorized_categories = _collect_grant_exemptions(
        policy.admin_approved_allowlist_grants,
        caller_request,
    )
    mandatory_rules: Final[frozenset[str]] = frozenset(policy.mandatory_non_exempt_rule_ids)
    mandatory_categories: Final[frozenset[InjectionRuleCategory]] = frozenset(policy.mandatory_non_exempt_categories)

    allowed_non_mandatory_rules: Final[frozenset[str]] = authorized_rules - mandatory_rules
    allowed_non_mandatory_categories: Final[frozenset[InjectionRuleCategory]] = (
        authorized_categories - mandatory_categories
    )

    unauthorized: Final = list[str]()
    for rule_id in caller_request.requested_rule_ids:
        if rule_id not in allowed_non_mandatory_rules:
            unauthorized.append(rule_id)
    for category in caller_request.requested_categories:
        if category not in allowed_non_mandatory_categories:
            unauthorized.append(category.value)

    if unauthorized:
        raise PromptInjectionGovernanceError(
            status_code=403,
            code="unauthorized_allowlist_exception",
            guardrail_name=guardrail_name,
            rule_ids=tuple(unauthorized),
            message=(
                "Caller lacks four-dimensional authorization or requested an exemption "
                "from a mandatory non-overridable security rule."
            ),
        )

    effective_rules: Final[tuple[str, ...]] = tuple(
        sorted(frozenset(caller_request.requested_rule_ids) & allowed_non_mandatory_rules)
    )
    effective_categories: Final[tuple[InjectionRuleCategory, ...]] = tuple(
        sorted(
            frozenset(caller_request.requested_categories) & allowed_non_mandatory_categories,
            key=lambda item: item.value,
        )
    )
    return AllowlistEvaluationResult(
        effective_exempt_rule_ids=effective_rules,
        effective_exempt_categories=effective_categories,
    )


def _grant_covers_finding(
    grant: InjectionAllowlistGrant,
    finding: InjectionRuleFinding,
    caller: CallerAllowlistRequest,
) -> bool:
    if not _grant_authorizes_caller(grant, caller):
        return False
    rule_or_cat_match: Final[bool] = (
        finding.rule_id in grant.exempt_rule_ids or finding.category in grant.exempt_categories
    )
    channel_ok: Final[bool] = (
        not grant.allowed_source_channels or finding.source_channel in grant.allowed_source_channels
    )
    return rule_or_cat_match and channel_ok


def _finding_is_exempt(
    finding: InjectionRuleFinding,
    allowlist_result: AllowlistEvaluationResult,
    grants: Sequence[InjectionAllowlistGrant],
    caller: CallerAllowlistRequest | None,
) -> bool:
    if (
        finding.rule_id not in allowlist_result.effective_exempt_rule_ids
        and finding.category not in allowlist_result.effective_exempt_categories
    ):
        return False
    if caller is None:
        return False
    return any(_grant_covers_finding(grant, finding, caller) for grant in grants)


def filter_findings_with_allowlist(
    *,
    findings: Sequence[InjectionRuleFinding],
    allowlist_result: AllowlistEvaluationResult,
    grants: Sequence[InjectionAllowlistGrant],
    caller_request: CallerAllowlistRequest | None,
) -> tuple[tuple[InjectionRuleFinding, ...], tuple[InjectionRuleFinding, ...]]:
    """Partition findings into (blocking_findings, exempted_findings)."""
    blocking: Final = list[InjectionRuleFinding]()
    exempted: Final = list[InjectionRuleFinding]()
    for finding in findings:
        if _finding_is_exempt(finding, allowlist_result, grants, caller_request):
            exempted.append(finding)
        else:
            blocking.append(finding)
    return (tuple(blocking), tuple(exempted))

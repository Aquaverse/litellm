from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import IntEnum
from types import MappingProxyType
from typing import Final

from fastapi import HTTPException

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded
from litellm.proxy.guardrails.keyword_match import SearchText

from .config import LocalPresidioConfig
from .errors import PolicyRelaxationFailure, TaskFidelityPausedFailure, raise_guardrail_blocked
from .lexicons import IRREVERSIBLE_ENTITY_TYPES
from .models import ReplacementEdit, SpanTuple, TextSegment
from .surrogates import ConversationAnonymizer


class SensitivityLevel(IntEnum):
    L0_PUBLIC = 0
    L1_INTERNAL = 1
    L2_CONFIDENTIAL = 2
    L3_RESTRICTED = 3
    L4_SECRET = 4


class PolicyAction(IntEnum):
    ALLOW_RAW = 0
    PARTIAL_MASK = 1
    PSEUDONYMIZE = 2
    GENERALIZE = 3
    AGGREGATE = 4
    DELETE = 5
    PAUSE = 6


_SECRET_CATEGORIES: Final = IRREVERSIBLE_ENTITY_TYPES | {"EXECUTION_SECRET"}
DEFAULT_ENTITY_LEVELS: Final[Mapping[str, SensitivityLevel]] = MappingProxyType(
    {
        "PUBLIC_ENTITY": SensitivityLevel.L0_PUBLIC,
        "PERSON": SensitivityLevel.L2_CONFIDENTIAL,
        "EMAIL_ADDRESS": SensitivityLevel.L2_CONFIDENTIAL,
        "PHONE_NUMBER": SensitivityLevel.L2_CONFIDENTIAL,
        "WECHAT_ID": SensitivityLevel.L2_CONFIDENTIAL,
        "DE_BIRTHDATE": SensitivityLevel.L2_CONFIDENTIAL,
        "DATE_OF_BIRTH": SensitivityLevel.L2_CONFIDENTIAL,
        "ORGANIZATION": SensitivityLevel.L2_CONFIDENTIAL,
        "NRP": SensitivityLevel.L2_CONFIDENTIAL,
        "IP_ADDRESS": SensitivityLevel.L2_CONFIDENTIAL,
        "MAC_ADDRESS": SensitivityLevel.L2_CONFIDENTIAL,
        "URL": SensitivityLevel.L2_CONFIDENTIAL,
        "STREET_ADDRESS": SensitivityLevel.L3_RESTRICTED,
        "CN_ID_CARD": SensitivityLevel.L3_RESTRICTED,
        "DE_TAX_ID": SensitivityLevel.L3_RESTRICTED,
        "DE_SV_NUMBER": SensitivityLevel.L3_RESTRICTED,
        "US_SSN": SensitivityLevel.L3_RESTRICTED,
        "CREDIT_CARD": SensitivityLevel.L3_RESTRICTED,
        "IBAN_CODE": SensitivityLevel.L3_RESTRICTED,
        "US_PASSPORT": SensitivityLevel.L3_RESTRICTED,
        "US_DRIVER_LICENSE": SensitivityLevel.L3_RESTRICTED,
        "US_BANK_NUMBER": SensitivityLevel.L3_RESTRICTED,
        "MEDICAL_LICENSE": SensitivityLevel.L3_RESTRICTED,
        **dict.fromkeys(_SECRET_CATEGORIES, SensitivityLevel.L4_SECRET),
        "FILENAME": SensitivityLevel.L2_CONFIDENTIAL,
    }
)

_DEFAULT_LEVEL_ACTIONS: Final[Mapping[SensitivityLevel, PolicyAction]] = MappingProxyType(
    {
        SensitivityLevel.L0_PUBLIC: PolicyAction.ALLOW_RAW,
        SensitivityLevel.L1_INTERNAL: PolicyAction.PSEUDONYMIZE,
        SensitivityLevel.L2_CONFIDENTIAL: PolicyAction.PSEUDONYMIZE,
        SensitivityLevel.L3_RESTRICTED: PolicyAction.PSEUDONYMIZE,
        SensitivityLevel.L4_SECRET: PolicyAction.DELETE,
    }
)

_ACTION_NAMES: Final[Mapping[str, PolicyAction]] = MappingProxyType(
    {
        "allow_raw": PolicyAction.ALLOW_RAW,
        "raw": PolicyAction.ALLOW_RAW,
        "partial_mask": PolicyAction.PARTIAL_MASK,
        "mask": PolicyAction.PARTIAL_MASK,
        "pseudonymize": PolicyAction.PSEUDONYMIZE,
        "replace": PolicyAction.PSEUDONYMIZE,
        "generalize": PolicyAction.GENERALIZE,
        "aggregate": PolicyAction.AGGREGATE,
        "delete": PolicyAction.DELETE,
        "remove": PolicyAction.DELETE,
        "minimal_extract": PolicyAction.DELETE,
        "pause": PolicyAction.PAUSE,
        "block": PolicyAction.PAUSE,
    }
)

_LEVEL_NAMES: Final[Mapping[str, SensitivityLevel]] = MappingProxyType(
    {
        "L0": SensitivityLevel.L0_PUBLIC,
        "0": SensitivityLevel.L0_PUBLIC,
        "L1": SensitivityLevel.L1_INTERNAL,
        "1": SensitivityLevel.L1_INTERNAL,
        "L2": SensitivityLevel.L2_CONFIDENTIAL,
        "2": SensitivityLevel.L2_CONFIDENTIAL,
        "L3": SensitivityLevel.L3_RESTRICTED,
        "3": SensitivityLevel.L3_RESTRICTED,
        "L4": SensitivityLevel.L4_SECRET,
        "4": SensitivityLevel.L4_SECRET,
    }
)

_EMPTY_STR_SET: Final[frozenset[str]] = frozenset()
_DEFAULT_GROUP_BY: Final[tuple[str, ...]] = ("sector", "currency")
_DEFAULT_CALC_FIELDS: Final[frozenset[str]] = frozenset({"quantity", "market_value", "amount", "balance"})
_DEFAULT_ID_FIELDS: Final[frozenset[str]] = frozenset({"account", "account_id", "beneficiary", "owner", "holder"})
_CHINESE_CITY_RE: Final = re.compile(r"([\u4e00-\u9fff]{2,6}(?:省|市|自治区|特别行政区))")
_DATE_ISO_RE: Final = re.compile(r"^(\d{4})[-/](\d{1,2})[-/]\d{1,2}$")
_DATE_ZH_RE: Final = re.compile(r"^(\d{4})年(\d{1,2})月\d{1,2}日?$")
_DATE_DE_RE: Final = re.compile(r"^\d{1,2}\.(\d{1,2})\.(\d{4})$")
_AMOUNT_RE: Final = re.compile(r"^\s*([A-Z]{0,3}[$¥€£]?)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*$")


@dataclass(frozen=True, slots=True)
class CustomCategoryRule:
    category: str
    level: SensitivityLevel
    keywords: tuple[str, ...]
    field_patterns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScopedActionRule:
    category: str
    level: SensitivityLevel | None
    action: PolicyAction
    purpose: str = ""
    field_pattern: str = ""
    modality: str = ""
    allowed_recipients: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class RawExceptionGrant:
    categories: frozenset[str]
    field_pattern: str
    purposes: frozenset[str]
    authorized_recipients: frozenset[str]
    permitted_action: PolicyAction = PolicyAction.ALLOW_RAW


@dataclass(frozen=True, slots=True)
class TierPolicySpec:
    version: str
    level_actions: Mapping[SensitivityLevel, PolicyAction]
    scoped_rules: tuple[ScopedActionRule, ...]
    custom_categories: tuple[CustomCategoryRule, ...]
    context_upgrade_keywords: tuple[str, ...]
    forbidden_recipients: frozenset[str]
    local_only: bool | None
    no_retention: bool | None
    allow_ui_restore: bool | None
    allow_tool_restore: bool | None
    raw_exceptions: tuple[RawExceptionGrant, ...]
    group_by_fields: tuple[str, ...]
    required_calculation_fields: frozenset[str]
    identifier_fields: frozenset[str]
    min_aggregation_group_size: int | None
    confirm_risk_bypass: bool = False


@dataclass(frozen=True, slots=True)
class EffectiveRequestPolicy:
    enabled: bool
    policy_version: str
    tenant: TierPolicySpec
    app: TierPolicySpec | None
    request: TierPolicySpec | None
    purpose: str
    recipient_id: str
    allow_ui_restore: bool
    allow_tool_restore: bool
    local_only: bool
    no_retention: bool
    min_aggregation_group_size: int
    group_by_fields: tuple[str, ...]
    required_calculation_fields: frozenset[str]
    identifier_fields: frozenset[str]


def _parse_action(value: object, default: PolicyAction) -> PolicyAction:
    if isinstance(value, PolicyAction):
        return value
    if isinstance(value, str):
        key: Final = value.strip().lower()
        if key in _ACTION_NAMES:
            return _ACTION_NAMES[key]
    return default


def _parse_level(value: object, default: SensitivityLevel) -> SensitivityLevel:
    if isinstance(value, SensitivityLevel):
        return value
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 4:
        return SensitivityLevel(value)
    if isinstance(value, str):
        key: Final = value.strip().upper()
        if key in _LEVEL_NAMES:
            return _LEVEL_NAMES[key]
    return default


def _str_tuple(raw: object, *, lower: bool = False, upper: bool = False) -> tuple[str, ...]:
    items: Final = (
        [p.strip() for p in raw.split(",") if p.strip()]
        if isinstance(raw, str)
        else [str(item).strip() for item in object_items(raw) if str(item).strip()]
    )
    if lower:
        return tuple(item.lower() for item in items)
    if upper:
        return tuple(item.upper() for item in items)
    return tuple(items)


def _opt_bool(mapping: Mapping[str, object], key: str) -> bool | None:
    if key not in mapping or mapping.get(key) is None:
        return None
    raw: Final = mapping.get(key)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered: Final = raw.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def _parse_level_actions(raw: object) -> Mapping[SensitivityLevel, PolicyAction]:
    raw_map: Final = as_str_mapping(raw)
    if raw_map is None:
        return MappingProxyType({})
    parsed: Final[dict[SensitivityLevel, PolicyAction]] = {}  # mutable-ok: builds immutable level map
    for k, v in raw_map.items():
        lvl = _parse_level(k, SensitivityLevel.L2_CONFIDENTIAL)
        act = _parse_action(v, PolicyAction.PSEUDONYMIZE)
        parsed[lvl] = act
    return MappingProxyType(parsed)


def _parse_scoped_rules(raw: object) -> tuple[ScopedActionRule, ...]:
    out: Final[list[ScopedActionRule]] = []  # mutable-ok: collects scoped action rules
    for entry in object_items(raw):
        entry_map = as_str_mapping(entry)
        if entry_map is None:
            continue
        raw_lvl = entry_map.get("level")
        parsed_lvl = _parse_level(raw_lvl, SensitivityLevel.L2_CONFIDENTIAL) if raw_lvl is not None else None
        out.append(
            ScopedActionRule(
                category=str(entry_map.get("category") or "").strip().upper(),
                level=parsed_lvl,
                action=_parse_action(entry_map.get("action"), PolicyAction.PSEUDONYMIZE),
                purpose=str(entry_map.get("purpose") or "").strip().lower(),
                field_pattern=str(entry_map.get("field_pattern") or "").strip(),
                modality=str(entry_map.get("modality") or "").strip().lower(),
                allowed_recipients=frozenset(_str_tuple(entry_map.get("allowed_recipients"), lower=True)),
            )
        )
    return tuple(out)


def _parse_custom_categories(raw: object) -> tuple[CustomCategoryRule, ...]:
    out: Final[list[CustomCategoryRule]] = []  # mutable-ok: collects custom categories
    for entry in object_items(raw):
        entry_map = as_str_mapping(entry)
        if entry_map is None:
            continue
        category = str(entry_map.get("category") or "").strip().upper()
        if not category:
            continue
        out.append(
            CustomCategoryRule(
                category=category,
                level=_parse_level(entry_map.get("level"), SensitivityLevel.L3_RESTRICTED),
                keywords=_str_tuple(entry_map.get("keywords")),
                field_patterns=_str_tuple(entry_map.get("field_patterns")),
            )
        )
    return tuple(out)


def _parse_raw_exceptions(raw: object) -> tuple[RawExceptionGrant, ...]:
    out: Final[list[RawExceptionGrant]] = []  # mutable-ok: collects explicit exception grants
    for entry in object_items(raw):
        entry_map = as_str_mapping(entry)
        if entry_map is None:
            continue
        out.append(
            RawExceptionGrant(
                categories=frozenset(_str_tuple(entry_map.get("categories"), upper=True)),
                field_pattern=str(entry_map.get("field_pattern") or "").strip(),
                purposes=frozenset(_str_tuple(entry_map.get("purposes"), lower=True)),
                authorized_recipients=frozenset(_str_tuple(entry_map.get("authorized_recipients"), lower=True)),
                permitted_action=_parse_action(entry_map.get("permitted_action"), PolicyAction.ALLOW_RAW),
            )
        )
    return tuple(out)


def _coerce_raw_policy_mapping(raw: object) -> Mapping[str, object] | None:
    if isinstance(raw, str) and raw.strip():
        try:
            decoded: Final = json_loaded(raw)
        except ValueError:
            return None
        return as_str_mapping(decoded)
    return as_str_mapping(raw)


def parse_tier_policy(raw: object, *, default_version: str = "tier-v1") -> TierPolicySpec | None:
    mapping: Final = _coerce_raw_policy_mapping(raw)
    if mapping is None:
        return None
    raw_min: Final = mapping.get("min_aggregation_group_size")
    min_grp: Final = (
        int(raw_min) if isinstance(raw_min, int) and not isinstance(raw_min, bool) and raw_min >= 1 else None
    )
    raw_cat_actions: Final = as_str_mapping(mapping.get("category_actions"))
    base_rules: Final = list(_parse_scoped_rules(mapping.get("rules")))
    if raw_cat_actions is not None:
        for cat_name, raw_act in raw_cat_actions.items():
            base_rules.append(
                ScopedActionRule(
                    category=cat_name.strip().upper(),
                    level=None,
                    action=_parse_action(raw_act, PolicyAction.PSEUDONYMIZE),
                )
            )
    return TierPolicySpec(
        version=str(mapping.get("version") or default_version),
        level_actions=_parse_level_actions(mapping.get("level_actions")),
        scoped_rules=tuple(base_rules),
        custom_categories=_parse_custom_categories(mapping.get("custom_categories")),
        context_upgrade_keywords=_str_tuple(mapping.get("context_upgrade_keywords"), lower=True),
        forbidden_recipients=frozenset(_str_tuple(mapping.get("forbidden_recipients"), lower=True)),
        local_only=_opt_bool(mapping, "local_only"),
        no_retention=_opt_bool(mapping, "no_retention"),
        allow_ui_restore=_opt_bool(mapping, "allow_ui_restore"),
        allow_tool_restore=_opt_bool(mapping, "allow_tool_restore"),
        raw_exceptions=_parse_raw_exceptions(mapping.get("raw_exceptions")),
        group_by_fields=_str_tuple(mapping.get("group_by_fields"), lower=True),
        required_calculation_fields=frozenset(_str_tuple(mapping.get("required_calculation_fields"), lower=True)),
        identifier_fields=frozenset(_str_tuple(mapping.get("identifier_fields"), lower=True)),
        min_aggregation_group_size=min_grp,
        confirm_risk_bypass=bool(mapping.get("confirm_risk_bypass") is True),
    )


def _rule_matches(
    rule: ScopedActionRule,
    *,
    category: str,
    level: SensitivityLevel,
    purpose: str,
    field_path: str,
    modality: str,
    recipient_id: str,
) -> bool:
    if rule.category and rule.category not in {category, "*"}:
        return False
    if rule.level is not None and rule.level != level:
        return False
    if rule.purpose and rule.purpose != purpose:
        return False
    if rule.modality and rule.modality != modality:
        return False
    if rule.field_pattern and rule.field_pattern not in field_path:
        return False
    return not (rule.allowed_recipients and recipient_id and recipient_id not in rule.allowed_recipients)


def _grant_authorizes(
    grants: Sequence[RawExceptionGrant],
    *,
    category: str,
    field_path: str,
    purpose: str,
    recipient_id: str,
    requested_action: PolicyAction,
) -> bool:
    for grant in grants:
        if grant.categories and category not in grant.categories:
            continue
        if grant.field_pattern and grant.field_pattern not in field_path:
            continue
        if grant.purposes and purpose not in grant.purposes:
            continue
        if not grant.authorized_recipients or recipient_id not in grant.authorized_recipients:
            continue
        if grant.permitted_action <= requested_action:
            return True
    return False


def _validate_rule_and_recipient_invariants(
    spec: TierPolicySpec,
    *,
    tenant: TierPolicySpec,
    purpose: str,
    recipient_id: str,
    policy_version: str,
) -> None:
    for rule in spec.scoped_rules:
        if (rule.category in _SECRET_CATEGORIES or rule.level == SensitivityLevel.L4_SECRET) and (
            rule.action < PolicyAction.DELETE
        ):
            raise_guardrail_blocked(
                PolicyRelaxationFailure(
                    "L4 execution secret rule cannot be relaxed below delete",
                    field_path=rule.field_pattern,
                    policy_version=policy_version,
                )
            )
        if rule.allowed_recipients and recipient_id and recipient_id not in rule.allowed_recipients:
            raise_guardrail_blocked(
                PolicyRelaxationFailure(
                    f"Recipient '{recipient_id}' is not authorized by scoped rule for '{rule.category or '*'}'",
                    field_path=rule.field_pattern,
                    policy_version=policy_version,
                )
            )
        eff_lvl = rule.level or DEFAULT_ENTITY_LEVELS.get(rule.category, SensitivityLevel.L2_CONFIDENTIAL)
        base_act = _tier_action_for(
            tenant,
            category=rule.category,
            level=eff_lvl,
            purpose=purpose,
            field_path=rule.field_pattern,
            modality=rule.modality,
            recipient_id=recipient_id,
        )
        if (
            base_act is not None
            and rule.action < base_act
            and not _grant_authorizes(
                tenant.raw_exceptions,
                category=rule.category or "*",
                field_path=rule.field_pattern,
                purpose=purpose,
                recipient_id=recipient_id,
                requested_action=rule.action,
            )
        ):
            raise_guardrail_blocked(
                PolicyRelaxationFailure(
                    f"Attempted unauthorized relaxation on '{rule.category or eff_lvl.name}'",
                    field_path=rule.field_pattern,
                    policy_version=policy_version,
                )
            )


def _validate_tier_invariants(
    spec: TierPolicySpec,
    *,
    tenant: TierPolicySpec,
    purpose: str,
    recipient_id: str,
    policy_version: str,
) -> None:
    if spec.confirm_risk_bypass:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                "Personal risk confirmation cannot bypass L4 isolation or forbidden destinations",
                policy_version=policy_version,
            )
        )
    l4_act: Final = spec.level_actions.get(SensitivityLevel.L4_SECRET)
    if l4_act is not None and l4_act < PolicyAction.DELETE:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                "L4 execution secret action cannot be relaxed below delete",
                policy_version=policy_version,
            )
        )
    if tenant.local_only is True and spec.local_only is False:
        raise_guardrail_blocked(
            PolicyRelaxationFailure("Cannot disable tenant LocalOnly baseline", policy_version=policy_version)
        )
    if tenant.no_retention is True and spec.no_retention is False:
        raise_guardrail_blocked(
            PolicyRelaxationFailure("Cannot disable tenant NoRetention baseline", policy_version=policy_version)
        )
    if tenant.allow_ui_restore is False and spec.allow_ui_restore is True:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                "Cannot re-enable UI restoration blocked by tenant baseline", policy_version=policy_version
            )
        )
    if tenant.allow_tool_restore is False and spec.allow_tool_restore is True:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                "Cannot re-enable tool restoration blocked by tenant baseline", policy_version=policy_version
            )
        )
    for lvl, req_act in spec.level_actions.items():
        base_act = tenant.level_actions.get(lvl)
        if (
            base_act is not None
            and req_act < base_act
            and not _grant_authorizes(
                tenant.raw_exceptions,
                category="*",
                field_path="",
                purpose=purpose,
                recipient_id=recipient_id,
                requested_action=req_act,
            )
        ):
            raise_guardrail_blocked(
                PolicyRelaxationFailure(
                    f"Attempted unauthorized relaxation of {lvl.name} from {base_act.name} to {req_act.name}",
                    policy_version=policy_version,
                )
            )
    _validate_rule_and_recipient_invariants(
        spec,
        tenant=tenant,
        purpose=purpose,
        recipient_id=recipient_id,
        policy_version=policy_version,
    )


def _tier_action_for(
    spec: TierPolicySpec | None,
    *,
    category: str,
    level: SensitivityLevel,
    purpose: str,
    field_path: str,
    modality: str,
    recipient_id: str,
) -> PolicyAction | None:
    if spec is None:
        return None
    matched: PolicyAction | None = spec.level_actions.get(level)  # rebind-ok: keeps strictest matching rule action
    for rule in spec.scoped_rules:
        if _rule_matches(
            rule,
            category=category,
            level=level,
            purpose=purpose,
            field_path=field_path,
            modality=modality,
            recipient_id=recipient_id,
        ):
            matched = rule.action if matched is None else max(matched, rule.action)
    return matched


def _compute_policy_version(config: LocalPresidioConfig, tiers: Sequence[TierPolicySpec | None]) -> str:
    versions: Final[list[str]] = [config.policy_version]  # mutable-ok: builds deterministic policy version tag
    digest: Final = hashlib.sha256()
    digest.update(config.policy_version.encode("utf-8"))
    for spec in tiers:
        if spec is None:
            continue
        versions.append(spec.version)
        digest.update(spec.version.encode("utf-8"))
    if len(versions) == 1:
        return config.policy_version
    return f"{config.policy_version}:{digest.hexdigest()[:12]}"


def tool_restore_authorized(
    metadata: Mapping[str, object] | None, config: LocalPresidioConfig, policy: EffectiveRequestPolicy
) -> bool:
    """A request can opt out of tool restoration, never grant permission over a policy denial."""
    value: Final = (metadata or {}).get(config.tool_restore_metadata_key, True)
    return policy.allow_tool_restore and (
        value is True or (isinstance(value, str) and value.strip().lower() in {"true", "1", "yes"})
    )


def evaluate_policy_intersection(
    data: Mapping[str, object] | None,
    config: LocalPresidioConfig,
    *,
    recipient_id: str = "",
) -> EffectiveRequestPolicy:
    meta: Final = as_str_mapping(data.get("metadata")) if data is not None else None
    req_meta: Final = as_str_mapping(meta.get("requester_metadata")) if meta is not None else None
    purpose: Final = (
        str(
            (data.get("purpose") if data is not None else None)
            or (meta.get("purpose") if meta is not None else None)
            or (req_meta.get("purpose") if req_meta is not None else None)
            or ""
        )
        .strip()
        .lower()
    )
    eff_recipient: Final = (
        recipient_id
        or str(
            (meta.get("recipient") if meta is not None else None)
            or (meta.get("target_endpoint") if meta is not None else None)
            or (data.get("recipient") if data is not None else None)
            or ""
        )
        .strip()
        .lower()
    )

    config_tenant: Final = parse_tier_policy(config.tenant_policy_json, default_version="tenant-config")
    meta_tenant: Final = parse_tier_policy(
        meta.get("tenant_privacy_policy") if meta is not None else None, default_version="tenant-meta"
    )
    tenant: Final = (
        meta_tenant
        or config_tenant
        or TierPolicySpec(
            version="tenant-default",
            level_actions=_DEFAULT_LEVEL_ACTIONS,
            scoped_rules=(),
            custom_categories=(),
            context_upgrade_keywords=(),
            forbidden_recipients=frozenset(),
            local_only=None,
            no_retention=None,
            allow_ui_restore=None,
            allow_tool_restore=None,
            raw_exceptions=(),
            group_by_fields=(),
            required_calculation_fields=frozenset(),
            identifier_fields=frozenset(),
            min_aggregation_group_size=None,
        )
    )
    app_spec: Final = parse_tier_policy(
        meta.get("app_privacy_policy") if meta is not None else None, default_version="app-v1"
    )
    req_raw: Final = (
        (meta.get("request_privacy_policy") if meta is not None else None)
        or (meta.get("privacy_policy") if meta is not None else None)
        or (data.get("privacy_policy") if data is not None else None)
    )
    req_spec: Final = parse_tier_policy(req_raw, default_version="req-v1")

    enabled: Final = any(x is not None for x in (config_tenant, meta_tenant, app_spec, req_spec))
    policy_version: Final = _compute_policy_version(config, (tenant, app_spec, req_spec))

    if eff_recipient and eff_recipient in tenant.forbidden_recipients:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                f"Recipient '{eff_recipient}' is forbidden by tenant baseline",
                policy_version=policy_version,
            )
        )
    if tenant.confirm_risk_bypass:
        raise_guardrail_blocked(
            PolicyRelaxationFailure(
                "Personal confirmation bypass flags are prohibited",
                policy_version=policy_version,
            )
        )
    for lower_tier in (app_spec, req_spec):
        if lower_tier is not None:
            _validate_tier_invariants(
                lower_tier,
                tenant=tenant,
                purpose=purpose,
                recipient_id=eff_recipient,
                policy_version=policy_version,
            )

    allow_ui: Final = (
        config.allow_ui_restore
        and (tenant.allow_ui_restore is not False)
        and (app_spec is None or app_spec.allow_ui_restore is not False)
        and (req_spec is None or req_spec.allow_ui_restore is not False)
    )
    allow_tool: Final = (
        config.allow_tool_restore
        and (tenant.allow_tool_restore is not False)
        and (app_spec is None or app_spec.allow_tool_restore is not False)
        and (req_spec is None or req_spec.allow_tool_restore is not False)
    )
    local_only: Final = bool(
        config.local_only
        or tenant.local_only
        or (app_spec is not None and app_spec.local_only)
        or (req_spec is not None and req_spec.local_only)
    )
    no_retention: Final = bool(
        config.default_no_retention
        or tenant.no_retention
        or (app_spec is not None and app_spec.no_retention)
        or (req_spec is not None and req_spec.no_retention)
    )
    min_grp: Final = max(
        x
        for x in (
            config.min_aggregation_group_size,
            tenant.min_aggregation_group_size or 1,
            (app_spec.min_aggregation_group_size or 1) if app_spec else 1,
            (req_spec.min_aggregation_group_size or 1) if req_spec else 1,
        )
    )
    group_by: Final = (
        (req_spec.group_by_fields if req_spec and req_spec.group_by_fields else ())
        or (app_spec.group_by_fields if app_spec and app_spec.group_by_fields else ())
        or tenant.group_by_fields
        or _DEFAULT_GROUP_BY
    )
    calc_fields: Final[frozenset[str]] = (
        _DEFAULT_CALC_FIELDS
        | tenant.required_calculation_fields
        | (app_spec.required_calculation_fields if app_spec else _EMPTY_STR_SET)
        | (req_spec.required_calculation_fields if req_spec else _EMPTY_STR_SET)
    )
    id_fields: Final[frozenset[str]] = (
        _DEFAULT_ID_FIELDS
        | tenant.identifier_fields
        | (app_spec.identifier_fields if app_spec else _EMPTY_STR_SET)
        | (req_spec.identifier_fields if req_spec else _EMPTY_STR_SET)
    )
    return EffectiveRequestPolicy(
        enabled=enabled,
        policy_version=policy_version,
        tenant=tenant,
        app=app_spec,
        request=req_spec,
        purpose=purpose,
        recipient_id=eff_recipient,
        allow_ui_restore=allow_ui,
        allow_tool_restore=allow_tool,
        local_only=local_only,
        no_retention=no_retention,
        min_aggregation_group_size=min_grp,
        group_by_fields=group_by,
        required_calculation_fields=calc_fields,
        identifier_fields=id_fields,
    )


def resolve_effective_action(
    policy: EffectiveRequestPolicy,
    *,
    category: str,
    field_path: str,
    modality: str = "text",
    text_context: str = "",
) -> PolicyAction:
    norm_cat: Final = category.strip().upper()
    if norm_cat in _SECRET_CATEGORIES:
        return PolicyAction.DELETE
    base_lvl = DEFAULT_ENTITY_LEVELS.get(norm_cat, SensitivityLevel.L2_CONFIDENTIAL)  # rebind-ok: tier/context upgrades
    for tier in (policy.tenant, policy.app, policy.request):
        if tier is None:
            continue
        for rule in tier.custom_categories:
            if rule.category == norm_cat and rule.level > base_lvl:
                base_lvl = rule.level
        if tier.context_upgrade_keywords and text_context:
            lowered_ctx = text_context.lower()
            if any(kw in lowered_ctx for kw in tier.context_upgrade_keywords):
                base_lvl = max(base_lvl, SensitivityLevel.L3_RESTRICTED)

    actions: Final[list[PolicyAction]] = []  # mutable-ok: collects effective action per tier
    for tier in (policy.tenant, policy.app, policy.request):
        act = _tier_action_for(
            tier,
            category=norm_cat,
            level=base_lvl,
            purpose=policy.purpose,
            field_path=field_path,
            modality=modality,
            recipient_id=policy.recipient_id,
        )
        if act is not None:
            actions.append(act)
    if not actions:
        return PolicyAction.ALLOW_RAW if base_lvl == SensitivityLevel.L0_PUBLIC else PolicyAction.PSEUDONYMIZE
    if policy.recipient_id and _grant_authorizes(
        policy.tenant.raw_exceptions,
        category=norm_cat,
        field_path=field_path,
        purpose=policy.purpose,
        recipient_id=policy.recipient_id,
        requested_action=min(actions),
    ):
        req_only: Final = _tier_action_for(
            policy.request or policy.app,
            category=norm_cat,
            level=base_lvl,
            purpose=policy.purpose,
            field_path=field_path,
            modality=modality,
            recipient_id=policy.recipient_id,
        )
        if req_only is not None:
            return req_only
    return max(actions)


def policy_defines_explicit_action(policy: EffectiveRequestPolicy, category: str) -> bool:
    if not policy.enabled:
        return False
    norm_cat: Final = category.strip().upper()
    if norm_cat in _SECRET_CATEGORIES:
        return True
    base_lvl: Final = DEFAULT_ENTITY_LEVELS.get(norm_cat, SensitivityLevel.L2_CONFIDENTIAL)
    for tier in (policy.tenant, policy.app, policy.request):
        if tier is None:
            continue
        if any(rule.category == norm_cat for rule in tier.custom_categories):
            return True
        levels: Final[tuple[SensitivityLevel, ...]] = (
            (base_lvl, SensitivityLevel.L3_RESTRICTED) if tier.context_upgrade_keywords else (base_lvl,)
        )
        is_default_tenant: Final = (
            tier is policy.tenant and tier.version == "tenant-default" and tier.level_actions is _DEFAULT_LEVEL_ACTIONS
        )
        if not is_default_tenant and any(lvl in tier.level_actions for lvl in levels):
            return True
        for rule in tier.scoped_rules:
            cat_ok = not rule.category or rule.category in {norm_cat, "*"}
            lvl_ok = rule.level is None or rule.level in levels
            if cat_ok and lvl_ok:
                return True
    return False


def detect_custom_category_spans(
    text: str,
    policy: EffectiveRequestPolicy,
) -> tuple[SpanTuple, ...]:
    if not policy.enabled:
        return ()

    def spans() -> Iterator[SpanTuple]:
        search: Final = SearchText.from_text(text)
        for tier in (policy.tenant, policy.app, policy.request):
            if tier is not None:
                for rule in tier.custom_categories:
                    for kw in rule.keywords:
                        for start, end in search.matches(kw):
                            yield start, end, rule.category, 0.95

    return tuple(spans())


def _policy_spans(seg: TextSegment, policy: EffectiveRequestPolicy) -> tuple[tuple[int, int, str, PolicyAction], ...]:
    merged: Final[list[tuple[int, int, str, PolicyAction]]] = []  # mutable-ok: coalesce intersecting source intervals
    for start, end, category, _ in sorted(seg.spans, key=lambda span: (span[0], -span[1])):
        action = resolve_effective_action(policy, category=category, field_path=seg.field_path, text_context=seg.text)
        if action == PolicyAction.PAUSE:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    f"Policy paused transmission of '{category}'",
                    field_path=seg.field_path,
                    policy_version=policy.policy_version,
                )
            )
        if merged and merged[-1][1] > start:
            left, right, prior, old = merged[-1]
            strictest = max(old, action)
            if end > right and prior != category and strictest != PolicyAction.ALLOW_RAW:
                merged[-1] = (left, end, prior, PolicyAction.DELETE)
            else:
                merged[-1] = (left, max(right, end), category if action > old else prior, strictest)
        else:
            merged.append((start, end, category, action))
    return tuple(merged)


def _partial_mask_value(raw: str) -> str:
    if "@" in raw and "." in raw.split("@", 1)[1]:
        local, domain = raw.split("@", 1)
        head: Final = local[:1] if local else ""
        return f"{head}***@{domain}"
    cleaned: Final = raw.strip()
    if len(cleaned) <= 4:
        return "*" * max(len(cleaned), 2)
    keep: Final = 4 if len(cleaned) >= 8 else 2
    return ("*" * max(4, len(cleaned) - keep)) + cleaned[-keep:]


def _generalize_value(raw: str, entity_type: str) -> str:
    stripped: Final = raw.strip()
    if entity_type in {"DE_BIRTHDATE", "DATE_OF_BIRTH", "DATE"}:
        iso_m: Final = _DATE_ISO_RE.match(stripped) or _DATE_ZH_RE.match(stripped)
        if iso_m:
            iso_q: Final = ((int(iso_m.group(2)) - 1) // 3) + 1
            return f"{iso_m.group(1)}-Q{iso_q}"
        de_m: Final = _DATE_DE_RE.match(stripped)
        if de_m:
            de_q: Final = ((int(de_m.group(1)) - 1) // 3) + 1
            return f"{de_m.group(2)}-Q{de_q}"
    if entity_type == "STREET_ADDRESS":
        cn_m: Final = _CHINESE_CITY_RE.search(stripped)
        if cn_m:
            return f"{cn_m.group(1)} [GENERALIZED]"
        return "[REGION]"
    amt_m: Final = _AMOUNT_RE.match(stripped)
    if amt_m:
        prefix: Final = amt_m.group(1)
        num: Final = float(amt_m.group(2).replace(",", ""))
        if num >= 100000:
            return f"{prefix}[100k+]"
        if num >= 10000:
            return f"{prefix}[10k-100k]"
        return f"{prefix}[<10k]"
    return f"[GENERALIZED:{entity_type}]"


def apply_segment_with_policy(
    seg: TextSegment,
    *,
    anonymizer: ConversationAnonymizer,
    policy: EffectiveRequestPolicy,
    edits: list[ReplacementEdit] | None = None,  # mutable-ok: pixel edits follow the same policy decisions
) -> tuple[str, tuple[str, ...]]:
    ordered: Final = _policy_spans(seg, policy)
    cursor = 0  # rebind-ok: scans original text left-to-right
    pieces: Final[list[str]] = []  # mutable-ok: assembles transformed segment text
    actions_used: Final[list[str]] = []  # mutable-ok: records non-raw policy actions
    for start, end, entity_type, action in ordered:
        if start < cursor or start >= end:
            continue
        pieces.append(seg.text[cursor:start])
        raw_val = seg.text[start:end]
        if action == PolicyAction.ALLOW_RAW:
            pieces.append(raw_val)
            actions_used.append(f"allow_raw:{entity_type}")
        elif action == PolicyAction.PARTIAL_MASK:
            pieces.append(_partial_mask_value(raw_val))
            actions_used.append(f"partial_mask:{entity_type}")
        elif action == PolicyAction.GENERALIZE:
            pieces.append(_generalize_value(raw_val, entity_type))
            actions_used.append(f"generalize:{entity_type}")
        elif action == PolicyAction.DELETE:
            pieces.append(f"[REMOVED:{entity_type}]")
            actions_used.append(f"delete:{entity_type}")
        else:
            rep = anonymizer.replace(raw_val, ((0, len(raw_val), entity_type, 1.0),))
            pieces.append(rep)
            actions_used.append(f"pseudonymize:{entity_type}")
        if edits is not None and action != PolicyAction.ALLOW_RAW:
            if action == PolicyAction.AGGREGATE or pieces[-1] == raw_val:
                raise HTTPException(422, "unsupported_attachment_action")
            edits.append((start, end, pieces[-1]))
        cursor = end
    pieces.append(seg.text[cursor:])
    return "".join(pieces), tuple(dict.fromkeys(actions_used))


def _is_number_scalar(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _sum_decimal(acc: Decimal, raw: object) -> Decimal:
    try:
        return acc + Decimal(str(raw))
    except InvalidOperation:
        return acc


def _aggregate_record_list(
    records: Sequence[Mapping[str, object]],
    *,
    policy: EffectiveRequestPolicy,
    field_path: str,
) -> tuple[dict[str, object], ...]:  # mutable-ok: Serialized JSON objects for payload array
    buckets: Final[dict[tuple[tuple[str, str], ...], list[Mapping[str, object]]]] = {}  # mutable-ok: bucket map
    for row in records:
        key = tuple((gf, str(row.get(gf) or "")) for gf in policy.group_by_fields)
        buckets.setdefault(key, []).append(row)

    aggregated: Final[list[dict[str, object]]] = []  # mutable-ok: builds aggregated summary rows
    for key, rows in buckets.items():
        distinct_ids: set[str] = set()  # mutable-ok: counts distinct entities per bucket
        for idx, row in enumerate(rows):
            ident = next(
                (str(row.get(id_k)).strip() for id_k in sorted(policy.identifier_fields) if row.get(id_k)),
                f"row-{idx}",
            )
            distinct_ids.add(ident)
        if len(distinct_ids) < policy.min_aggregation_group_size:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    f"Aggregation bucket size {len(distinct_ids)} below minimum {policy.min_aggregation_group_size}",
                    field_path=field_path,
                    policy_version=policy.policy_version,
                )
            )
        out_row: dict[str, object] = {k: v for k, v in key}  # mutable-ok: aggregated row dict
        out_row["record_count"] = len(rows)
        for calc_field in sorted(policy.required_calculation_fields):
            vals = [row[calc_field] for row in rows if calc_field in row and _is_number_scalar(row[calc_field])]
            if not vals:
                continue
            total = Decimal("0")
            for num in vals:
                total = _sum_decimal(total, num)
            out_row[calc_field] = int(total) if total == total.to_integral_value() else float(total)
        aggregated.append(out_row)
    return tuple(aggregated)


def _pseudonymize_record_list(
    records: Sequence[Mapping[str, object]],
    *,
    policy: EffectiveRequestPolicy,
    anonymizer: ConversationAnonymizer,
    field_path: str,
) -> tuple[dict[str, object], ...]:  # mutable-ok: Serialized JSON objects for payload array
    out: Final[list[dict[str, object]]] = []  # mutable-ok: builds sanitized detail records
    for row in records:
        copied: dict[str, object] = {}  # mutable-ok: cloned row
        for key, val in row.items():
            lowered_k = key.lower()
            if lowered_k in policy.required_calculation_fields and _is_number_scalar(val):
                copied[key] = val
                continue
            if lowered_k in policy.identifier_fields and isinstance(val, str) and val.strip():
                ent_act = resolve_effective_action(policy, category="PERSON", field_path=f"{field_path}.{key}")
                if ent_act == PolicyAction.PAUSE:
                    raise_guardrail_blocked(
                        TaskFidelityPausedFailure(
                            "Identifier field blocked by tiered policy",
                            field_path=f"{field_path}.{key}",
                            policy_version=policy.policy_version,
                        )
                    )
                if ent_act == PolicyAction.DELETE:
                    copied[key] = "[REMOVED:IDENTIFIER]"
                elif ent_act == PolicyAction.PARTIAL_MASK:
                    copied[key] = _partial_mask_value(val)
                elif ent_act == PolicyAction.ALLOW_RAW:
                    copied[key] = val
                else:
                    anonymizer.register(val, ((0, len(val), "PERSON", 0.95),), "en")
                    copied[key] = anonymizer.replace(val, ((0, len(val), "PERSON", 0.95),))
            else:
                copied[key] = val
        out.append(copied)
    return tuple(out)


def prepare_structured_records_if_aggregated(
    data: dict[str, object],  # mutable-ok: collapses L3 records into aggregates before text extraction
    *,
    policy: EffectiveRequestPolicy,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    if not policy.enabled:
        return False, (), ()
    extra_body: Final = data.get("extra_body")
    meta: Final = data.get("metadata")
    targets: Final[list[tuple[dict[str, object], str, str]]] = []  # mutable-ok: locates record containers
    for key in ("records", "positions", "holdings"):
        if is_str_keyed_dict(extra_body) and as_object_list(extra_body.get(key)) is not None:
            targets.append((extra_body, key, f"extra_body.{key}"))
        if is_str_keyed_dict(meta) and as_object_list(meta.get(key)) is not None:
            targets.append((meta, key, f"metadata.{key}"))
    if not targets:
        return False, (), ()

    actions_taken: Final[list[str]] = []  # mutable-ok: records pre-extract structured actions
    touched_paths: Final[list[str]] = []  # mutable-ok: records touched structured field paths
    aggregated_any = False  # rebind-ok: tracks whether any structured container was aggregated
    for container, key, fpath in targets:
        raw_items = as_object_list(container.get(key))
        if raw_items is None:
            continue
        rows = tuple(m for item in raw_items if (m := as_str_mapping(item)) is not None)
        if not rows:
            continue
        rec_action = resolve_effective_action(policy, category="HOLDINGS", field_path=fpath)
        if rec_action == PolicyAction.PAUSE:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    "Structured records transmission paused by policy",
                    field_path=fpath,
                    policy_version=policy.policy_version,
                )
            )
        if rec_action == PolicyAction.DELETE:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    "Deleting required structured calculation fields distorts task fidelity",
                    field_path=fpath,
                    policy_version=policy.policy_version,
                )
            )
        if rec_action == PolicyAction.AGGREGATE:
            container[key] = list(_aggregate_record_list(rows, policy=policy, field_path=fpath))
            actions_taken.append("aggregate:HOLDINGS")
            touched_paths.append(fpath)
            aggregated_any = True
    return aggregated_any, tuple(actions_taken), tuple(touched_paths)


def process_structured_records_in_payload(
    data: dict[str, object],  # mutable-ok: transforms structured records arrays in place
    *,
    policy: EffectiveRequestPolicy,
    anonymizer: ConversationAnonymizer,
    skip_aggregate: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not policy.enabled:
        return (), ()
    extra_body: Final = data.get("extra_body")
    meta: Final = data.get("metadata")
    targets: Final[list[tuple[dict[str, object], str, str]]] = []  # mutable-ok: locates record containers
    for key in ("records", "positions", "holdings"):
        if is_str_keyed_dict(extra_body) and as_object_list(extra_body.get(key)) is not None:
            targets.append((extra_body, key, f"extra_body.{key}"))
        if is_str_keyed_dict(meta) and as_object_list(meta.get(key)) is not None:
            targets.append((meta, key, f"metadata.{key}"))

    if not targets:
        return (), ()

    actions_taken: Final[list[str]] = []  # mutable-ok: collects applied structured actions
    touched_paths: Final[list[str]] = []  # mutable-ok: collects modified structured paths
    for container, key, fpath in targets:
        raw_items = as_object_list(container.get(key))
        if raw_items is None:
            continue
        rows = tuple(m for item in raw_items if (m := as_str_mapping(item)) is not None)
        if not rows:
            continue
        rec_action = resolve_effective_action(policy, category="HOLDINGS", field_path=fpath)
        if rec_action == PolicyAction.PAUSE:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    "Structured records transmission paused by policy",
                    field_path=fpath,
                    policy_version=policy.policy_version,
                )
            )
        if rec_action == PolicyAction.DELETE:
            raise_guardrail_blocked(
                TaskFidelityPausedFailure(
                    "Deleting required structured calculation fields distorts task fidelity",
                    field_path=fpath,
                    policy_version=policy.policy_version,
                )
            )
        if rec_action == PolicyAction.AGGREGATE:
            if skip_aggregate:
                continue
            container[key] = list(_aggregate_record_list(rows, policy=policy, field_path=fpath))
            actions_taken.append("aggregate:HOLDINGS")
            touched_paths.append(fpath)
        elif rec_action in {PolicyAction.PSEUDONYMIZE, PolicyAction.PARTIAL_MASK}:
            container[key] = list(
                _pseudonymize_record_list(rows, policy=policy, anonymizer=anonymizer, field_path=fpath)
            )
            actions_taken.append("pseudonymize:HOLDINGS")
            touched_paths.append(fpath)
        else:
            actions_taken.append("allow_raw:HOLDINGS")
            touched_paths.append(fpath)
    return tuple(actions_taken), tuple(touched_paths)

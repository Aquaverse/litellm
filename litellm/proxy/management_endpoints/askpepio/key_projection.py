"""Safe ``open-sol`` template key projection and model configuration lookup for AskPepio."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.proxy.management_endpoints.askpepio.config import AskPepioConfig, AskPepioConfigError
from litellm.proxy.management_endpoints.askpepio.jwt_verifier import AskPepioAuthError
from litellm.proxy.management_endpoints.askpepio.models import (
    BudgetRecord,
    ModelConfiguration,
    ModelMaxBudgetEntry,
    ModelMaxBudgetValue,
    OrganizationRecord,
    TeamRecord,
    UserRecord,
)
from litellm.proxy.management_endpoints.askpepio.store import AskPepioStore
from litellm.utils import bundled_provider_models

from .gateway_ledger import revision
from .gateway_policy import Catalog

if TYPE_CHECKING:
    from litellm.router import Router

OPEN_SOL_TEMPLATE_REF: Final = "open-sol"
NO_DEFAULT_MODELS_SENTINEL: Final = "no-default-models"
ALL_PROXY_MODELS_SENTINEL: Final = "all-proxy-models"
_OBJECT_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class ModelCatalogProvider(Protocol):
    """Provides routable model names and ``max_input_tokens`` metadata for projection."""

    def list_router_models(self, *, team_id: str | None = None) -> tuple[str, ...]: ...

    def get_max_input_tokens(self, model_name: str, *, team_id: str | None = None) -> int | None: ...


class RouterModelCatalogProvider:
    """Production ``ModelCatalogProvider`` backed by LiteLLM's ``Router`` and ``litellm.model_cost``."""

    def __init__(self, llm_router: Router | None) -> None:
        self._llm_router: Final = llm_router

    def list_router_models(self, *, team_id: str | None = None) -> tuple[str, ...]:
        """Return deduplicated routable model group names from the router."""
        if self._llm_router is None:
            return ()
        names: Final = self._llm_router.registry().names(kind="groups", team_id=team_id)
        return tuple(dict.fromkeys(names))

    def get_max_input_tokens(self, model_name: str, *, team_id: str | None = None) -> int | None:
        """Look up ``max_input_tokens`` from router model info first, then ``litellm.model_cost``."""
        router_tokens: Final = self._lookup_router_max_input_tokens(model_name, team_id=team_id)
        if router_tokens is not None:
            return router_tokens
        return _lookup_cost_map_max_input_tokens(model_name)

    def get_max_output_tokens(self, model_name: str) -> int | None:
        if self._llm_router is None:
            return None
        group: Final = self._llm_router.registry().group(model_name, field="info")
        return _as_positive_int(getattr(group, "max_output_tokens", None))

    def _lookup_router_max_input_tokens(self, model_name: str, *, team_id: str | None) -> int | None:
        if self._llm_router is None:
            return None
        registry: Final = self._llm_router.registry()
        group_info: Final = registry.group(model_name, field="info", team_id=team_id)
        group_tokens: Final = _as_positive_int(getattr(group_info, "max_input_tokens", None))
        if group_tokens is not None:
            return group_tokens
        configured: Final = registry.group(model_name, field="max_input_tokens", team_id=team_id)
        if configured:
            ints: Final = tuple(val for val in configured if _as_positive_int(val) is not None)
            if ints:
                return _as_positive_int(ints[0])
        upstream_names: Final = registry.names(model_name, kind="litellm_models", team_id=team_id)
        for upstream in upstream_names:
            found = _lookup_cost_map_max_input_tokens(upstream)
            if found is not None:
                return found
        return None


def _as_positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _cost_entry(model_name: str) -> Mapping[str, object]:
    entry: Final = litellm.model_cost.get(model_name)
    return _OBJECT_MAPPING_ADAPTER.validate_python(entry) if isinstance(entry, Mapping) else {}


def _lookup_cost_map_max_input_tokens(model_name: str) -> int | None:
    direct: Final = _as_positive_int(_cost_entry(model_name).get("max_input_tokens"))
    if direct is not None:
        return direct
    try:
        info: Final = litellm.get_model_info(model=model_name)
    except Exception:  # noqa: BLE001  # get_model_info raises Exception for unmapped models
        return None
    return _as_positive_int(info.get("max_input_tokens"))


class ProjectedKeyEntitlements(BaseModel):
    """Allowlisted, strictest-intersected entitlements projected from an ``open-sol`` template."""

    model_config = ConfigDict(frozen=True)

    models: tuple[str, ...]
    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    tpd_limit: int | None = None
    max_parallel_requests: int | None = None
    model_max_budget: Mapping[str, ModelMaxBudgetValue]
    allowed_cache_controls: tuple[str, ...]
    budget_limits: tuple[Mapping[str, object], ...] | None = None
    model_rpm_limit: Mapping[str, int] | None = None
    model_tpm_limit: Mapping[str, int] | None = None
    model_configurations: Mapping[str, ModelConfiguration]


def build_model_configurations(
    models: Sequence[str],
    *,
    catalog: ModelCatalogProvider,
    team_id: str | None = None,
) -> Mapping[str, ModelConfiguration]:
    """Build ``model_configurations`` mapping ``max_input_tokens`` for each model."""
    return MappingProxyType(
        {
            model: ModelConfiguration(max_input_tokens=catalog.get_max_input_tokens(model, team_id=team_id))
            for model in dict.fromkeys(models)
        }
    )


def _supports_chat(info: Mapping[str, object]) -> bool:
    if info.get("mode") != "chat" or "code_interpreter_cost_per_session" in info:
        return False
    endpoints: Final = info.get("supported_endpoints")
    return endpoints is None or (isinstance(endpoints, list) and "/v1/chat/completions" in endpoints)


def _provider_chat_models(pattern: str) -> Iterator[str]:
    provider, _, suffix = pattern.partition("/")
    if not provider or "*" in provider or suffix != "*":
        return
    prefix: Final = provider + "/"
    for name in chain(bundled_provider_models(provider), litellm.unindexed_provider_models(provider)):
        model = name.removeprefix(prefix)
        if not model or "*" in model or model.startswith("ft:"):
            continue
        public = prefix + model
        if _supports_chat(_cost_entry(public) or _cost_entry(name)):
            yield public


def gateway_models(catalog: ModelCatalogProvider) -> tuple[str, ...]:
    names: Final = catalog.list_router_models()
    explicit: Final = tuple(name for name in names if "*" not in name)
    chat: Final = sorted(chain.from_iterable(_provider_chat_models(name) for name in names if name.endswith("/*")))
    return tuple(dict.fromkeys((*explicit, *chat)))


def permitted_models(deployed: Sequence[str], *scopes: Sequence[str]) -> tuple[str, ...]:
    def permits(name: str, scope: Sequence[str]) -> bool:
        if NO_DEFAULT_MODELS_SENTINEL in scope:
            return False
        if not scope or ALL_PROXY_MODELS_SENTINEL in scope or name in scope:
            return True
        return any(pattern.endswith("*") and name.startswith(pattern[:-1]) for pattern in scope)

    return tuple(name for name in deployed if all(permits(name, scope) for scope in scopes))


def device_models(policy: Catalog, member: str, *scopes: Sequence[str]) -> tuple[str, ...]:
    assigned: Final = tuple(rule.model for rule in policy.models if rule.allows(member))
    return permitted_models(assigned, *scopes) or (NO_DEFAULT_MODELS_SENTINEL,)


async def _published_models(
    store: AskPepioStore,
    org: OrganizationRecord,
    user: UserRecord,
    team: TeamRecord | None,
) -> tuple[str, ...]:
    db: Final = store.gateway_reader()
    await db.query_raw(
        'SELECT organization_id FROM "LiteLLM_OrganizationTable" WHERE organization_id=$1 FOR SHARE',
        org.organization_id,
    )
    current: Final = await revision(db, org.organization_id, "models")
    if not current.version:
        return (NO_DEFAULT_MODELS_SENTINEL,)
    return device_models(
        Catalog.model_validate(current.payload), user.user_id, org.models, team.models if team else (), user.models
    )


def _expand_source_models(
    source: Sequence[str],
    *,
    catalog: ModelCatalogProvider,
    team_id: str | None,
) -> tuple[str, ...] | None:
    if NO_DEFAULT_MODELS_SENTINEL in source:
        raise AskPepioAuthError(
            status_code=403,
            error="empty_model_intersection",
            description="Model access blocked by no-default-models",
        )
    if not source:
        return None
    if ALL_PROXY_MODELS_SENTINEL in source:
        router_models: Final = catalog.list_router_models(team_id=team_id)
        if not router_models:
            raise AskPepioAuthError(
                status_code=403,
                error="empty_model_intersection",
                description="Router has no models for all-proxy-models expansion",
            )
        return router_models
    return tuple(dict.fromkeys(source))


def intersect_models(
    *sources: Sequence[str],
    catalog: ModelCatalogProvider,
    team_id: str | None = None,
) -> tuple[str, ...]:
    """Compute the strictest non-empty model intersection across non-empty policy sources."""
    expanded: Final = tuple(
        item
        for source in sources
        if (item := _expand_source_models(source, catalog=catalog, team_id=team_id)) is not None
    )
    if not expanded:
        router_models: Final = catalog.list_router_models(team_id=team_id)
        if not router_models:
            raise AskPepioAuthError(
                status_code=403,
                error="empty_model_intersection",
                description="No models available from router or allowlist sources",
            )
        return router_models

    common: Final = frozenset(expanded[0]).intersection(*(frozenset(group) for group in expanded[1:]))
    ordered: Final = tuple(model for model in expanded[0] if model in common)
    if not ordered:
        raise AskPepioAuthError(
            status_code=403,
            error="empty_model_intersection",
            description="Model allowlist intersection is empty",
        )
    return ordered


def _min_optional_float(*values: float | None) -> float | None:
    present: Final = tuple(val for val in values if val is not None)
    return min(present) if present else None


def _min_optional_int(*values: int | None) -> int | None:
    present: Final = tuple(val for val in values if val is not None)
    return min(present) if present else None


def _extract_int_limit_map(value: object) -> Mapping[str, int] | None:
    if not isinstance(value, Mapping):
        return None
    typed_map: Final = _OBJECT_MAPPING_ADAPTER.validate_python(value)
    pairs: Final = tuple((k, v) for k, v in typed_map.items() if isinstance(v, int) and not isinstance(v, bool))
    return MappingProxyType(dict(pairs))


def _duration_sort_key(duration: str) -> tuple[int, float]:
    try:
        return (0, float(duration_in_seconds(duration)))
    except (ValueError, TypeError):
        return (1, 0.0)


def _merge_model_budget_entries(entries: Sequence[ModelMaxBudgetValue]) -> ModelMaxBudgetValue:
    if all(isinstance(item, (int, float)) for item in entries):
        scalar_values: Final = tuple(float(item) for item in entries if isinstance(item, (int, float)))
        return min(scalar_values)
    max_budgets: Final = tuple(float(item) if isinstance(item, (int, float)) else item.max_budget for item in entries)
    non_none_budgets: Final = tuple(val for val in max_budgets if val is not None)
    obj_entries: Final = tuple(item for item in entries if isinstance(item, ModelMaxBudgetEntry))
    durations: Final = tuple(item.budget_duration for item in obj_entries if item.budget_duration is not None)
    tpm_limits: Final = tuple(item.tpm_limit for item in obj_entries if item.tpm_limit is not None)
    rpm_limits: Final = tuple(item.rpm_limit for item in obj_entries if item.rpm_limit is not None)
    return ModelMaxBudgetEntry(
        max_budget=min(non_none_budgets) if non_none_budgets else None,
        budget_duration=min(durations, key=_duration_sort_key) if durations else None,
        tpm_limit=min(tpm_limits) if tpm_limits else None,
        rpm_limit=min(rpm_limits) if rpm_limits else None,
    )


def _intersect_model_max_budget(
    *sources: Mapping[str, ModelMaxBudgetValue] | None,
) -> Mapping[str, ModelMaxBudgetValue]:
    non_empty: Final = tuple(src for src in sources if src)
    if not non_empty:
        return MappingProxyType({})
    keys: Final[frozenset[str]] = frozenset(chain.from_iterable(src.keys() for src in non_empty))
    result: Final = {
        key: _merge_model_budget_entries(tuple(src[key] for src in non_empty if key in src)) for key in sorted(keys)
    }
    return MappingProxyType(result)


def _intersect_model_int_limits(*sources: Mapping[str, int] | None) -> Mapping[str, int] | None:
    non_none: Final = tuple(src for src in sources if src is not None)
    if not non_none:
        return None
    keys: Final[frozenset[str]] = frozenset(chain.from_iterable(src.keys() for src in non_none))
    if not keys:
        return MappingProxyType({})
    result: Final = {key: min(src[key] for src in non_none if key in src) for key in sorted(keys)}
    return MappingProxyType(result)


async def project_open_sol_key(
    *,
    template_ref: str,
    config: AskPepioConfig,
    store: AskPepioStore,
    catalog: ModelCatalogProvider,
    org: OrganizationRecord,
    user: UserRecord,
    team: TeamRecord | None = None,
) -> ProjectedKeyEntitlements:
    """Project safe allowlisted entitlements from ``ASKPEPIO_TEMPLATE_KEY_ID`` for ``open-sol``."""
    if template_ref != OPEN_SOL_TEMPLATE_REF:
        raise AskPepioAuthError(
            status_code=400,
            error="invalid_template_ref",
            description=f"Unsupported template_ref {template_ref!r}; expected 'open-sol'",
        )
    try:
        template_key_id: Final = config.require_template_key_id()
    except AskPepioConfigError as exc:
        raise AskPepioAuthError(
            status_code=500,
            error="template_misconfigured",
            description=str(exc),
        ) from exc

    template: Final = await store.get_verification_token_by_key_id_or_hash(identifier=template_key_id)
    if template is None:
        raise AskPepioAuthError(
            status_code=404,
            error="template_not_found",
            description="Configured open-sol template key was not found",
        )
    if template.team_id is not None:
        raise AskPepioAuthError(
            status_code=400,
            error="template_invalid_inheritance",
            description="open-sol template key must not have a team_id",
        )

    team_id: Final = None if team is None else team.team_id
    models: Final = (
        await _published_models(store, org, user, team)
        if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") == "1"
        else intersect_models(
            template.models,
            org.models,
            team.models if team is not None else (),
            user.models,
            catalog=catalog,
            team_id=team_id,
        )
    )
    org_budget: Final[BudgetRecord | None] = org.litellm_budget_table
    ignore_projected_user_quota: Final = user.metadata.get("askpepio_projected_quota") is True

    return ProjectedKeyEntitlements(
        models=models,
        max_budget=_min_optional_float(
            template.max_budget,
            None if org_budget is None else org_budget.max_budget,
            None if team is None else team.max_budget,
            None if ignore_projected_user_quota else user.max_budget,
        ),
        budget_duration=template.budget_duration,
        tpm_limit=_min_optional_int(
            template.tpm_limit,
            None if org_budget is None else org_budget.tpm_limit,
            None if team is None else team.tpm_limit,
            None if ignore_projected_user_quota else user.tpm_limit,
        ),
        rpm_limit=_min_optional_int(
            template.rpm_limit,
            None if org_budget is None else org_budget.rpm_limit,
            None if team is None else team.rpm_limit,
            None if ignore_projected_user_quota else user.rpm_limit,
        ),
        tpd_limit=_min_optional_int(
            template.tpd_limit,
            None if org_budget is None else org_budget.tpd_limit,
            None if team is None else team.tpd_limit,
        ),
        max_parallel_requests=_min_optional_int(
            template.max_parallel_requests,
            None if org_budget is None else org_budget.max_parallel_requests,
            None if team is None else team.max_parallel_requests,
            None if ignore_projected_user_quota else user.max_parallel_requests,
        ),
        model_max_budget=_intersect_model_max_budget(
            template.model_max_budget,
            None if org_budget is None else org_budget.model_max_budget,
            None if team is None else team.model_max_budget,
            None if ignore_projected_user_quota else user.model_max_budget,
        ),
        allowed_cache_controls=template.allowed_cache_controls,
        budget_limits=template.budget_limits,
        model_rpm_limit=_intersect_model_int_limits(
            _extract_int_limit_map(template.metadata.get("model_rpm_limit")),
            None if org_budget is None else org_budget.model_rpm_limit,
            None if team is None else _extract_int_limit_map(team.metadata.get("model_rpm_limit")),
            _extract_int_limit_map(user.metadata.get("model_rpm_limit")),
        ),
        model_tpm_limit=_intersect_model_int_limits(
            _extract_int_limit_map(template.metadata.get("model_tpm_limit")),
            None if org_budget is None else org_budget.model_tpm_limit,
            None if team is None else _extract_int_limit_map(team.metadata.get("model_tpm_limit")),
            _extract_int_limit_map(user.metadata.get("model_tpm_limit")),
        ),
        model_configurations=build_model_configurations(models, catalog=catalog, team_id=team_id),
    )

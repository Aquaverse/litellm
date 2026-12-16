"""OpenAI-compatible /v1/embeddings contract and capability enforcement (M-35.B)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

from .support_matrix import (
    EMBEDDINGS_SUPPORTED_ENCODING_FORMATS,
    EMBEDDINGS_SUPPORTED_PARAMS,
    EXTENSION_PROTOCOL_INTERNAL_PROXY_KEYS,
    is_extension_protocol_enabled,
    raise_embeddings_protocol_error,
)

_STR_SEQ_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_MODEL_COST_MAP_ADAPTER: Final = TypeAdapter(Mapping[str, Mapping[str, object]])

_FIXED_DIMENSION_MODEL_HINTS: Final[tuple[str, ...]] = (
    "text-embedding-ada-002",
    "text-similarity-",
    "text-search-",
)


def _as_int_not_bool(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_token_id_array(value: object) -> bool:
    if _as_int_not_bool(value) is not None:
        return True
    items: Final = as_object_list(value)
    if items is None:
        return False
    return any(_as_int_not_bool(item) is not None for item in items)


def _validate_embeddings_input(raw_input: object) -> None:
    if raw_input is None:
        raise_embeddings_protocol_error(
            code="invalid_embedding_input",
            message="Parameter 'input' is required on /v1/embeddings",
            param="input",
        )
    if isinstance(raw_input, str):
        if not raw_input.strip():
            raise_embeddings_protocol_error(
                code="invalid_embedding_input",
                message="Parameter 'input' must not be empty on /v1/embeddings",
                param="input",
            )
        return

    items: Final = as_object_list(raw_input)
    if items is None:
        raise_embeddings_protocol_error(
            code="unverified_embedding_input_structure",
            message="Unverified non-string embedding input structure is rejected before upstream send",
            param="input",
        )
    if not items:
        raise_embeddings_protocol_error(
            code="invalid_embedding_input",
            message="Parameter 'input' list must not be empty on /v1/embeddings",
            param="input",
        )
    for idx, item in enumerate(items):
        if _is_token_id_array(item):
            raise_embeddings_protocol_error(
                code="unverified_embedding_input_structure",
                message="Token ID array inputs are prohibited under V1 text PII dual-check policy",
                param=f"input[{idx}]",
            )
        if not isinstance(item, str):
            raise_embeddings_protocol_error(
                code="unverified_embedding_input_structure",
                message="All elements in 'input' must be plain strings for PII verification",
                param=f"input[{idx}]",
            )
        if not item.strip():
            raise_embeddings_protocol_error(
                code="invalid_embedding_input",
                message=f"Embedding input item at index {idx} must not be empty",
                param=f"input[{idx}]",
            )


def enforce_embeddings_raw_precheck(
    data: object,
    *,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Validate raw /v1/embeddings payloads before token decoding or guardrails run."""
    if not is_extension_protocol_enabled(data, general_settings, headers):
        return
    if not is_str_keyed_dict(data):
        raise_embeddings_protocol_error(
            code="invalid_embedding_input",
            message="Request body must be a JSON object",
        )
    if data.get("drop_params") is True or "drop_params" in data or "additional_drop_params" in data:
        bad_drop: Final = "additional_drop_params" if "additional_drop_params" in data else "drop_params"
        raise_embeddings_protocol_error(
            code="silent_drop_params_prohibited",
            message="Silent parameter dropping (drop_params / additional_drop_params) is prohibited on /v1/embeddings",
            param=bad_drop,
        )
    data["_extension_protocol_active"] = True  # rebind-ok: stamps validated Stage B extension mode on request dict
    data["_extension_protocol_raw_checked"] = True  # rebind-ok: marks raw precheck completed

    allowed: Final = EMBEDDINGS_SUPPORTED_PARAMS | EXTENSION_PROTOCOL_INTERNAL_PROXY_KEYS
    unknown: Final = tuple(sorted(k for k in data if k not in allowed))
    if unknown:
        raise_embeddings_protocol_error(
            code="unsupported_parameter",
            message=f"Unsupported parameter '{unknown[0]}' for /v1/embeddings",
            param=unknown[0],
        )

    model_val: Final = data.get("model")
    if not isinstance(model_val, str) or not model_val.strip():
        raise_embeddings_protocol_error(
            code="invalid_embedding_input",
            message="Parameter 'model' must be a non-empty string",
            param="model",
        )

    _validate_embeddings_input(data.get("input"))

    encoding_format: Final = data.get("encoding_format")
    if encoding_format is not None and (
        not isinstance(encoding_format, str) or encoding_format not in EMBEDDINGS_SUPPORTED_ENCODING_FORMATS
    ):
        raise_embeddings_protocol_error(
            code="unsupported_parameter",
            message=f"Unsupported encoding_format '{encoding_format}' on /v1/embeddings",
            param="encoding_format",
        )

    raw_dims: Final = data.get("dimensions")
    if raw_dims is not None:
        dimensions: Final = _as_int_not_bool(raw_dims)
        if dimensions is None or dimensions < 1:
            raise_embeddings_protocol_error(
                code="unsupported_embedding_dimensions",
                message="Parameter 'dimensions' must be a positive integer",
                param="dimensions",
            )


def _router_raw_deployments(llm_router: object, requested_model: str) -> object:
    registry_fn: Final[object] = getattr(llm_router, "registry", None)
    if callable(registry_fn):
        reg: Final[object] = registry_fn()
        deps_fn: Final[object] = getattr(reg, "deployments", None)
        if callable(deps_fn):
            listed: Final[object] = deps_fn(requested_model)
            if listed is not None:
                return listed
    model_list: Final[object] = getattr(llm_router, "model_list", None)
    if model_list is not None:
        return model_list
    return None


def _matching_deployments(llm_router: object, requested_model: str) -> tuple[Mapping[str, object], ...]:
    if llm_router is None or not requested_model:
        return ()
    items: Final = as_object_list(_router_raw_deployments(llm_router, requested_model))
    if items is None:
        return ()
    matched: Final = list[Mapping[str, object]]()
    for item in items:
        dep = as_str_mapping(item)
        if dep is None:
            continue
        dep_name = dep.get("model_name")
        if dep_name in {requested_model, "*"}:
            matched.append(dep)
    return tuple(matched)


def _resolve_provider_and_bare_model(backend_model: str, explicit_provider: str | None) -> tuple[str, str]:
    if explicit_provider:
        prefix: Final = f"{explicit_provider}/"
        bare: Final = backend_model.removeprefix(prefix)
        return explicit_provider, bare
    try:
        b_model, provider_str, _, _ = litellm.get_llm_provider(model=backend_model)
        return str(provider_str or ""), str(b_model)
    except (ValueError, KeyError, TypeError, litellm.BadRequestError):
        if "/" in backend_model:
            p_head, p_rest = backend_model.split("/", 1)
            return p_head, p_rest
        return "", backend_model


def _provider_embedding_params(backend_model: str, explicit_provider: str | None) -> tuple[str, Sequence[str] | None]:
    resolved_provider, bare_model = _resolve_provider_and_bare_model(backend_model, explicit_provider)
    if resolved_provider and resolved_provider in LlmProviders._member_map_.values():
        cfg: Final = ProviderConfigManager.get_provider_embedding_config(
            model=bare_model,
            provider=LlmProviders(resolved_provider),
        )
        if cfg is not None:
            raw_params: Final[object] = cfg.get_supported_openai_params(model=bare_model)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # BaseEmbeddingConfig returns bare list
            return resolved_provider, _STR_SEQ_ADAPTER.validate_python(raw_params or ())
    return resolved_provider, None


def _cost_map_entry(backend_model: str, requested_model: str) -> Mapping[str, object]:
    raw_cost_map: Final[object] = litellm.model_cost  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # litellm.model_cost is an untyped module dict
    cost_map: Final = _MODEL_COST_MAP_ADAPTER.validate_python(raw_cost_map)
    for candidate in (backend_model, requested_model):
        if not candidate:
            continue
        found = as_str_mapping(cost_map.get(candidate))
        if found is not None:
            return found
        if "/" in candidate:
            bare = candidate.split("/", 1)[1]
            found_bare = as_str_mapping(cost_map.get(bare))
            if found_bare is not None:
                return found_bare
    return {}


def _deployment_supports_request(
    *,
    deployment: Mapping[str, object] | None,
    requested_model: str,
    input_batch_len: int | None,
    dimensions: int | None,
    encoding_format: str | None,
) -> tuple[str, str, str] | None:
    litellm_params: Final = as_str_mapping(deployment.get("litellm_params")) if deployment is not None else None
    model_info: Final = as_str_mapping(deployment.get("model_info")) if deployment is not None else None
    backend_model: Final = str(
        litellm_params.get("model") if litellm_params and litellm_params.get("model") else requested_model
    )
    explicit_provider_raw: Final = litellm_params.get("custom_llm_provider") if litellm_params else None
    explicit_provider: Final = (
        str(explicit_provider_raw) if isinstance(explicit_provider_raw, str) and explicit_provider_raw else None
    )
    cost_entry: Final = _cost_map_entry(backend_model, requested_model)

    mode_val: Final = (model_info.get("mode") if model_info else None) or cost_entry.get("mode")
    if isinstance(mode_val, str) and mode_val.strip() and mode_val.strip().lower() != "embedding":
        return (
            "embedding_capability_unsupported",
            f"Target model '{requested_model}' (mode='{mode_val}') does not support embeddings",
            "model",
        )

    max_batch: Final = _as_int_not_bool(model_info.get("max_batch_size")) if model_info else None
    if input_batch_len is not None and max_batch is not None and input_batch_len > max_batch:
        return (
            "invalid_embedding_input",
            f"Embedding batch size {input_batch_len} exceeds model max_batch_size={max_batch}",
            "input",
        )

    if encoding_format is not None and model_info is not None:
        supported_formats: Final = as_object_list(model_info.get("supported_encoding_formats"))
        if supported_formats is not None and encoding_format not in supported_formats:
            return (
                "unsupported_parameter",
                f"Model '{requested_model}' does not support encoding_format='{encoding_format}'",
                "encoding_format",
            )

    if dimensions is None:
        return None

    return _check_dimensions_capability(
        backend_model=backend_model,
        requested_model=requested_model,
        explicit_provider=explicit_provider,
        model_info=model_info,
        cost_entry=cost_entry,
        dimensions=dimensions,
    )


def _check_dimensions_capability(
    *,
    backend_model: str,
    requested_model: str,
    explicit_provider: str | None,
    model_info: Mapping[str, object] | None,
    cost_entry: Mapping[str, object],
    dimensions: int,
) -> tuple[str, str, str] | None:
    supports_dims: Final = model_info.get("supports_dimensions") if model_info is not None else None
    if supports_dims is False:
        return (
            "unsupported_embedding_dimensions",
            f"Model '{requested_model}' does not support custom 'dimensions'",
            "dimensions",
        )

    lowered: Final = backend_model.lower()
    provider, provider_params = _provider_embedding_params(backend_model, explicit_provider)
    if supports_dims is not True:
        if any(hint in lowered for hint in _FIXED_DIMENSION_MODEL_HINTS):
            return (
                "unsupported_embedding_dimensions",
                f"Fixed-dimension model '{backend_model}' does not support custom 'dimensions'",
                "dimensions",
            )
        if provider in {"openai", "azure"} and "text-embedding-3" not in lowered:
            return (
                "unsupported_embedding_dimensions",
                f"Model '{backend_model}' under provider '{provider}' does not support custom 'dimensions'",
                "dimensions",
            )
        if provider_params is not None and "dimensions" not in provider_params:
            return (
                "unsupported_embedding_dimensions",
                f"Provider '{provider}' embedding model '{backend_model}' does not support custom 'dimensions'",
                "dimensions",
            )

    allowed_list: Final = as_object_list(model_info.get("supported_dimensions")) if model_info is not None else None
    if allowed_list is not None and dimensions not in allowed_list:
        return (
            "unsupported_embedding_dimensions",
            f"Requested dimensions={dimensions} is not in supported_dimensions={tuple(allowed_list)}",
            "dimensions",
        )

    min_dims: Final = _as_int_not_bool(model_info.get("min_dimensions")) if model_info is not None else None
    if min_dims is not None and dimensions < min_dims:
        return (
            "unsupported_embedding_dimensions",
            f"Requested dimensions={dimensions} is below min_dimensions={min_dims}",
            "dimensions",
        )

    raw_max: Final = _as_int_not_bool(
        (
            model_info.get("max_dimensions")
            or model_info.get("max_output_dimensions")
            or model_info.get("output_vector_size")
            if model_info is not None
            else None
        )
        or cost_entry.get("output_vector_size")
    )
    if raw_max is not None and raw_max >= 1 and dimensions > raw_max:
        return (
            "unsupported_embedding_dimensions",
            f"Requested dimensions={dimensions} exceeds maximum vector size {raw_max} for '{requested_model}'",
            "dimensions",
        )
    return None


def enforce_embeddings_resolved_pre_call(
    data: object,
    *,
    llm_router: object = None,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Validate /v1/embeddings parameters against target model capabilities before upstream send."""
    if not is_extension_protocol_enabled(data, general_settings, headers):
        return
    initial_map: Final = as_str_mapping(data)
    if initial_map is None or initial_map.get("_extension_protocol_raw_checked") is not True:
        enforce_embeddings_raw_precheck(data, general_settings=general_settings, headers=headers)
    data_map: Final = as_str_mapping(data)
    if data_map is None:
        return

    requested_model: Final = str(data_map.get("model") or "")
    raw_input: Final = data_map.get("input")
    input_items: Final = as_object_list(raw_input)
    batch_len: Final = len(input_items) if input_items is not None else None
    dimensions: Final = _as_int_not_bool(data_map.get("dimensions"))
    raw_fmt: Final = data_map.get("encoding_format")
    encoding_format: Final = str(raw_fmt) if isinstance(raw_fmt, str) else None

    deployments: Final = _matching_deployments(llm_router, requested_model)
    targets: Final[tuple[Mapping[str, object] | None, ...]] = deployments if deployments else (None,)
    failures: Final[list[tuple[str, str, str]]] = []  # mutable-ok: tracks per-deployment capability mismatches
    for deployment in targets:
        issue = _deployment_supports_request(
            deployment=deployment,
            requested_model=requested_model,
            input_batch_len=batch_len,
            dimensions=dimensions,
            encoding_format=encoding_format,
        )
        if issue is None:
            return
        failures.append(issue)

    code, message, param = failures[0]
    raise_embeddings_protocol_error(code=code, message=message, param=param)

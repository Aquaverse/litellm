from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

import litellm
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .reasoning_guard import enforce_stage_a_reasoning_pre_call
from .support_matrix import (
    STAGE_A_ALLOWED_EXTRA_BODY_KEYS,
    STAGE_A_ALLOWED_RESPONSES_INCLUDES,
    STAGE_A_CHAT_SUPPORTED_PARAMS,
    STAGE_A_HOSTED_SERVER_TOOL_TYPES,
    STAGE_A_INTERNAL_PROXY_KEYS,
    STAGE_A_RESPONSES_SUPPORTED_PARAMS,
    StageASchemaSpec,
    header_lookup,
    is_stage_a_enabled,
    raise_stage_a_http_error,
)

_EMPTY_STR_SET: Final[frozenset[str]] = frozenset()
_STAGE_A_ROUTES: Final[frozenset[str]] = frozenset({"acompletion", "aresponses"})
_TRUTHY_HEADER_VALUES: Final[frozenset[str]] = frozenset({"true", "1", "yes"})


def _validate_extra_body(extra_body: object) -> None:
    if extra_body is None:
        return
    eb_map: Final = as_str_mapping(extra_body)
    if eb_map is None:
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message="Parameter 'extra_body' must be a JSON object",
            param="extra_body",
        )
    bad_keys: Final = tuple(sorted(k for k in eb_map if k not in STAGE_A_ALLOWED_EXTRA_BODY_KEYS))
    if bad_keys:
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message=f"Unsupported extra_body parameter '{bad_keys[0]}'",
            param=f"extra_body.{bad_keys[0]}",
        )


def _validate_stage_a_tools(tools_raw: object) -> None:
    if tools_raw is None:
        return
    tools: Final = as_object_list(tools_raw)
    if tools is None:
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message="Parameter 'tools' must be a list of tool definitions",
            param="tools",
        )
    for idx, entry in enumerate(tools):
        tool_map = as_str_mapping(entry)
        if tool_map is None:
            raise_stage_a_http_error(
                code="unsupported_parameter",
                message=f"Tool definition at index {idx} must be a JSON object",
                param=f"tools[{idx}]",
            )
        tool_type = str(tool_map.get("type") or "").strip().lower()
        if tool_type in STAGE_A_HOSTED_SERVER_TOOL_TYPES:
            raise_stage_a_http_error(
                code="hosted_server_tool_unsupported_in_stage_a",
                message=f"Hosted server tool type '{tool_type}' is not permitted in Stage A",
                param="tools",
            )
        if tool_type != "function":
            raise_stage_a_http_error(
                code="unsupported_parameter",
                message=f"Unsupported tool type '{tool_type}'",
                param="tools",
            )


def _validate_responses_precheck(data: dict[str, object]) -> None:  # mutable-ok: pins stateless store=False
    if data.get("store") is True:
        raise_stage_a_http_error(
            code="stateful_responses_unsupported",
            message="Stateful Responses mode (store=true) is disabled in Stage A",
            param="store",
        )
    if "previous_response_id" in data and data.get("previous_response_id") is not None:
        raise_stage_a_http_error(
            code="stateful_responses_unsupported",
            message="Stateful Responses continuation (previous_response_id) is disabled in Stage A",
            param="previous_response_id",
        )
    if data.get("background") is True:
        raise_stage_a_http_error(
            code="stateful_responses_unsupported",
            message="Background stateful Responses mode is disabled in Stage A",
            param="background",
        )
    if "conversation" in data and data.get("conversation") is not None:
        raise_stage_a_http_error(
            code="stateful_responses_unsupported",
            message="Stateful Responses conversation binding is disabled in Stage A",
            param="conversation",
        )
    allowed: Final = STAGE_A_RESPONSES_SUPPORTED_PARAMS | STAGE_A_INTERNAL_PROXY_KEYS
    unknown: Final = tuple(sorted(k for k in data if k not in allowed))
    if unknown:
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message=f"Unsupported parameter '{unknown[0]}' for /v1/responses",
            param=unknown[0],
        )
    include_raw: Final = data.get("include")
    if include_raw is not None:
        includes: Final = as_object_list(include_raw)
        if includes is None:
            raise_stage_a_http_error(
                code="unsupported_parameter",
                message="Parameter 'include' must be a list of allowed strings",
                param="include",
            )
        for item in includes:
            if not isinstance(item, str) or item not in STAGE_A_ALLOWED_RESPONSES_INCLUDES:
                raise_stage_a_http_error(
                    code="unsupported_parameter",
                    message=f"Unsupported include value '{item}'",
                    param="include",
                )
    data["store"] = False  # rebind-ok: pins stateless responses default


def _validate_chat_precheck(data: Mapping[str, object]) -> None:
    if data.get("store") is True or ("previous_response_id" in data and data.get("previous_response_id") is not None):
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message="Responses stateful parameters are not permitted on Chat Completions",
            param="store" if data.get("store") is True else "previous_response_id",
        )
    allowed: Final = STAGE_A_CHAT_SUPPORTED_PARAMS | STAGE_A_INTERNAL_PROXY_KEYS
    unknown: Final = tuple(sorted(k for k in data if k not in allowed))
    if unknown:
        raise_stage_a_http_error(
            code="unsupported_parameter",
            message=f"Unsupported parameter '{unknown[0]}' for /v1/chat/completions",
            param=unknown[0],
        )


def enforce_stage_a_raw_body_precheck(
    *,
    route_type: str,
    data: object,
    general_settings: object = None,
    headers: object = None,
) -> None:
    if route_type not in _STAGE_A_ROUTES:
        return
    if not is_stage_a_enabled(data, general_settings, headers):
        return
    if not is_str_keyed_dict(data):
        return
    if data.get("drop_params") is True or bool(data.get("additional_drop_params")):
        raise_stage_a_http_error(
            code="silent_drop_params_prohibited",
            message="Silent parameter dropping via drop_params or additional_drop_params is prohibited in Stage A",
            param="drop_params",
        )
    if route_type == "aresponses":
        _validate_responses_precheck(data)
    else:
        _validate_chat_precheck(data)
    _validate_extra_body(data.get("extra_body"))
    _validate_stage_a_tools(data.get("tools"))
    data["drop_params"] = False  # rebind-ok: disables silent drop_params in Stage A
    data["_stage_a_raw_checked"] = True  # rebind-ok: marks raw parameter check complete
    data["_stage_a_protocol_active"] = True  # rebind-ok: enables downstream Stage A guards


def _extract_schema_spec(route_type: str, data: Mapping[str, object]) -> StageASchemaSpec | None:
    raw_text: Final = as_str_mapping(data.get("text"))
    fmt: Final = (
        as_str_mapping(data.get("response_format"))
        if route_type == "acompletion"
        else (as_str_mapping(raw_text.get("format")) if raw_text is not None else None)
    )
    src_param: Final = "response_format" if route_type == "acompletion" else "text.format"
    if fmt is None:
        return None
    fmt_type: Final = str(fmt.get("type") or "").strip().lower()
    if fmt_type != "json_schema":
        return None

    json_schema_obj: Final = as_str_mapping(fmt.get("json_schema")) if fmt.get("json_schema") is not None else fmt
    if json_schema_obj is None:
        raise_stage_a_http_error(
            code="invalid_response_format",
            message="Structured json_schema format requires a schema object",
            param=src_param,
        )
    schema_body: Final = as_str_mapping(json_schema_obj.get("schema"))
    name_val: Final = str(json_schema_obj.get("name") or "").strip()
    if schema_body is None or not name_val:
        raise_stage_a_http_error(
            code="invalid_response_format",
            message="Structured json_schema format requires non-empty 'name' and 'schema'",
            param=src_param,
        )
    strict_val: Final = json_schema_obj.get("strict")
    return StageASchemaSpec(
        strict=strict_val is not False,
        name=name_val,
        schema=schema_body,
        source_param=src_param,
    )


def _target_supports_json_schema(data: Mapping[str, object], llm_router: object) -> bool:
    direct_info: Final = as_str_mapping(data.get("model_info"))
    if direct_info is not None and direct_info.get("supports_response_schema") is False:
        return False
    model_name: Final = str(data.get("model") or "").strip()
    if not model_name:
        return True
    if llm_router is not None:
        deployments_fn: Final = getattr(llm_router, "get_model_list", None) or getattr(llm_router, "model_list", None)
        dep_seq: Final[object] = deployments_fn() if callable(deployments_fn) else deployments_fn
        matched: Final[tuple[Mapping[str, object], ...]] = tuple(
            dep_map
            for dep in object_items(dep_seq)
            if (dep_map := as_str_mapping(dep)) is not None and dep_map.get("model_name") == model_name
        )
        if matched:
            for dep_map in matched:
                m_info = as_str_mapping(dep_map.get("model_info"))
                if m_info is not None and isinstance(m_info.get("supports_response_schema"), bool):
                    if m_info["supports_response_schema"]:
                        return True
                    continue
                lp = as_str_mapping(dep_map.get("litellm_params")) or {}
                dep_model = str(lp.get("model") or model_name)
                dep_prov = str(lp.get("custom_llm_provider") or "") or None
                if litellm.supports_response_schema(model=dep_model, custom_llm_provider=dep_prov):
                    return True
            if any(
                (as_str_mapping(dep.get("model_info")) or {}).get("supports_response_schema") is False
                for dep in matched
            ):
                return False

    cost_map: Final = as_str_mapping(getattr(litellm, "model_cost", None)) or {}
    if model_name in cost_map:
        return bool(litellm.supports_response_schema(model=model_name))
    return True


class _HasAllowUiRestore(Protocol):
    @property
    def allow_ui_restore(self) -> object: ...


class _PresidioFilterGuard(Protocol):
    @property
    def _config(self) -> object: ...

    def filters_deployments_for(self, request_kwargs: Mapping[str, object]) -> bool: ...


def _is_pii_ui_restoration_active(data: Mapping[str, object], proxy_logging_obj: object) -> bool:
    meta: Final = as_str_mapping(data.get("metadata"))
    if meta is not None:
        if meta.get("stage_a_pii_restore_active") is True:
            return True
        tenant_policy: Final = as_str_mapping(meta.get("tenant_privacy_policy"))
        if tenant_policy is not None and tenant_policy.get("allow_ui_restore") is False:
            return False

    callbacks: Final[Sequence[object]] = (
        as_object_list(getattr(litellm.logging_callback_manager, "_custom_loggers", None)) or ()
    )
    _ = proxy_logging_obj
    for cb in callbacks:
        if not has_attributes(cb, _PresidioFilterGuard, "_config", "filters_deployments_for"):
            continue
        cfg = cb._config  # pyright: ignore[reportPrivateUsage]  # inspects registered callback configuration
        if cfg is None:
            continue
        if has_attributes(cfg, _HasAllowUiRestore, "allow_ui_restore") and cfg.allow_ui_restore is False:
            return False
        if cb.filters_deployments_for(data):
            return True
    return meta is not None and meta.get("pii_replace") is True


def enforce_stage_a_resolved_pre_call(
    *,
    route_type: str,
    data: object,
    llm_router: object = None,
    proxy_logging_obj: object = None,
    general_settings: object = None,
    headers: object = None,
) -> None:
    if route_type not in _STAGE_A_ROUTES:
        return
    if not is_stage_a_enabled(data, general_settings, headers):
        return
    if not is_str_keyed_dict(data):
        return
    if data.get("_stage_a_raw_checked") is not True:
        enforce_stage_a_raw_body_precheck(
            route_type=route_type,
            data=data,
            general_settings=general_settings,
            headers=headers,
        )

    gs_map: Final = as_str_mapping(general_settings)
    schema_spec: Final = _extract_schema_spec(route_type, data)
    if schema_spec is not None:
        if not _target_supports_json_schema(data, llm_router):
            raise_stage_a_http_error(
                code="structured_output_capability_unsupported",
                message="Target model deployment does not support strict structured JSON Schema output",
                param=schema_spec.source_param,
            )
        if schema_spec.strict and data.get("stream") is True and _is_pii_ui_restoration_active(data, proxy_logging_obj):
            meta: Final = as_str_mapping(data.get("metadata"))
            opted_in: Final = (meta is not None and meta.get("stage_a_buffered_schema_validation") is True) or (
                header_lookup(headers, "x-litellm-buffered-schema-validation") in _TRUTHY_HEADER_VALUES
            )
            allowed: Final = (gs_map is None or gs_map.get("allow_buffered_schema_validation", True) is not False) and (
                meta is None or meta.get("allow_buffered_schema_validation") is not False
            )
            if not (opted_in and allowed):
                raise_stage_a_http_error(
                    code="schema_restore_buffering_required",
                    message=(
                        "Streaming strict JSON Schema with active PII restoration requires "
                        "explicitly authorized buffered schema validation mode"
                    ),
                    param=schema_spec.source_param,
                )
            data["_stage_a_buffered_schema"] = True  # rebind-ok: enables explicitly authorized buffered mode
        data["_stage_a_schema_spec"] = schema_spec  # rebind-ok: passes parsed schema to response/stream guard

    enforce_stage_a_reasoning_pre_call(
        route_type=route_type,
        data=data,
        llm_router=llm_router,
        general_settings=gs_map,
    )
    _ = _EMPTY_STR_SET

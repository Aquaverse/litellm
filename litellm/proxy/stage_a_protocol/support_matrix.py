from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Never, Protocol

from fastapi import HTTPException

from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping

_TRUE_STRINGS: Final[frozenset[str]] = frozenset({"true", "1", "yes"})

STAGE_A_CHAT_SUPPORTED_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
        "seed",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "reasoning_effort",
        "thinking",
        "user",
        "metadata",
        "extra_body",
    }
)

STAGE_A_RESPONSES_SUPPORTED_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "model",
        "input",
        "instructions",
        "stream",
        "temperature",
        "top_p",
        "max_output_tokens",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "text",
        "reasoning",
        "include",
        "truncation",
        "store",
        "previous_response_id",
        "user",
        "metadata",
        "extra_body",
    }
)

STAGE_A_ALLOWED_EXTRA_BODY_KEYS: Final[frozenset[str]] = frozenset(
    {"records", "positions", "holdings", "stage_a_options"}
)

STAGE_A_INTERNAL_PROXY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "litellm_call_id",
        "litellm_logging_obj",
        "litellm_trace_id",
        "litellm_metadata",
        "proxy_server_request",
        "user_api_key_dict",
        "requester_metadata",
        "_stage_a_protocol_active",
        "_stage_a_raw_checked",
        "_stage_a_schema_spec",
        "_stage_a_buffered_schema",
        "_litellm_client_requested_model",
        "_raw_catalog_routing_inputs",
        "_litellm_skip_openai_stream_done",
        "_litellm_raw_sse_stream",
        "_litellm_strip_stream_usage",
        "drop_params",
        "deployment",
        "model_info",
    }
)

STAGE_A_HOSTED_SERVER_TOOL_TYPES: Final[frozenset[str]] = frozenset(
    {
        "web_search",
        "web_search_preview",
        "web_search_preview_2025_03_11",
        "file_search",
        "code_interpreter",
        "computer_use_preview",
        "computer",
        "mcp",
        "image_generation",
        "local_shell",
    }
)

STAGE_A_ALLOWED_RESPONSES_INCLUDES: Final[frozenset[str]] = frozenset(
    {"reasoning.encrypted_content", "message.output_text.logprobs"}
)

STAGE_A_ERROR_CATALOG: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "unsupported_parameter": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Parameter is not in the Stage A public allowlist.",
            }
        ),
        "stateful_responses_unsupported": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Stateful /v1/responses parameters such as store:true and previous_response_id are disabled.",
            }
        ),
        "silent_drop_params_prohibited": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Silent parameter dropping via drop_params or additional_drop_params is prohibited.",
            }
        ),
        "hosted_server_tool_unsupported_in_stage_a": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Server-hosted tool types are deferred to Stage C.",
            }
        ),
        "invalid_response_format": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Structured output schema definition is invalid.",
            }
        ),
        "structured_output_capability_unsupported": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Target model does not support strict JSON Schema outputs.",
            }
        ),
        "schema_restore_buffering_required": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Streaming strict JSON Schema with active PII restoration requires explicit buffered mode.",
            }
        ),
        "schema_post_restore_validation_failed": MappingProxyType(
            {
                "http_status": 422,
                "error_type": "invalid_response_schema_error",
                "retryable": False,
                "description": "Post-restoration output violated strict JSON Schema constraints.",
            }
        ),
        "invalid_reasoning_parameter": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Reasoning control parameter value or shape is invalid.",
            }
        ),
        "reasoning_ciphertext_unverifiable": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Opaque encrypted_content or reasoning signature lacks valid gateway provenance.",
            }
        ),
        "reasoning_provider_incompatible": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Encrypted reasoning cannot cross incompatible providers, boundaries, or recipients.",
            }
        ),
        "reasoning_signature_tampered": MappingProxyType(
            {
                "http_status": 400,
                "error_type": "invalid_request_error",
                "retryable": False,
                "description": "Reasoning ciphertext or provenance signature failed integrity verification.",
            }
        ),
        "stream_splicing_blocked": MappingProxyType(
            {
                "http_status": 502,
                "error_type": "upstream_stream_error",
                "retryable": False,
                "description": "Mid-stream fallback splicing after partial output delivery is prohibited.",
            }
        ),
        "stream_interrupted": MappingProxyType(
            {
                "http_status": 502,
                "error_type": "upstream_stream_error",
                "retryable": False,
                "description": "Upstream stream terminated unexpectedly before completion.",
            }
        ),
    }
)


@dataclass(frozen=True, slots=True)
class StageASchemaSpec:
    strict: bool
    name: str
    schema: Mapping[str, object]
    source_param: str


class _HasHeaderItems(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


def header_lookup(headers: object, target_name: str) -> str:
    if headers is None:
        return ""
    hdr_map: Final = as_str_mapping(headers)
    if hdr_map is not None:
        for key, val in hdr_map.items():
            if key.lower() == target_name:
                return str(val).strip().lower()
        return ""
    if not has_attributes(headers, _HasHeaderItems, "items"):
        return ""
    for key_obj, val_obj in headers.items():
        if str(key_obj).lower() == target_name:
            return str(val_obj).strip().lower()
    return ""


def is_stage_a_enabled(
    data: object = None,
    general_settings: object = None,
    headers: object = None,
) -> bool:
    data_map: Final = as_str_mapping(data)
    if data_map is not None and data_map.get("_stage_a_protocol_active") is True:
        return True
    gs_map: Final = as_str_mapping(general_settings)
    if gs_map is not None and gs_map.get("stage_a_protocol_convergence") is True:
        return True
    if os.getenv("LITELLM_STAGE_A_PROTOCOL_CONVERGENCE", "").strip().lower() in _TRUE_STRINGS:
        return True
    if header_lookup(headers, "x-litellm-stage-a-protocol") in _TRUE_STRINGS:
        return True
    if data_map is not None:
        meta: Final = as_str_mapping(data_map.get("metadata"))
        if meta is not None and meta.get("stage_a_protocol") is True:
            return True
    return False


def get_stage_a_support_matrix() -> Mapping[str, object]:
    return MappingProxyType(
        {
            "stage": "A",
            "stateless_responses": True,
            "chat_completions": MappingProxyType(
                {
                    "route": "/v1/chat/completions",
                    "supported_params": tuple(sorted(STAGE_A_CHAT_SUPPORTED_PARAMS)),
                    "rejected_params": ("store", "previous_response_id", "drop_params", "additional_drop_params"),
                    "tool_execution": "caller_executed_only",
                    "hosted_server_tools": False,
                }
            ),
            "responses": MappingProxyType(
                {
                    "route": "/v1/responses",
                    "stateless_enforced": True,
                    "pinned_defaults": MappingProxyType({"store": False}),
                    "supported_params": tuple(sorted(STAGE_A_RESPONSES_SUPPORTED_PARAMS)),
                    "rejected_stateless_violations": (
                        "store=true",
                        "previous_response_id",
                        "background=true",
                        "conversation",
                    ),
                    "allowed_include": tuple(sorted(STAGE_A_ALLOWED_RESPONSES_INCLUDES)),
                    "tool_execution": "caller_executed_only",
                    "hosted_server_tools": False,
                }
            ),
            "errors": MappingProxyType({k: dict(v) for k, v in STAGE_A_ERROR_CATALOG.items()}),
        }
    )


def raise_stage_a_http_error(
    *,
    code: str,
    message: str,
    param: str | None = None,
    status_code: int | None = None,
) -> Never:
    entry: Final = STAGE_A_ERROR_CATALOG.get(code)
    resolved_status: Final = (
        status_code
        if status_code is not None
        else (int(raw_s) if entry is not None and isinstance((raw_s := entry.get("http_status")), int) else 400)
    )
    error_type: Final = str(entry.get("error_type") if entry is not None else "invalid_request_error")
    raise HTTPException(
        status_code=resolved_status,
        detail={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )

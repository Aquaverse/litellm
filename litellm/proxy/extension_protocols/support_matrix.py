"""Published capability matrix and error catalog for /v1/messages and /v1/embeddings."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final, Never, Protocol

from fastapi import HTTPException

from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import ProxyException

_TRUE_STRINGS: Final[frozenset[str]] = frozenset({"true", "1", "yes"})

ANTHROPIC_MESSAGES_SUPPORTED_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "system",
        "stream",
        "stop_sequences",
        "temperature",
        "top_p",
        "top_k",
        "tools",
        "tool_choice",
        "thinking",
        "metadata",
        "service_tier",
    }
)

ANTHROPIC_SUPPORTED_SYSTEM_BLOCK_TYPES: Final[frozenset[str]] = frozenset({"text"})

ANTHROPIC_SUPPORTED_CONTENT_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {
        "text",
        "image",
        "document",
        "tool_use",
        "tool_result",
        "thinking",
        "redacted_thinking",
    }
)

ANTHROPIC_HOSTED_SERVER_TOOL_TYPES: Final[frozenset[str]] = frozenset(
    {
        "bash_20250124",
        "bash_20241022",
        "text_editor_20250124",
        "text_editor_20250429",
        "text_editor_20241022",
        "computer_20241022",
        "computer_20250124",
        "web_search_20250305",
        "mcp",
        "code_execution_20250522",
    }
)

EMBEDDINGS_SUPPORTED_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "model",
        "input",
        "dimensions",
        "encoding_format",
        "user",
        "metadata",
    }
)

EMBEDDINGS_SUPPORTED_ENCODING_FORMATS: Final[frozenset[str]] = frozenset({"float", "base64"})

EXTENSION_PROTOCOL_INTERNAL_PROXY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "litellm_call_id",
        "litellm_logging_obj",
        "litellm_trace_id",
        "litellm_metadata",
        "proxy_server_request",
        "user_api_key_dict",
        "requester_metadata",
        "_extension_protocol_active",
        "_extension_protocol_raw_checked",
        "_litellm_client_requested_model",
        "_raw_catalog_routing_inputs",
        "_litellm_skip_openai_stream_done",
        "_litellm_raw_sse_stream",
        "_litellm_strip_stream_usage",
        "deployment",
        "model_info",
    }
)


def _error_entry(
    http_status: int,
    error_type: str,
    retryable: bool,
    description: str,
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "http_status": http_status,
            "error_type": error_type,
            "retryable": retryable,
            "description": description,
        }
    )


EXTENSION_PROTOCOL_ERROR_CATALOG: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "unsupported_parameter": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Parameter is not in the extension protocol allowlist.",
        ),
        "silent_drop_params_prohibited": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Silent parameter dropping via drop_params or additional_drop_params is prohibited.",
        ),
        "invalid_anthropic_system": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Anthropic top-level system prompt must be a string or list of text blocks.",
        ),
        "invalid_anthropic_message": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Anthropic message item does not conform to role and content block rules.",
        ),
        "unsupported_content_block": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Content block type is outside the supported Anthropic Messages block matrix.",
        ),
        "invalid_tool_definition": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Tool definition or tool_use block does not conform to Anthropic contract.",
        ),
        "hosted_server_tool_unsupported": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Provider-hosted server tool types are not admitted on /v1/messages.",
        ),
        "invalid_tool_result_block": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Anthropic tool_result block failed validation or tool_use_id correlation.",
        ),
        "stream_splicing_blocked": _error_entry(
            502,
            "api_error",
            False,
            "Cross-attempt fallback splicing after initial SSE event delivery is prohibited.",
        ),
        "stream_interrupted": _error_entry(
            502,
            "api_error",
            False,
            "Upstream Anthropic SSE stream terminated before message_stop.",
        ),
        "invalid_embedding_input": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Embedding input must be a non-empty string or non-empty list of non-empty strings.",
        ),
        "unverified_embedding_input_structure": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Token ID arrays and unverified structured inputs are rejected before upstream send.",
        ),
        "embedding_capability_unsupported": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Target deployment does not support embeddings execution.",
        ),
        "unsupported_embedding_dimensions": _error_entry(
            400,
            "invalid_request_error",
            False,
            "Requested embedding dimensions parameter or value is unsupported by the target model.",
        ),
    }
)


class _HasHeaderItems(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


class AnthropicMidStreamError(Exception):
    """Exception carrying native Anthropic SSE error metadata after headers are sent."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = 502,
        error_type: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.code: Final = code
        self.message: Final = message
        self.status_code: Final = status_code
        self.type: Final = error_type
        self.provider_specific_fields: Final[dict[str, object]] = {  # mutable-ok: ProxyException expects dict
            "error_code": code,
            "retryable": False,
        }


def header_lookup(headers: object, target_name: str) -> str:
    """Read a header case-insensitively as a stripped lowercase string."""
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


def is_extension_protocol_enabled(
    data: object = None,
    general_settings: object = None,
    headers: object = None,
) -> bool:
    """Return whether Stage B extension protocol strict checks are active for this request."""
    data_map: Final = as_str_mapping(data)
    if data_map is not None and data_map.get("_extension_protocol_active") is True:
        return True
    gs_map: Final = as_str_mapping(general_settings)
    if gs_map is not None and (
        gs_map.get("extension_protocol_convergence") is True or gs_map.get("stage_b_protocol_convergence") is True
    ):
        return True
    if os.getenv("LITELLM_EXTENSION_PROTOCOL_CONVERGENCE", "").strip().lower() in _TRUE_STRINGS:
        return True
    if header_lookup(headers, "x-litellm-extension-protocol") in _TRUE_STRINGS:
        return True
    if data_map is not None:
        meta: Final = as_str_mapping(data_map.get("metadata"))
        if meta is not None and meta.get("extension_protocol") is True:
            return True
    return False


def get_extension_protocol_support_matrix() -> Mapping[str, object]:
    """Return the immutable field, block, and error compatibility matrix for M-04 and M-35.B."""
    return MappingProxyType(
        {
            "anthropic_messages": MappingProxyType(
                {
                    "route": "/v1/messages",
                    "supported_params": tuple(sorted(ANTHROPIC_MESSAGES_SUPPORTED_PARAMS)),
                    "rejected_params": ("drop_params", "additional_drop_params", "response_format", "store"),
                    "system_block_types": tuple(sorted(ANTHROPIC_SUPPORTED_SYSTEM_BLOCK_TYPES)),
                    "content_block_types": tuple(sorted(ANTHROPIC_SUPPORTED_CONTENT_BLOCK_TYPES)),
                    "rejected_hosted_tools": tuple(sorted(ANTHROPIC_HOSTED_SERVER_TOOL_TYPES)),
                    "native_sse_error_event": True,
                    "cross_attempt_splicing_allowed": False,
                }
            ),
            "embeddings": MappingProxyType(
                {
                    "route": "/v1/embeddings",
                    "supported_params": tuple(sorted(EMBEDDINGS_SUPPORTED_PARAMS)),
                    "supported_encoding_formats": tuple(sorted(EMBEDDINGS_SUPPORTED_ENCODING_FORMATS)),
                    "input_types": ("str", "list[str]"),
                    "rejected_input_types": ("list[int]", "list[list[int]]", "dict"),
                    "capability_precheck": True,
                }
            ),
            "errors": MappingProxyType(
                {k: MappingProxyType(dict(v)) for k, v in EXTENSION_PROTOCOL_ERROR_CATALOG.items()}
            ),
        }
    )


def _resolved_catalog_error(code: str, status_code: int | None) -> tuple[int, str]:
    entry: Final = EXTENSION_PROTOCOL_ERROR_CATALOG.get(code)
    raw_status: Final = entry.get("http_status") if entry is not None else None
    resolved_status: Final = (
        status_code if status_code is not None else (raw_status if isinstance(raw_status, int) else 400)
    )
    error_type: Final = str(entry.get("error_type") if entry is not None else "invalid_request_error")
    return resolved_status, error_type


def raise_anthropic_protocol_error(
    *,
    code: str,
    message: str,
    param: str | None = None,
    status_code: int | None = None,
) -> Never:
    """Raise a ProxyException that formats into Anthropic's native JSON error envelope."""
    resolved_status, error_type = _resolved_catalog_error(code, status_code)
    raise ProxyException(
        message=message,
        type=error_type,
        param=param,
        code=resolved_status,
        provider_specific_fields={"error_code": code, "retryable": False},
    )


def raise_embeddings_protocol_error(
    *,
    code: str,
    message: str,
    param: str | None = None,
    status_code: int | None = None,
) -> Never:
    """Raise an HTTPException with deterministic machine-readable error payload."""
    resolved_status, error_type = _resolved_catalog_error(code, status_code)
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

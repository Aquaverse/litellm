"""Stage B extension protocol enforcement for /v1/messages and /v1/embeddings."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Protocol

from litellm.litellm_core_utils.attribute_shapes import has_attributes

from .anthropic_guard import (
    enforce_anthropic_raw_precheck,
    enforce_anthropic_resolved_pre_call,
    wrap_anthropic_sse_stream,
)
from .embeddings_guard import (
    enforce_embeddings_raw_precheck,
    enforce_embeddings_resolved_pre_call,
)
from .support_matrix import (
    AnthropicMidStreamError,
    get_extension_protocol_support_matrix,
    is_extension_protocol_enabled,
)

__all__ = (
    "AnthropicMidStreamError",
    "enforce_extension_protocol_raw_precheck",
    "enforce_extension_protocol_resolved_pre_call",
    "get_extension_protocol_support_matrix",
    "is_extension_protocol_enabled",
    "maybe_wrap_anthropic_sse_stream",
)


class _AsyncStreamProtocol(Protocol):
    def __aiter__(self) -> AsyncIterator[object]: ...


def enforce_extension_protocol_raw_precheck(
    *,
    route_type: str,
    data: object,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Validate raw request payloads for supported extension protocols prior to dispatch."""
    if route_type == "anthropic_messages":
        enforce_anthropic_raw_precheck(data, general_settings=general_settings, headers=headers)
    elif route_type == "aembedding":
        enforce_embeddings_raw_precheck(data, general_settings=general_settings, headers=headers)


def enforce_extension_protocol_resolved_pre_call(
    *,
    route_type: str,
    data: object,
    llm_router: object = None,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Enforce model capability compatibility and M-04/M-35.B invariants pre-call."""
    if route_type == "anthropic_messages":
        enforce_anthropic_resolved_pre_call(data, general_settings=general_settings, headers=headers)
    elif route_type == "aembedding":
        enforce_embeddings_resolved_pre_call(
            data,
            llm_router=llm_router,
            general_settings=general_settings,
            headers=headers,
        )


def maybe_wrap_anthropic_sse_stream(
    *,
    response: object,
    request_data: Mapping[str, object],
    general_settings: object = None,
) -> object:
    """Wrap Anthropic SSE stream with anti-splicing and error-termination checks when active."""
    if not is_extension_protocol_enabled(request_data, general_settings):
        return response
    if not has_attributes(response, _AsyncStreamProtocol, "__aiter__"):
        return response
    return wrap_anthropic_sse_stream(response, request_data)

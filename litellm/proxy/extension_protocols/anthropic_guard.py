"""Anthropic /v1/messages contract validation and SSE anti-splicing guard (M-04)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded

from .support_matrix import (
    ANTHROPIC_HOSTED_SERVER_TOOL_TYPES,
    ANTHROPIC_MESSAGES_SUPPORTED_PARAMS,
    ANTHROPIC_SUPPORTED_CONTENT_BLOCK_TYPES,
    ANTHROPIC_SUPPORTED_SYSTEM_BLOCK_TYPES,
    EXTENSION_PROTOCOL_INTERNAL_PROXY_KEYS,
    AnthropicMidStreamError,
    is_extension_protocol_enabled,
    raise_anthropic_protocol_error,
)

_IMAGE_MEDIA_TYPES: Final[frozenset[str]] = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_DOC_SOURCE_TYPES: Final[frozenset[str]] = frozenset({"base64", "text", "content", "url"})
_TEXT_BLOCK_KEYS: Final[frozenset[str]] = frozenset({"type", "text", "cache_control", "citations"})
_IMAGE_BLOCK_KEYS: Final[frozenset[str]] = frozenset({"type", "source", "cache_control"})
_DOCUMENT_BLOCK_KEYS: Final[frozenset[str]] = frozenset(
    {"type", "source", "content", "title", "context", "citations", "cache_control"}
)
_TOOL_USE_BLOCK_KEYS: Final[frozenset[str]] = frozenset({"type", "id", "name", "input", "cache_control"})
_TOOL_RESULT_BLOCK_KEYS: Final[frozenset[str]] = frozenset(
    {"type", "tool_use_id", "content", "is_error", "cache_control"}
)
_THINKING_BLOCK_KEYS: Final[frozenset[str]] = frozenset({"type", "thinking", "signature"})
_REDACTED_THINKING_KEYS: Final[frozenset[str]] = frozenset({"type", "data"})
_MESSAGE_ALLOWED_KEYS: Final[frozenset[str]] = frozenset({"role", "content"})
_SYSTEM_BLOCK_ALLOWED_KEYS: Final[frozenset[str]] = frozenset({"type", "text", "cache_control", "citations"})
_TOOL_DEF_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {"type", "name", "description", "input_schema", "cache_control"}
)
_START_OR_CONTENT_EVENTS: Final[frozenset[str]] = frozenset(
    {"message_start", "content_block_start", "content_block_delta", "message_delta"}
)
_TERMINAL_EVENTS: Final[frozenset[str]] = frozenset({"message_stop", "error"})
_OBJ_MAPPING: Final = TypeAdapter(Mapping[str, object])


class _SupportsModelDump(Protocol):
    def model_dump(self, *, mode: str = "json", exclude_none: bool = True) -> object: ...


def _is_non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _as_int_value(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _reject_unknown_keys(
    mapping: Mapping[str, object],
    allowed: frozenset[str],
    *,
    scope_name: str,
    param_prefix: str,
    code: str = "unsupported_parameter",
) -> None:
    unknown: Final = tuple(sorted(k for k in mapping if k not in allowed))
    if unknown:
        first: Final = unknown[0]
        full_param: Final = f"{param_prefix}.{first}" if param_prefix else first
        raise_anthropic_protocol_error(
            code=code,
            message=f"Unsupported field '{first}' in {scope_name}",
            param=full_param,
        )


def _validate_system_prompt(system_raw: object) -> None:
    if system_raw is None or isinstance(system_raw, str):
        return
    blocks: Final = as_object_list(system_raw)
    if blocks is None or not blocks:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_system",
            message="Parameter 'system' must be a string or a non-empty list of text blocks",
            param="system",
        )
    for idx, raw_blk in enumerate(blocks):
        blk = as_str_mapping(raw_blk)
        if blk is None:
            raise_anthropic_protocol_error(
                code="invalid_anthropic_system",
                message=f"System block at index {idx} must be a JSON object",
                param=f"system[{idx}]",
            )
        _reject_unknown_keys(
            blk,
            _SYSTEM_BLOCK_ALLOWED_KEYS,
            scope_name=f"system[{idx}]",
            param_prefix=f"system[{idx}]",
            code="invalid_anthropic_system",
        )
        blk_type = blk.get("type")
        if blk_type not in ANTHROPIC_SUPPORTED_SYSTEM_BLOCK_TYPES or not isinstance(blk.get("text"), str):
            raise_anthropic_protocol_error(
                code="invalid_anthropic_system",
                message=f"System block at index {idx} must have type='text' and string text",
                param=f"system[{idx}]",
            )


def _validate_text_block(blk: Mapping[str, object], *, param_prefix: str) -> None:
    _reject_unknown_keys(
        blk,
        _TEXT_BLOCK_KEYS,
        scope_name="text block",
        param_prefix=param_prefix,
        code="unsupported_content_block",
    )
    if not isinstance(blk.get("text"), str):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic text block requires string 'text'",
            param=f"{param_prefix}.text",
        )


def _validate_image_block(blk: Mapping[str, object], *, param_prefix: str) -> None:
    _reject_unknown_keys(
        blk,
        _IMAGE_BLOCK_KEYS,
        scope_name="image block",
        param_prefix=param_prefix,
        code="unsupported_content_block",
    )
    src: Final = as_str_mapping(blk.get("source"))
    if src is None:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic image block requires an object 'source'",
            param=f"{param_prefix}.source",
        )
    src_type: Final = src.get("type")
    if src_type == "base64":
        if src.get("media_type") not in _IMAGE_MEDIA_TYPES or not _is_non_empty_str(src.get("data")):
            raise_anthropic_protocol_error(
                code="invalid_anthropic_message",
                message="Image base64 source requires valid media_type and non-empty base64 data",
                param=f"{param_prefix}.source",
            )
        return
    if src_type == "url" and _is_non_empty_str(src.get("url")):
        return
    raise_anthropic_protocol_error(
        code="invalid_anthropic_message",
        message="Anthropic image source must be type='base64' or type='url'",
        param=f"{param_prefix}.source",
    )


def _validate_document_block(blk: Mapping[str, object], *, param_prefix: str) -> None:
    _reject_unknown_keys(
        blk,
        _DOCUMENT_BLOCK_KEYS,
        scope_name="document block",
        param_prefix=param_prefix,
        code="unsupported_content_block",
    )
    src: Final = as_str_mapping(blk.get("source"))
    if src is None:
        if _is_non_empty_str(blk.get("content")) or as_object_list(blk.get("content")) is not None:
            return
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic document block requires 'source' or structured 'content'",
            param=f"{param_prefix}.source",
        )
    src_type: Final = src.get("type")
    if src_type not in _DOC_SOURCE_TYPES:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message=f"Unsupported document source type '{src_type}'",
            param=f"{param_prefix}.source.type",
        )
    if src_type == "url" and not _is_non_empty_str(src.get("url")):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Document url source requires non-empty 'url'",
            param=f"{param_prefix}.source.url",
        )
    if src_type in {"base64", "text"} and not _is_non_empty_str(src.get("data")):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message=f"Document '{src_type}' source requires non-empty 'data'",
            param=f"{param_prefix}.source.data",
        )


def _validate_tool_use_block(
    blk: Mapping[str, object],
    *,
    param_prefix: str,
    seen_tool_use_ids: set[str],  # mutable-ok: accumulates declared assistant tool_use ids
) -> None:
    _reject_unknown_keys(
        blk,
        _TOOL_USE_BLOCK_KEYS,
        scope_name="tool_use block",
        param_prefix=param_prefix,
        code="invalid_tool_definition",
    )
    tool_id: Final = blk.get("id")
    tool_name: Final = blk.get("name")
    tool_input: Final = blk.get("input")
    if not _is_non_empty_str(tool_id) or not _is_non_empty_str(tool_name):
        raise_anthropic_protocol_error(
            code="invalid_tool_definition",
            message="Anthropic tool_use block requires non-empty 'id' and 'name'",
            param=param_prefix,
        )
    if not is_str_keyed_dict(tool_input):
        raise_anthropic_protocol_error(
            code="invalid_tool_definition",
            message="Anthropic tool_use 'input' must be a JSON object rather than serialized arguments",
            param=f"{param_prefix}.input",
        )
    if isinstance(tool_id, str):
        seen_tool_use_ids.add(tool_id)


def _validate_tool_result_inner_item(item: object, *, item_param: str) -> None:
    if isinstance(item, str):
        return
    blk: Final = as_str_mapping(item)
    if blk is None:
        raise_anthropic_protocol_error(
            code="invalid_tool_result_block",
            message="Each item inside tool_result content must be a block object or string",
            param=item_param,
        )
    blk_type: Final = blk.get("type")
    if blk_type is None:
        return
    if blk_type == "text":
        _validate_text_block(blk, param_prefix=item_param)
        return
    if blk_type == "image":
        _validate_image_block(blk, param_prefix=item_param)
        return
    if blk_type == "document":
        _validate_document_block(blk, param_prefix=item_param)
        return
    raise_anthropic_protocol_error(
        code="invalid_tool_result_block",
        message=f"Unsupported block type '{blk_type}' inside tool_result.content",
        param=item_param,
    )


def _validate_tool_result_block(
    blk: Mapping[str, object],
    *,
    param_prefix: str,
    seen_tool_use_ids: frozenset[str],
) -> None:
    _reject_unknown_keys(
        blk,
        _TOOL_RESULT_BLOCK_KEYS,
        scope_name="tool_result block",
        param_prefix=param_prefix,
        code="invalid_tool_result_block",
    )
    use_id: Final = blk.get("tool_use_id")
    if not isinstance(use_id, str) or not use_id.strip():
        raise_anthropic_protocol_error(
            code="invalid_tool_result_block",
            message="Anthropic tool_result block requires non-empty 'tool_use_id'",
            param=f"{param_prefix}.tool_use_id",
        )
    if seen_tool_use_ids and use_id not in seen_tool_use_ids:
        raise_anthropic_protocol_error(
            code="invalid_tool_result_block",
            message=f"tool_result.tool_use_id '{use_id}' does not match any preceding assistant tool_use id",
            param=f"{param_prefix}.tool_use_id",
        )
    is_err: Final = blk.get("is_error")
    if is_err is not None and not isinstance(is_err, bool):
        raise_anthropic_protocol_error(
            code="invalid_tool_result_block",
            message="tool_result.is_error must be a boolean",
            param=f"{param_prefix}.is_error",
        )
    inner: Final = blk.get("content")
    if inner is None or isinstance(inner, str) or as_str_mapping(inner) is not None:
        return
    inner_items: Final = as_object_list(inner)
    if inner_items is None:
        raise_anthropic_protocol_error(
            code="invalid_tool_result_block",
            message="tool_result.content must be a string, structured dict, or list of content blocks",
            param=f"{param_prefix}.content",
        )
    for sub_idx, sub_item in enumerate(inner_items):
        _validate_tool_result_inner_item(sub_item, item_param=f"{param_prefix}.content[{sub_idx}]")


def _validate_thinking_block(blk: Mapping[str, object], *, param_prefix: str) -> None:
    _reject_unknown_keys(
        blk,
        _THINKING_BLOCK_KEYS,
        scope_name="thinking block",
        param_prefix=param_prefix,
        code="unsupported_content_block",
    )
    if not isinstance(blk.get("thinking"), str) or not _is_non_empty_str(blk.get("signature")):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic thinking block requires string 'thinking' and non-empty 'signature'",
            param=param_prefix,
        )


def _validate_redacted_thinking_block(blk: Mapping[str, object], *, param_prefix: str) -> None:
    _reject_unknown_keys(
        blk,
        _REDACTED_THINKING_KEYS,
        scope_name="redacted_thinking block",
        param_prefix=param_prefix,
        code="unsupported_content_block",
    )
    if not _is_non_empty_str(blk.get("data")):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic redacted_thinking block requires non-empty string 'data'",
            param=f"{param_prefix}.data",
        )


def _validate_content_block(
    raw_blk: object,
    *,
    role: str,
    param_prefix: str,
    seen_tool_use_ids: set[str],  # mutable-ok: accumulates assistant tool_use ids across turns
) -> None:
    blk: Final = as_str_mapping(raw_blk)
    if blk is None:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Each Anthropic content block must be a JSON object",
            param=param_prefix,
        )
    btype: Final = blk.get("type")
    if not isinstance(btype, str) or btype not in ANTHROPIC_SUPPORTED_CONTENT_BLOCK_TYPES:
        raise_anthropic_protocol_error(
            code="unsupported_content_block",
            message=f"Content block type '{btype}' is not in the supported Anthropic /v1/messages matrix",
            param=f"{param_prefix}.type",
        )
    if btype == "text":
        _validate_text_block(blk, param_prefix=param_prefix)
    elif btype == "image":
        _validate_image_block(blk, param_prefix=param_prefix)
    elif btype == "document":
        _validate_document_block(blk, param_prefix=param_prefix)
    elif btype == "tool_use":
        if role != "assistant":
            raise_anthropic_protocol_error(
                code="invalid_anthropic_message",
                message="tool_use content blocks are only valid in assistant messages",
                param=param_prefix,
            )
        _validate_tool_use_block(blk, param_prefix=param_prefix, seen_tool_use_ids=seen_tool_use_ids)
    elif btype == "tool_result":
        if role != "user":
            raise_anthropic_protocol_error(
                code="invalid_anthropic_message",
                message="tool_result content blocks are only valid in user messages",
                param=param_prefix,
            )
        _validate_tool_result_block(blk, param_prefix=param_prefix, seen_tool_use_ids=frozenset(seen_tool_use_ids))
    elif btype == "thinking":
        _validate_thinking_block(blk, param_prefix=param_prefix)
    elif btype == "redacted_thinking":
        _validate_redacted_thinking_block(blk, param_prefix=param_prefix)


def _validate_single_message(
    raw_msg: object,
    *,
    msg_idx: int,
    seen_tool_use_ids: set[str],  # mutable-ok: accumulates assistant tool_use ids across turns
) -> None:
    msg: Final = as_str_mapping(raw_msg)
    if msg is None:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message=f"Message at index {msg_idx} must be a JSON object",
            param=f"messages[{msg_idx}]",
        )
    _reject_unknown_keys(
        msg,
        _MESSAGE_ALLOWED_KEYS,
        scope_name=f"messages[{msg_idx}]",
        param_prefix=f"messages[{msg_idx}]",
        code="invalid_anthropic_message",
    )
    role: Final = msg.get("role")
    if role == "system":
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Anthropic /v1/messages requires top-level 'system' instead of role='system' inside messages",
            param=f"messages[{msg_idx}].role",
        )
    if role not in {"user", "assistant"}:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message=f"Message role '{role}' is invalid; expected 'user' or 'assistant'",
            param=f"messages[{msg_idx}].role",
        )
    role_str: Final = "user" if role == "user" else "assistant"
    content: Final = msg.get("content")
    if isinstance(content, str):
        return
    blocks: Final = as_object_list(content)
    if blocks is None or not blocks:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message=f"messages[{msg_idx}].content must be a string or non-empty list of content blocks",
            param=f"messages[{msg_idx}].content",
        )
    for blk_idx, raw_blk in enumerate(blocks):
        _validate_content_block(
            raw_blk,
            role=role_str,
            param_prefix=f"messages[{msg_idx}].content[{blk_idx}]",
            seen_tool_use_ids=seen_tool_use_ids,
        )


def _validate_messages_list(messages_raw: object) -> None:
    messages: Final = as_object_list(messages_raw)
    if messages is None or not messages:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Parameter 'messages' must be a non-empty list of Anthropic message objects",
            param="messages",
        )
    seen_tool_use_ids: Final[set[str]] = set()  # mutable-ok: tracks declared tool_use ids for correlation
    for msg_idx, raw_msg in enumerate(messages):
        _validate_single_message(raw_msg, msg_idx=msg_idx, seen_tool_use_ids=seen_tool_use_ids)


def _validate_tools_and_choice(tools_raw: object, tool_choice_raw: object) -> None:
    declared_names: Final[set[str]] = set()  # mutable-ok: records declared tool names
    if tools_raw is not None:
        tools: Final = as_object_list(tools_raw)
        if tools is None:
            raise_anthropic_protocol_error(
                code="invalid_tool_definition",
                message="Parameter 'tools' must be a list of Anthropic tool definitions",
                param="tools",
            )
        for idx, raw_tool in enumerate(tools):
            tool = as_str_mapping(raw_tool)
            if tool is None:
                raise_anthropic_protocol_error(
                    code="invalid_tool_definition",
                    message=f"Tool definition at index {idx} must be a JSON object",
                    param=f"tools[{idx}]",
                )
            t_type = str(tool.get("type") or "").strip().lower()
            if t_type in ANTHROPIC_HOSTED_SERVER_TOOL_TYPES:
                raise_anthropic_protocol_error(
                    code="hosted_server_tool_unsupported",
                    message=f"Hosted server tool type '{t_type}' is not admitted on /v1/messages",
                    param=f"tools[{idx}].type",
                )
            if t_type == "function" or ("function" in tool and "input_schema" not in tool):
                raise_anthropic_protocol_error(
                    code="invalid_tool_definition",
                    message="OpenAI function-wrapped tool syntax is invalid on /v1/messages; provide 'name' and 'input_schema'",
                    param=f"tools[{idx}]",
                )
            if t_type and t_type != "custom":
                raise_anthropic_protocol_error(
                    code="invalid_tool_definition",
                    message=f"Unsupported Anthropic tool type '{t_type}'",
                    param=f"tools[{idx}].type",
                )
            _reject_unknown_keys(
                tool,
                _TOOL_DEF_ALLOWED_KEYS,
                scope_name=f"tools[{idx}]",
                param_prefix=f"tools[{idx}]",
                code="invalid_tool_definition",
            )
            name = tool.get("name")
            schema = as_str_mapping(tool.get("input_schema"))
            if not _is_non_empty_str(name) or schema is None or schema.get("type") != "object":
                raise_anthropic_protocol_error(
                    code="invalid_tool_definition",
                    message="Each Anthropic tool requires non-empty 'name' and object 'input_schema'",
                    param=f"tools[{idx}]",
                )
            if isinstance(name, str):
                declared_names.add(name)

    if tool_choice_raw is None:
        return
    choice: Final = as_str_mapping(tool_choice_raw)
    if choice is None or choice.get("type") not in {"auto", "any", "none", "tool"}:
        raise_anthropic_protocol_error(
            code="invalid_tool_definition",
            message="Parameter 'tool_choice' must be an object with type in {'auto', 'any', 'none', 'tool'}",
            param="tool_choice",
        )
    if choice.get("type") == "tool":
        target_name: Final = choice.get("name")
        if not _is_non_empty_str(target_name):
            raise_anthropic_protocol_error(
                code="invalid_tool_definition",
                message="tool_choice type='tool' requires a non-empty 'name'",
                param="tool_choice.name",
            )
        if declared_names and isinstance(target_name, str) and target_name not in declared_names:
            raise_anthropic_protocol_error(
                code="invalid_tool_definition",
                message=f"tool_choice.name '{target_name}' does not match any tool in 'tools'",
                param="tool_choice.name",
            )


def _validate_thinking_config(thinking_raw: object, max_tokens: int) -> None:
    if thinking_raw is None:
        return
    thinking: Final = as_str_mapping(thinking_raw)
    if thinking is None:
        raise_anthropic_protocol_error(
            code="unsupported_parameter",
            message="Parameter 'thinking' must be an object",
            param="thinking",
        )
    t_type: Final = thinking.get("type")
    if t_type not in {"enabled", "disabled", "adaptive"}:
        raise_anthropic_protocol_error(
            code="unsupported_parameter",
            message=f"Unsupported thinking.type '{t_type}'",
            param="thinking.type",
        )
    if t_type == "enabled":
        budget: Final = _as_int_value(thinking.get("budget_tokens"))
        if budget is None or budget < 1024 or budget >= max_tokens:
            raise_anthropic_protocol_error(
                code="unsupported_parameter",
                message="thinking.budget_tokens must be an integer >= 1024 and strictly less than max_tokens",
                param="thinking.budget_tokens",
            )


def enforce_anthropic_raw_precheck(
    data: object,
    *,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Validate raw /v1/messages requests strictly against M-04 before processing or upstream send."""
    if not is_extension_protocol_enabled(data, general_settings, headers):
        return
    if not is_str_keyed_dict(data):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Request body must be a JSON object",
        )
    if data.get("drop_params") is True or "drop_params" in data or "additional_drop_params" in data:
        bad_drop: Final = "additional_drop_params" if "additional_drop_params" in data else "drop_params"
        raise_anthropic_protocol_error(
            code="silent_drop_params_prohibited",
            message="Silent parameter dropping (drop_params / additional_drop_params) is prohibited on /v1/messages",
            param=bad_drop,
        )
    data["_extension_protocol_active"] = True  # rebind-ok: stamps validated Stage B extension mode on request dict
    data["_extension_protocol_raw_checked"] = True  # rebind-ok: marks raw precheck completed

    allowed: Final = ANTHROPIC_MESSAGES_SUPPORTED_PARAMS | EXTENSION_PROTOCOL_INTERNAL_PROXY_KEYS
    unknown: Final = tuple(sorted(k for k in data if k not in allowed))
    if unknown:
        raise_anthropic_protocol_error(
            code="unsupported_parameter",
            message=f"Unsupported parameter '{unknown[0]}' for Anthropic /v1/messages",
            param=unknown[0],
        )

    if not _is_non_empty_str(data.get("model")):
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Parameter 'model' must be a non-empty string",
            param="model",
        )
    max_tokens: Final = _as_int_value(data.get("max_tokens"))
    if max_tokens is None or max_tokens < 1:
        raise_anthropic_protocol_error(
            code="invalid_anthropic_message",
            message="Parameter 'max_tokens' is required and must be a positive integer",
            param="max_tokens",
        )
    stream_val: Final = data.get("stream")
    if stream_val is not None and not isinstance(stream_val, bool):
        raise_anthropic_protocol_error(
            code="unsupported_parameter",
            message="Parameter 'stream' must be a boolean",
            param="stream",
        )

    _validate_system_prompt(data.get("system"))
    _validate_messages_list(data.get("messages"))
    _validate_tools_and_choice(data.get("tools"), data.get("tool_choice"))
    _validate_thinking_config(data.get("thinking"), max_tokens)


def enforce_anthropic_resolved_pre_call(
    data: object,
    *,
    general_settings: object = None,
    headers: object = None,
) -> None:
    """Ensure /v1/messages resolved request preserves strict M-04 invariants before model dispatch."""
    if not is_extension_protocol_enabled(data, general_settings, headers):
        return
    data_map: Final = as_str_mapping(data)
    if data_map is None or data_map.get("_extension_protocol_raw_checked") is not True:
        enforce_anthropic_raw_precheck(data, general_settings=general_settings, headers=headers)
        return
    if data_map.get("drop_params") is True or "additional_drop_params" in data_map:
        raise_anthropic_protocol_error(
            code="silent_drop_params_prohibited",
            message="Silent parameter dropping is prohibited on /v1/messages",
            param="drop_params",
        )


@dataclass(frozen=True, slots=True)
class _SseEventObs:
    event_types: tuple[str, ...]
    origin_id: str
    has_fallback: bool


def _coerce_mapping(value: object) -> Mapping[str, object] | None:
    direct: Final = as_str_mapping(value)
    if direct is not None:
        return direct
    if has_attributes(value, _SupportsModelDump, "model_dump"):
        try:
            dumped: Final = value.model_dump(mode="json", exclude_none=True)
            return _OBJ_MAPPING.validate_python(dumped)
        except (ValidationError, ValueError, TypeError):
            return None
    return None


def _parse_sse_text_events(raw_text: str) -> tuple[str, ...]:
    events: Final[list[str]] = []  # mutable-ok: accumulates parsed event names in SSE text chunk
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("event:"):
            ev_name = stripped[6:].strip()
            if ev_name:
                events.append(ev_name)
        elif stripped.startswith("data:"):
            payload = stripped[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json_loaded(payload)
            except ValueError:
                continue
            parsed_map = as_str_mapping(parsed)
            if parsed_map is not None and isinstance(parsed_map.get("type"), str):
                events.append(str(parsed_map["type"]))
    return tuple(events)


def _observe_fallback(eff_hidden: Mapping[str, object] | None) -> bool:
    if eff_hidden is None:
        return False
    attempted: Final = as_object_list(eff_hidden.get("attempted_fallbacks"))
    return eff_hidden.get("fallback_model") is not None or (attempted is not None and len(attempted) > 0)


def _observe_origin_parts(eff_hidden: Mapping[str, object] | None, chunk_map: Mapping[str, object] | None) -> str:
    parts: Final = list[str]()
    if eff_hidden is not None:
        for key in ("model_id", "deployment_id", "api_base"):
            val = eff_hidden.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
    if chunk_map is not None:
        msg_map: Final = as_str_mapping(chunk_map.get("message"))
        if msg_map is not None and isinstance(msg_map.get("id"), str) and msg_map.get("id"):
            parts.append(str(msg_map["id"]))
    return "|".join(parts)


def _observe_chunk_events(chunk: object, chunk_map: Mapping[str, object] | None) -> tuple[str, ...]:
    if chunk_map is not None:
        ev_type: Final = chunk_map.get("type")
        return (ev_type,) if isinstance(ev_type, str) and ev_type else ()
    if isinstance(chunk, (bytes, bytearray)):
        text: Final = bytes(chunk).decode("utf-8", errors="ignore")
        return _parse_sse_text_events(text)
    if isinstance(chunk, str):
        return _parse_sse_text_events(chunk)
    return ()


def _observe_anthropic_chunk(chunk: object) -> _SseEventObs:
    hidden: Final = as_str_mapping(getattr(chunk, "_hidden_params", None))
    chunk_map: Final = _coerce_mapping(chunk)
    meta_hidden: Final = as_str_mapping(chunk_map.get("_hidden_params")) if chunk_map is not None else None
    eff_hidden: Final = hidden or meta_hidden
    return _SseEventObs(
        event_types=_observe_chunk_events(chunk, chunk_map),
        origin_id=_observe_origin_parts(eff_hidden, chunk_map),
        has_fallback=_observe_fallback(eff_hidden),
    )


def _is_spliced_attempt(obs: _SseEventObs, locked_origin_id: str) -> bool:
    if obs.has_fallback:
        return True
    return bool(locked_origin_id and obs.origin_id and obs.origin_id != locked_origin_id)


async def wrap_anthropic_sse_stream(
    stream: AsyncIterable[object],
    request_data: Mapping[str, object],
) -> AsyncGenerator[object, None]:
    """Enforce zero mid-stream splicing and native SSE error termination on /v1/messages."""
    _ = request_data
    seen_message_start = False  # rebind-ok: tracks whether message_start was already delivered
    delivered_first_event = False  # rebind-ok: locks stream attempt once initial content/start event goes out
    seen_terminal_event = False  # rebind-ok: tracks whether message_stop or error ended stream cleanly
    locked_origin_id = ""  # rebind-ok: locks upstream attempt identity

    async for chunk in stream:
        obs = _observe_anthropic_chunk(chunk)
        is_only_ping = bool(obs.event_types) and all(ev == "ping" for ev in obs.event_types)

        if delivered_first_event and not is_only_ping:
            if _is_spliced_attempt(obs, locked_origin_id):
                raise AnthropicMidStreamError(
                    code="stream_splicing_blocked",
                    message="Cross-attempt fallback or stream splicing after partial Anthropic SSE delivery is prohibited",
                )
            if seen_message_start and "message_start" in obs.event_types:
                raise AnthropicMidStreamError(
                    code="stream_splicing_blocked",
                    message="Duplicate message_start detected; splicing a second attempt into an open SSE stream is prohibited",
                )

        if "message_start" in obs.event_types:
            seen_message_start = True
        if any(ev in _START_OR_CONTENT_EVENTS for ev in obs.event_types):
            delivered_first_event = True
            if not locked_origin_id and obs.origin_id:
                locked_origin_id = obs.origin_id
        if any(ev in _TERMINAL_EVENTS for ev in obs.event_types):
            seen_terminal_event = True

        yield chunk

    if delivered_first_event and not seen_terminal_event:
        raise AnthropicMidStreamError(
            code="stream_interrupted",
            message="Upstream Anthropic stream terminated before emitting message_stop",
        )

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    json_loaded,
    loads_json_object,
    set_item,
)
from litellm.proxy.extension_protocols import is_extension_protocol_enabled
from litellm.types.utils import TRUSTED_CALLBACK_VARS_FIELD, StandardCallbackDynamicParams

from .config import LocalPresidioConfig
from .errors import (
    L4IsolationFailure,
    UnsupportedProtocolPayloadFailure,
    raise_guardrail_blocked,
)
from .input_sources import InputRanges
from .lexicons import FIXED_INSTRUCTION_ROLES
from .models import TextSegment
from .notices import (
    append_content_segments,
    argument_segments,
    collect_text_segments,
    is_openclaw_request,
    is_synthetic_user_message,
    message_input_ranges,
    slice_openclaw_user_text,
)
from .recognizers import CREDENTIAL_FIELD_RE, detect_language, find_execution_secrets
from .surrogates import ConversationAnonymizer

MAX_JSON_DEPTH: Final = 64

_SKIP_STRUCTURAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "type",
        "id",
        "call_id",
        "tool_call_id",
        "name",
        "role",
        "media_type",
        "signature",
        "status",
        "encrypted_content",
        "effort",
    }
)

_SUPPORTED_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "messages",
        "input",
        "instructions",
        "system",
        "prompt",
        "suffix",
        "requests",
        "input_file_jsonl",
        "jsonl",
        "extra_body",
    }
)

_SECRET_SCAN_SKIP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "metadata",
        "litellm_metadata",
        "requester_metadata",
        "secret_fields",
        "litellm_trace_id",
        "litellm_call_id",
        "litellm_logging_obj",
        "proxy_server_request",
        "user_api_key_dict",
        "encrypted_content",
        "signature",
        "_raw_catalog_routing_inputs",
        TRUSTED_CALLBACK_VARS_FIELD,
    }
)

_TOP_LEVEL_TRANSPORT_CREDENTIAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "headers",
        "extra_headers",
        "raw_headers",
        "provider_specific_header",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "azure_ad_token",
        "vertex_credentials",
        "litellm_params",
        "deployment",
        "model_info",
        *StandardCallbackDynamicParams.__annotations__,
    }
)


def _is_redacted_thinking_data(container: Mapping[str, object], key: str) -> bool:
    return key == "data" and container.get("type") == "redacted_thinking"


def _should_skip_secret_scan_key(container: Mapping[str, object], key: str, depth: int) -> bool:
    if key in _SECRET_SCAN_SKIP_KEYS or _is_redacted_thinking_data(container, key):
        return True
    return depth == 0 and key in _TOP_LEVEL_TRANSPORT_CREDENTIAL_KEYS


def _make_dict_field_setter(
    container: dict[str, object],  # mutable-ok: updates outbound dict field in place
    key: str,
) -> Callable[[str], None]:
    def _set(new_value: str) -> None:
        container[key] = new_value

    return _set


def _make_list_str_setter(container: object, index: int) -> Callable[[str], None]:
    def _set(new_value: str) -> None:
        set_item(container, index, new_value)

    return _set


@dataclass(frozen=True, slots=True)
class ProtocolPayloadView:
    protocol: str
    segments: tuple[TextSegment, ...]
    all_segments: tuple[TextSegment, ...]
    payload_version: str


def _is_int_token_sequence(value: object) -> bool:
    items: Final = as_object_list(value)
    if items is None or not items:
        return False
    first: Final = items[0]
    if isinstance(first, int) and not isinstance(first, bool):
        return True
    inner: Final = as_object_list(first)
    if inner is not None and inner:
        inner_first: Final = inner[0]
        return isinstance(inner_first, int) and not isinstance(inner_first, bool)
    return False


def _has_anthropic_blocks(messages: object) -> bool:
    msg_items: Final = as_object_list(messages)
    if msg_items is None:
        return False
    for msg in msg_items:
        msg_map = as_str_mapping(msg)
        if msg_map is None:
            continue
        blocks = as_object_list(msg_map.get("content"))
        if blocks is None:
            continue
        for block in blocks:
            b_map = as_str_mapping(block)
            if b_map is not None and b_map.get("type") in {"tool_use", "tool_result", "document", "thinking"}:
                return True
    return False


def detect_protocol(data: Mapping[str, object], call_type: str | None = None) -> str:
    lowered_call: Final = (call_type or "").lower()
    if "embedding" in lowered_call:
        return "embeddings"
    if "anthropic" in lowered_call:
        return "anthropic_messages"
    if "responses" in lowered_call:
        return "responses"
    if "batch" in lowered_call:
        return "batches"
    if lowered_call in {"text_completion", "atext_completion"}:
        return "completions"

    if any(key in data for key in ("requests", "input_file_jsonl", "jsonl")):
        return "batches"
    if "messages" in data:
        if "system" in data or "anthropic_version" in data or _has_anthropic_blocks(data.get("messages")):
            return "anthropic_messages"
        return "chat"
    if any(key in data for key in ("instructions", "previous_response_id", "reasoning")):
        return "responses"
    if "input" in data:
        raw_input: Final = data.get("input")
        if "encoding_format" in data or "dimensions" in data or _is_int_token_sequence(raw_input):
            return "embeddings"
        return "responses"
    if "prompt" in data or "suffix" in data:
        return "completions"
    if "extra_body" in data:
        return "extra_body"
    return "unsupported"


def _append_segment_if_nonempty(
    text: str,
    *,
    setter: Callable[[str], None] | None,
    field_path: str,
    role: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    slice_openclaw_user: bool = False,
    force_openclaw: bool = False,
) -> None:
    if not text:
        return
    if slice_openclaw_user:
        for idx_slice, (slice_txt, slice_setter) in enumerate(
            slice_openclaw_user_text(text, setter, force_openclaw=force_openclaw)
        ):
            if not slice_txt:
                continue
            suffix = f".slice[{idx_slice}]" if idx_slice > 0 else ""
            out.append(
                TextSegment(
                    role=role,
                    text=slice_txt,
                    setter=slice_setter,
                    analyze=analyze,
                    lang=detect_language(slice_txt),
                    field_path=f"{field_path}{suffix}",
                )
            )
        return
    out.append(
        TextSegment(
            role=role,
            text=text,
            setter=setter,
            analyze=analyze,
            lang=detect_language(text),
            field_path=field_path,
        )
    )


def _walk_dict_segments(
    container: dict[str, object],  # mutable-ok: creates setters mutating dict fields in place
    *,
    field_path: str,
    role: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int,
    visited: set[int],  # mutable-ok: cycle guard
    skip_structural_keys: bool = True,
    slice_openclaw_user: bool = False,
    force_openclaw: bool = False,
) -> None:
    for key, item in container.items():
        if _is_redacted_thinking_data(container, key):
            continue
        if skip_structural_keys and key in _SKIP_STRUCTURAL_KEYS and isinstance(item, str):
            continue
        child_path = f"{field_path}.{key}" if field_path else key
        if isinstance(item, str):
            _append_segment_if_nonempty(
                item,
                setter=_make_dict_field_setter(container, key),
                field_path=child_path,
                role=role,
                analyze=analyze,
                out=out,
                slice_openclaw_user=slice_openclaw_user,
                force_openclaw=force_openclaw,
            )
            continue
        _walk_json_segments(
            item,
            setter=None,
            field_path=child_path,
            role=role,
            analyze=analyze,
            out=out,
            depth=depth + 1,
            seen=visited,
            skip_structural_keys=skip_structural_keys,
            slice_openclaw_user=slice_openclaw_user,
            force_openclaw=force_openclaw,
        )


def _walk_seq_segments(
    seq: object,
    items: Sequence[object],
    *,
    field_path: str,
    role: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int,
    visited: set[int],  # mutable-ok: cycle guard
    skip_structural_keys: bool = True,
    slice_openclaw_user: bool = False,
    force_openclaw: bool = False,
) -> None:
    for idx, item in enumerate(items):
        child_path = f"{field_path}[{idx}]"
        if isinstance(item, str):
            _append_segment_if_nonempty(
                item,
                setter=_make_list_str_setter(seq, idx),
                field_path=child_path,
                role=role,
                analyze=analyze,
                out=out,
                slice_openclaw_user=slice_openclaw_user,
                force_openclaw=force_openclaw,
            )
            continue
        _walk_json_segments(
            item,
            setter=None,
            field_path=child_path,
            role=role,
            analyze=analyze,
            out=out,
            depth=depth + 1,
            seen=visited,
            skip_structural_keys=skip_structural_keys,
            slice_openclaw_user=slice_openclaw_user,
            force_openclaw=force_openclaw,
        )


def _walk_json_segments(
    value: object,
    *,
    setter: Callable[[str], None] | None,
    field_path: str,
    role: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int = 0,
    seen: set[int] | None = None,  # mutable-ok: cycle guard
    skip_structural_keys: bool = True,
    slice_openclaw_user: bool = False,
    force_openclaw: bool = False,
) -> None:
    if depth > MAX_JSON_DEPTH:
        raise_guardrail_blocked(
            UnsupportedProtocolPayloadFailure(f"Payload nesting exceeds maximum depth {MAX_JSON_DEPTH}")
        )
    visited: Final[set[int]] = seen if seen is not None else set()  # mutable-ok: cycle guard
    if isinstance(value, str):
        _append_segment_if_nonempty(
            value,
            setter=setter,
            field_path=field_path,
            role=role,
            analyze=analyze,
            out=out,
            slice_openclaw_user=slice_openclaw_user,
            force_openclaw=force_openclaw,
        )
        return
    if is_str_keyed_dict(value):
        obj_id: Final = id(value)
        if obj_id in visited:
            return
        visited.add(obj_id)
        _walk_dict_segments(
            value,
            field_path=field_path,
            role=role,
            analyze=analyze,
            out=out,
            depth=depth,
            visited=visited,
            skip_structural_keys=skip_structural_keys,
            slice_openclaw_user=slice_openclaw_user,
            force_openclaw=force_openclaw,
        )
        return
    items: Final = as_object_list(value)
    if items is not None:
        seq_id: Final = id(value)
        if seq_id in visited:
            return
        visited.add(seq_id)
        _walk_seq_segments(
            value,
            items,
            field_path=field_path,
            role=role,
            analyze=analyze,
            out=out,
            depth=depth,
            visited=visited,
            skip_structural_keys=skip_structural_keys,
            slice_openclaw_user=slice_openclaw_user,
            force_openclaw=force_openclaw,
        )


def _resolve_responses_item_role_and_analyze(
    item: Mapping[str, object],
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
) -> tuple[str, bool]:
    item_type: Final = str(item.get("type") or "")
    role: Final = str(item.get("role") or "").lower()
    if item_type in {"function_call", "custom_tool_call"}:
        return "assistant", include_all_roles or ("tool" in config.analyze_roles) or (
            "assistant" in config.analyze_roles
        )
    if item_type in {"function_call_output", "custom_tool_call_output"}:
        return "tool", include_all_roles or ("tool" in config.analyze_roles)
    if item_type == "reasoning":
        return "assistant", include_all_roles
    eff_role: Final = role or "user"
    return eff_role, include_all_roles or (eff_role in config.analyze_roles)


def _extract_responses_input_item(
    raw_input: object,
    idx: int,
    item: object,
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    user_analyze: bool,
    explicit: InputRanges | None,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    item_path: Final = f"input[{idx}]"
    if isinstance(item, str):
        if user_analyze or config.apply_map_to_other_roles:
            _append_segment_if_nonempty(
                item,
                setter=_make_list_str_setter(raw_input, idx),
                field_path=item_path,
                role="user",
                analyze=user_analyze,
                out=out,
                slice_openclaw_user=(not include_all_roles),
                force_openclaw=openclaw_request,
            )
        return
    if not is_str_keyed_dict(item):
        return
    eff_role, eff_analyze = _resolve_responses_item_role_and_analyze(
        item,
        config,
        include_all_roles=include_all_roles,
    )
    if not include_all_roles and eff_role in FIXED_INSTRUCTION_ROLES:
        return
    if not include_all_roles and explicit is None and is_synthetic_user_message(item):
        return
    if not (eff_analyze or config.apply_map_to_other_roles):
        return
    item_type: Final = item.get("type")
    if not include_all_roles and item_type in (None, "message") and eff_role in ("assistant", "user"):
        start: Final = len(out)
        append_content_segments(
            item,
            eff_role,
            eff_analyze,
            is_skill_result=False,
            slice_openclaw_user=eff_role == "user",
            force_openclaw=openclaw_request,
            explicit=explicit,
            segments=out,
        )
        for pos, part in enumerate(out[start:]):
            part.field_path = f"{item_path}.content[{pos}]"
            part.msg_index = idx
        return
    if not include_all_roles and item_type == "function_call":
        for pos, segment in enumerate(argument_segments(item, eff_role, eff_analyze)):
            segment.field_path = f"{item_path}.arguments[{pos}]"
            out.append(segment)
        return
    field: Final = (
        "input"
        if item_type == "custom_tool_call"
        else "output"
        if item_type in ("function_call_output", "custom_tool_call_output")
        else "content"
    )
    whole: Final = include_all_roles or item_type == "reasoning"
    _walk_json_segments(
        item if whole else item.get(field),
        setter=None if whole else _make_dict_field_setter(item, field),
        field_path=item_path if whole else f"{item_path}.{field}",
        role=eff_role,
        analyze=eff_analyze,
        out=out,
        skip_structural_keys=field != "input",
        slice_openclaw_user=(not include_all_roles and eff_role == "user"),
        force_openclaw=openclaw_request,
    )


def _extract_responses_payload(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    if include_all_roles and data.get("instructions") is not None:
        raw_instr: Final = data["instructions"]
        setter: Final = _make_dict_field_setter(data, "instructions") if isinstance(raw_instr, str) else None
        _walk_json_segments(
            raw_instr,
            setter=setter,
            field_path="instructions",
            role="instructions",
            analyze=True,
            out=out,
        )

    if "reasoning" in data and data["reasoning"] is not None:
        raw_reasoning: Final = data["reasoning"]
        r_setter: Final = _make_dict_field_setter(data, "reasoning") if isinstance(raw_reasoning, str) else None
        _walk_json_segments(
            raw_reasoning,
            setter=r_setter,
            field_path="reasoning",
            role="assistant",
            analyze=include_all_roles,
            out=out,
        )

    user_analyze: Final = include_all_roles or ("user" in config.analyze_roles)
    raw_input: Final = data.get("input")
    if isinstance(raw_input, str):
        if user_analyze or config.apply_map_to_other_roles:
            _append_segment_if_nonempty(
                raw_input,
                setter=_make_dict_field_setter(data, "input"),
                field_path="input",
                role="user",
                analyze=user_analyze,
                out=out,
                slice_openclaw_user=(not include_all_roles),
                force_openclaw=openclaw_request,
            )
        return

    items: Final = as_object_list(raw_input)
    if items is None:
        return
    explicit: Final = message_input_ranges(items, None if include_all_roles else as_str_mapping(data.get("metadata")))
    for idx, item in enumerate(items):
        _extract_responses_input_item(
            raw_input,
            idx,
            item,
            config,
            include_all_roles=include_all_roles,
            openclaw_request=openclaw_request,
            user_analyze=user_analyze,
            explicit=explicit.get(idx),
            out=out,
        )


def _extract_anthropic_document_block(
    block: dict[str, object],  # mutable-ok: binds writable setters onto Anthropic document fields
    *,
    field_path: str,
    role: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    for meta_key in ("title", "context"):
        raw_meta = block.get(meta_key)
        if isinstance(raw_meta, str) and raw_meta:
            _append_segment_if_nonempty(
                raw_meta,
                setter=_make_dict_field_setter(block, meta_key),
                field_path=f"{field_path}.{meta_key}",
                role=role,
                analyze=analyze,
                out=out,
            )
    doc_content: Final = block.get("content")
    if doc_content is not None:
        doc_setter: Final = _make_dict_field_setter(block, "content") if isinstance(doc_content, str) else None
        _walk_json_segments(
            doc_content,
            setter=doc_setter,
            field_path=f"{field_path}.content",
            role=role,
            analyze=analyze,
            out=out,
        )
    src: Final = block.get("source")
    if not is_str_keyed_dict(src):
        return
    src_type: Final = str(src.get("type") or "").lower()
    media_type: Final = str(src.get("media_type") or "").lower()
    if src_type not in {"text", "content"} and not media_type.startswith("text/"):
        return
    for src_key in ("data", "content"):
        raw_src_val = src.get(src_key)
        if raw_src_val is not None:
            src_setter = _make_dict_field_setter(src, src_key) if isinstance(raw_src_val, str) else None
            _walk_json_segments(
                raw_src_val,
                setter=src_setter,
                field_path=f"{field_path}.source.{src_key}",
                role=role,
                analyze=analyze,
                out=out,
            )


def _extract_anthropic_tool_result_block(
    block: dict[str, object],  # mutable-ok: binds writable setters onto tool_result content
    *,
    field_path: str,
    analyze: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    raw_inner: Final = block.get("content")
    if raw_inner is None:
        return
    if isinstance(raw_inner, str):
        _walk_json_segments(
            raw_inner,
            setter=_make_dict_field_setter(block, "content"),
            field_path=field_path,
            role="tool",
            analyze=analyze,
            out=out,
            skip_structural_keys=False,
        )
        return
    if is_str_keyed_dict(raw_inner):
        _walk_json_segments(
            raw_inner,
            setter=None,
            field_path=field_path,
            role="tool",
            analyze=analyze,
            out=out,
            skip_structural_keys=False,
        )
        return
    inner_list: Final = as_object_list(raw_inner)
    if inner_list is None:
        return
    for sub_idx, sub_item in enumerate(inner_list):
        sub_path = f"{field_path}[{sub_idx}]"
        if isinstance(sub_item, str):
            _append_segment_if_nonempty(
                sub_item,
                setter=_make_list_str_setter(raw_inner, sub_idx),
                field_path=sub_path,
                role="tool",
                analyze=analyze,
                out=out,
            )
            continue
        if not is_str_keyed_dict(sub_item):
            continue
        sub_type = sub_item.get("type")
        if sub_type == "text":
            txt_val = sub_item.get("text")
            if isinstance(txt_val, str):
                _append_segment_if_nonempty(
                    txt_val,
                    setter=_make_dict_field_setter(sub_item, "text"),
                    field_path=f"{sub_path}.text",
                    role="tool",
                    analyze=analyze,
                    out=out,
                )
        elif sub_type == "document":
            _extract_anthropic_document_block(
                sub_item,
                field_path=sub_path,
                role="tool",
                analyze=analyze,
                out=out,
            )
        elif sub_type != "image":
            _walk_json_segments(
                sub_item,
                setter=None,
                field_path=sub_path,
                role="tool",
                analyze=analyze,
                out=out,
                skip_structural_keys=False,
            )


def _extract_anthropic_content_block(
    block: dict[str, object],  # mutable-ok: binds writable setters onto Anthropic content block fields
    *,
    blk_path: str,
    role: str,
    config: LocalPresidioConfig,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    btype: Final = str(block.get("type") or "")
    analyze_blk: Final = include_all_roles or (role in config.analyze_roles) or ("tool" in config.analyze_roles)
    if btype == "tool_use":
        raw_tool_input: Final = block.get("input")
        if raw_tool_input is not None:
            inp_setter: Final = _make_dict_field_setter(block, "input") if isinstance(raw_tool_input, str) else None
            _walk_json_segments(
                raw_tool_input,
                setter=inp_setter,
                field_path=f"{blk_path}.input",
                role=role,
                analyze=analyze_blk,
                out=out,
                skip_structural_keys=False,
            )
    elif btype == "tool_result":
        _extract_anthropic_tool_result_block(
            block,
            field_path=f"{blk_path}.content",
            analyze=analyze_blk,
            out=out,
        )
    elif btype == "document":
        _extract_anthropic_document_block(
            block,
            field_path=blk_path,
            role=role,
            analyze=analyze_blk,
            out=out,
        )
    elif btype == "thinking":
        analyze_thinking: Final = include_all_roles
        if analyze_thinking or (not openclaw_request and config.apply_map_to_other_roles):
            _walk_json_segments(
                block,
                setter=None,
                field_path=blk_path,
                role=role,
                analyze=analyze_thinking,
                out=out,
            )
    elif btype == "input_json":
        _walk_json_segments(
            block,
            setter=None,
            field_path=blk_path,
            role=role,
            analyze=analyze_blk,
            out=out,
        )


def _extract_anthropic_extensions(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    raw_sys: Final = data.get("system")
    inspect_system: Final = not include_all_roles and raw_sys is not None and is_extension_protocol_enabled(data)
    if include_all_roles or (inspect_system and isinstance(raw_sys, str)):
        s_setter: Final = _make_dict_field_setter(data, "system") if isinstance(raw_sys, str) else None
        _walk_json_segments(
            raw_sys,
            setter=s_setter,
            field_path="system",
            role="system",
            analyze=True,
            out=out,
        )
    elif inspect_system:
        for idx, part in enumerate(as_object_list(raw_sys) or ()):
            if not is_str_keyed_dict(part) or part.get("type") != "text":
                continue
            text = part.get("text")
            if isinstance(text, str):
                _append_segment_if_nonempty(
                    text,
                    setter=_make_dict_field_setter(part, "text"),
                    field_path=f"system[{idx}].text",
                    role="system",
                    analyze=True,
                    out=out,
                )
    raw_messages: Final = as_object_list(data.get("messages"))
    if raw_messages is None:
        return
    for msg_idx, msg in enumerate(raw_messages):
        if not is_str_keyed_dict(msg):
            continue
        role = str(msg.get("role") or "user").lower()
        if not include_all_roles and role in FIXED_INSTRUCTION_ROLES:
            continue
        blocks = as_object_list(msg.get("content"))
        if blocks is None:
            continue
        for blk_idx, block in enumerate(blocks):
            if is_str_keyed_dict(block):
                _extract_anthropic_content_block(
                    block,
                    blk_path=f"messages[{msg_idx}].content[{blk_idx}]",
                    role=role,
                    config=config,
                    include_all_roles=include_all_roles,
                    openclaw_request=openclaw_request,
                    out=out,
                )


def _extract_embeddings_or_completions(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    protocol: str,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
) -> None:
    key: Final = "input" if protocol == "embeddings" else "prompt"
    if key in data and data[key] is not None:
        raw_val: Final = data[key]
        if _is_int_token_sequence(raw_val):
            raise_guardrail_blocked(
                UnsupportedProtocolPayloadFailure(f"Raw token ID arrays in '{key}' fail closed under PII guardrail")
            )
        if isinstance(raw_val, str):
            _append_segment_if_nonempty(
                raw_val,
                setter=_make_dict_field_setter(data, key),
                field_path=key,
                role="user",
                analyze=True,
                out=out,
            )
        else:
            items: Final = as_object_list(raw_val)
            if items is None:
                raise_guardrail_blocked(
                    UnsupportedProtocolPayloadFailure(f"Unsupported '{key}' payload type for PII inspection")
                )
            for idx, item in enumerate(items):
                if not isinstance(item, str):
                    raise_guardrail_blocked(
                        UnsupportedProtocolPayloadFailure(
                            f"Unsupported non-string item in '{key}[{idx}]' for PII inspection"
                        )
                    )
                _append_segment_if_nonempty(
                    item,
                    setter=_make_list_str_setter(raw_val, idx),
                    field_path=f"{key}[{idx}]",
                    role="user",
                    analyze=True,
                    out=out,
                )

    raw_suffix: Final = data.get("suffix")
    if protocol == "completions" and isinstance(raw_suffix, str) and raw_suffix:
        _append_segment_if_nonempty(
            raw_suffix,
            setter=_make_dict_field_setter(data, "suffix"),
            field_path="suffix",
            role="user",
            analyze=True,
            out=out,
        )


def _make_jsonl_setter(
    container: dict[str, object],  # mutable-ok: updates serialized JSONL payload on write
    field_name: str,
    parsed_lines: Sequence[Mapping[str, object]],
    inner_setter: Callable[[str], None],
) -> Callable[[str], None]:
    def _set(new_value: str) -> None:
        inner_setter(new_value)
        rendered: Final = tuple(
            json.dumps(line_obj, ensure_ascii=False, separators=(",", ":")) for line_obj in parsed_lines
        )
        container[field_name] = "\n".join(rendered)

    return _set


def _extract_batch_requests(
    reqs: Sequence[object],
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int,
) -> None:
    for idx, entry in enumerate(reqs):
        if not is_str_keyed_dict(entry):
            raise_guardrail_blocked(UnsupportedProtocolPayloadFailure(f"Invalid batch entry at requests[{idx}]"))
        body = entry.get("body")
        target = body if is_str_keyed_dict(body) else entry
        sub_segs = _collect_for_mapping(
            target,
            config,
            call_type=None,
            include_all_roles=include_all_roles,
            batch_depth=depth + 1,
            parent_openclaw=openclaw_request,
        )
        for seg in sub_segs:
            seg.field_path = f"requests[{idx}].{seg.field_path}" if seg.field_path else f"requests[{idx}]"
            out.append(seg)


def _extract_batch_jsonl_field(
    data: dict[str, object],  # mutable-ok: mutates batch JSONL string field in place
    jsonl_field: str,
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int,
) -> None:
    raw_jsonl: Final = data.get(jsonl_field)
    if not isinstance(raw_jsonl, str) or not raw_jsonl.strip():
        return
    parsed_lines: Final[list[dict[str, object]]] = []  # mutable-ok: holds parsed JSONL line objects
    for line in raw_jsonl.splitlines():
        trimmed = line.strip()
        if not trimmed:
            continue
        try:
            line_obj = json_loaded(trimmed)
        except ValueError as exc:
            raise_guardrail_blocked(UnsupportedProtocolPayloadFailure(f"Malformed JSONL record in {jsonl_field}"))
            _ = exc
        if not is_str_keyed_dict(line_obj):
            raise_guardrail_blocked(UnsupportedProtocolPayloadFailure(f"Non-object JSONL record in {jsonl_field}"))
        parsed_lines.append(line_obj)
    for idx, line_dict in enumerate(parsed_lines):
        body = line_dict.get("body")
        target = body if is_str_keyed_dict(body) else line_dict
        sub_segs = _collect_for_mapping(
            target,
            config,
            call_type=None,
            include_all_roles=include_all_roles,
            batch_depth=depth + 1,
            parent_openclaw=openclaw_request,
        )
        for seg in sub_segs:
            if seg.setter is not None:
                seg.setter = _make_jsonl_setter(data, jsonl_field, parsed_lines, seg.setter)
            seg.field_path = f"{jsonl_field}[{idx}].{seg.field_path}" if seg.field_path else f"{jsonl_field}[{idx}]"
            out.append(seg)


def _extract_batches(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool,
    openclaw_request: bool,
    out: list[TextSegment],  # mutable-ok: accumulates extracted text segments
    depth: int = 0,
) -> None:
    if depth > 4:
        raise_guardrail_blocked(UnsupportedProtocolPayloadFailure("Batch payload nesting too deep"))
    reqs: Final = as_object_list(data.get("requests"))
    if reqs is not None:
        _extract_batch_requests(
            reqs,
            config,
            include_all_roles=include_all_roles,
            openclaw_request=openclaw_request,
            out=out,
            depth=depth,
        )
    for jsonl_field in ("input_file_jsonl", "jsonl"):
        _extract_batch_jsonl_field(
            data,
            jsonl_field,
            config,
            include_all_roles=include_all_roles,
            openclaw_request=openclaw_request,
            out=out,
            depth=depth,
        )


def _collect_for_mapping(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    config: LocalPresidioConfig,
    *,
    call_type: str | None,
    include_all_roles: bool,
    batch_depth: int = 0,
    parent_openclaw: bool = False,
) -> tuple[TextSegment, ...]:
    protocol: Final = detect_protocol(data, call_type=call_type)
    if protocol == "unsupported":
        if any(key in data for key in _SUPPORTED_TOP_LEVEL_KEYS):
            return ()
        raise_guardrail_blocked(
            UnsupportedProtocolPayloadFailure("Request payload contains no supported protocol surface")
        )

    openclaw_req: Final = not include_all_roles and (parent_openclaw or is_openclaw_request(data))
    segments: Final[list[TextSegment]] = []  # mutable-ok: accumulates protocol segments
    if protocol in {"chat", "anthropic_messages"}:
        raw_messages: Final = as_object_list(data.get("messages"))
        if raw_messages is not None:
            chat_segs: Final = collect_text_segments(
                raw_messages,
                config,
                include_all_roles=include_all_roles,
                openclaw_request=openclaw_req,
                metadata=None if include_all_roles else as_str_mapping(data.get("metadata")),
            )
            for idx, seg in enumerate(chat_segs):
                if not seg.field_path:
                    seg.field_path = f"messages[{seg.msg_index}].seg[{idx}]"
                segments.append(seg)
        if protocol == "anthropic_messages":
            _extract_anthropic_extensions(
                data,
                config,
                include_all_roles=include_all_roles,
                openclaw_request=openclaw_req,
                out=segments,
            )
    elif protocol == "responses":
        _extract_responses_payload(
            data,
            config,
            include_all_roles=include_all_roles,
            openclaw_request=openclaw_req,
            out=segments,
        )
    elif protocol in {"embeddings", "completions"}:
        _extract_embeddings_or_completions(data, protocol, segments)
    elif protocol == "batches":
        _extract_batches(
            data,
            config,
            include_all_roles=include_all_roles,
            openclaw_request=openclaw_req,
            out=segments,
            depth=batch_depth,
        )

    if "extra_body" in data and data["extra_body"] is not None:
        raw_extra: Final = data["extra_body"]
        e_setter: Final = _make_dict_field_setter(data, "extra_body") if isinstance(raw_extra, str) else None
        _walk_json_segments(
            raw_extra,
            setter=e_setter,
            field_path="extra_body",
            role="user",
            analyze=include_all_roles,
            out=segments,
        )
    return tuple(segments)


def compute_payload_version(protocol: str, segments: Sequence[TextSegment]) -> str:
    hasher: Final = hashlib.sha256()
    hasher.update(protocol.encode("utf-8"))
    for seg in segments:
        hasher.update(b"\x00")
        hasher.update(seg.field_path.encode("utf-8", "surrogatepass"))
        hasher.update(b"\x01")
        hasher.update(seg.text.encode("utf-8", "surrogatepass"))
    return hasher.hexdigest()[:32]


def extract_protocol_payload(
    data: dict[str, object],  # mutable-ok: setters mutate outbound payload fields
    config: LocalPresidioConfig,
    *,
    call_type: str | None = None,
) -> ProtocolPayloadView:
    protocol: Final = detect_protocol(data, call_type=call_type)
    segments: Final = _collect_for_mapping(data, config, call_type=call_type, include_all_roles=False)
    all_segments: Final = _collect_for_mapping(data, config, call_type=call_type, include_all_roles=True)
    version: Final = compute_payload_version(protocol, segments)
    return ProtocolPayloadView(
        protocol=protocol,
        segments=segments,
        all_segments=all_segments,
        payload_version=version,
    )


def scan_raw_leaves_for_secrets(value: object, depth: int = 0) -> tuple[str, ...]:
    if depth > MAX_JSON_DEPTH:
        return ()
    if isinstance(value, str):
        return (value,) if find_execution_secrets(value) else ()
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        hits: Final[list[str]] = []  # mutable-ok: collects leaked secret texts
        for key, item in mapping.items():
            if _should_skip_secret_scan_key(mapping, key, depth):
                continue
            hits.extend(scan_raw_leaves_for_secrets(item, depth + 1))
        return tuple(hits)
    items: Final = object_items(value)
    if items:
        seq_hits: Final[list[str]] = []  # mutable-ok: collects leaked secret texts
        for item in items:
            seq_hits.extend(scan_raw_leaves_for_secrets(item, depth + 1))
        return tuple(seq_hits)
    return ()


def _redact_credential_field(container: object, key: str | int, value: object, name: str, depth: int) -> int:
    if depth > MAX_JSON_DEPTH:
        raise_guardrail_blocked(
            UnsupportedProtocolPayloadFailure(f"Payload nesting exceeds maximum depth {MAX_JSON_DEPTH}")
        )
    if is_str_keyed_dict(value):
        return sum(
            _redact_credential_field(value, field, item, field, depth + 1)
            for field, item in value.items()
            if not _is_redacted_thinking_data(value, field)
        )
    items: Final = as_object_list(value)
    if items is not None:
        return sum(_redact_credential_field(value, i, item, name, depth + 1) for i, item in enumerate(items))
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or value == "":
        return 0
    if name == "arguments" and isinstance(value, str):
        arguments: Final = loads_json_object(value)
        if arguments is None:
            return 0
        changed: Final = _redact_credential_field(container, key, arguments, name, depth + 1)
        if changed:
            set_item(container, key, json.dumps(arguments, ensure_ascii=False, separators=(",", ":")))
        return changed
    match: Final = CREDENTIAL_FIELD_RE.fullmatch(name)
    if match is None:
        return 0
    replacement: Final = f"[REDACTED:{match.lastgroup}]"
    if value == replacement:
        return 0
    set_item(container, key, replacement)
    return 1


def redact_and_verify_l4_secrets(
    data: dict[str, object],  # mutable-ok: mutates payload in place to strip L4 execution secrets
    config: LocalPresidioConfig,
    *,
    call_type: str | None = None,
) -> int:
    native_redactions: Final = sum(
        _redact_credential_field(data, key, item, key, 0)
        for key, item in data.items()
        if key in _SUPPORTED_TOP_LEVEL_KEYS
    )
    redactor: Final = ConversationAnonymizer(hmac_key=config.scope_hash_key)
    all_segs: Final = _collect_for_mapping(data, config, call_type=call_type, include_all_roles=True)
    secret_segments: Final = tuple(
        (
            segment,
            tuple(
                (item.start, item.end, item.entity_type, item.score) for item in find_execution_secrets(segment.text)
            ),
        )
        for segment in all_segs
    )
    for segment, spans in secret_segments:
        redactor.register(segment.text, spans, "en")

    changed = native_redactions  # rebind-ok: counts redacted L4 execution secret spans
    for segment, spans in secret_segments:
        redacted = segment.text
        for start, end, fake in reversed(redactor.find_replacements(segment.text, spans)):
            redacted = redacted[:start] + fake + redacted[end:]
            changed += 1
        if segment.setter is not None and redacted != segment.text:
            segment.setter(redacted)

    leaked: Final = scan_raw_leaves_for_secrets(data)
    if leaked:
        raise_guardrail_blocked(L4IsolationFailure("Unredacted execution secret detected after L4 isolation pass"))
    return changed


def snapshot_payload_texts(segments: Sequence[TextSegment]) -> tuple[str, ...]:
    return tuple(seg.text for seg in segments)


def restore_payload_texts(segments: Sequence[TextSegment], snapshot: Sequence[str]) -> None:
    for seg, original_text in zip(segments, snapshot, strict=False):
        if seg.setter is not None:
            seg.setter(original_text)
        seg.text = original_text

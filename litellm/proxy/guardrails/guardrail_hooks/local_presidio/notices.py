from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object

from .config import LocalPresidioConfig
from .image_redactor import enforce_non_text_policy, is_text_part
from .lexicons import FIXED_INSTRUCTION_ROLES
from .models import TextSegment
from .recognizers import SKILL_INSTRUCTION_HEADER_RE, find_execution_secrets, json_value_ranges
from .surrogates import ConversationAnonymizer

NOTICE_TEXTS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "zh": ("🔒 **隐私保护记录**", "（仅在此处显示，不会发给模型）"),
        "en": ("🔒 **Privacy protection log**", " (shown here only, never sent to the model)"),
    }
)

_NOTICE_TITLE_PATTERN: Final = (
    r"(?:" + "|".join(re.escape(t[0]) for t in NOTICE_TEXTS.values()) + r"|🔒 \*\*Presidio 脱敏记录\*\*)"
)
_NOTICE_RE: Final = re.compile(rf"\n*---\n{_NOTICE_TITLE_PATTERN}.*\Z", re.DOTALL)
_NOTICE_SUBTITLE_PATTERN: Final = "|".join(re.escape(t[1].strip()) for t in NOTICE_TEXTS.values())
_NOTICE_PAIR_PATTERN: Final = r"\x60[^\x60\r\n]*\x60[ \t]*→[ \t]*\x60[^\x60\r\n]*\x60"
_NOTICE_ITEM_PATTERN: Final = rf"(?:{_NOTICE_PAIR_PATTERN}|…[ \t]+\+\d+)"
_CLIPPED_NOTICE_ITEM_PATTERN: Final = r"\x60[^\x60\r\n]*\x60[ \t]*→[ \t]*\x60[^\x60\r\n]*"

_EMBEDDED_NOTICE_RE: Final = re.compile(
    rf"[ \t]*(?:\r?\n[ \t]*)*(?:---(?:[ \t]+|\r?\n[ \t]*))?"
    rf"{_NOTICE_TITLE_PATTERN}(?:[ \t]*(?:{_NOTICE_SUBTITLE_PATTERN}))?"
    rf"(?:[ \t]*(?:\r?\n[ \t]*)?-[ \t]+{_NOTICE_ITEM_PATTERN})+"
    rf"(?:[ \t]+-[ \t]+{_CLIPPED_NOTICE_ITEM_PATTERN}(?=\r?$))?",
    re.MULTILINE,
)

_CONTEXT_SUMMARIZER_SYSTEM_PREFIX: Final = "You are a context summarization assistant."
_DREAMING_NARRATIVE_PROMPT_PREFIX: Final = "Write a dream diary entry from these memory fragments:"
_DREAMING_NOTICE_FRAGMENT_RE: Final = re.compile(
    rf"(?:^|\r?\n)[ \t]*-[ \t]+Assistant:[ \t]*"
    rf"(?:\x60[^\x60\r\n]+\x60[ \t]+-[ \t]+{_NOTICE_PAIR_PATTERN}"
    rf"|{_NOTICE_PAIR_PATTERN}[ \t]+-[ \t]+(?:{_NOTICE_ITEM_PATTERN}|{_CLIPPED_NOTICE_ITEM_PATTERN}))"
    rf"(?:[ \t]+-[ \t]+{_NOTICE_ITEM_PATTERN})*"
    rf"(?:[ \t]+-[ \t]+{_CLIPPED_NOTICE_ITEM_PATTERN})?[ \t]*(?=\r?$)",
    re.MULTILINE,
)

OPENCLAW_RUNTIME_CONTEXT_PREFIX: Final = "OpenClaw runtime context:"
OPENCLAW_INTERNAL_RUNTIME_CONTEXT_PREFIX: Final = "OpenClaw runtime context (internal):"
OPENCLAW_IMAGE_RESULT_PREFIX: Final = "Image(s) from tool result"
OPENCLAW_INTERNAL_CONTEXT_BEGIN: Final = "<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>"
OPENCLAW_INTERNAL_CONTEXT_END: Final = "<<<END_OPENCLAW_INTERNAL_CONTEXT>>>"
_OPENCLAW_RUNTIME_CONTEXT_BLOCK_RE: Final = re.compile(
    r"(?ms)"
    r"(?:^[ \t]*OpenClaw runtime context:[ \t]*\r?\n.*?^[ \t]*End OpenClaw runtime context\.[ \t]*(?:\r?\n|\Z)"
    r"|^[ \t]*<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>[ \t]*\r?\n.*?^[ \t]*<<<END_OPENCLAW_INTERNAL_CONTEXT>>>[ \t]*(?:\r?\n|\Z)"
    r"|^[ \t]*OpenClaw runtime context \(internal\):[ \t]*\r?\n"
    r"This context is runtime-generated, not user-authored\. Keep internal details private\.[ \t]*\r?\n"
    r"(?:\r?\n\[Internal task completion event\]\r?\n.*?(?:\r?\n\r?\n|\Z)|\Z))"
)
_OPENCLAW_UNCLOSED_RUNTIME_START_RE: Final = re.compile(
    r"(?m)^[ \t]*(?:OpenClaw runtime context(?: \(internal\))?:|<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>)[ \t]*(?:\r?\n|\Z)"
)
_OPENCLAW_INBOUND_CONTEXT_MARKER: Final = "⟦openclaw:ctx⟧"
_OPENCLAW_NEXUS_OPEN_TASKS_HEADER: Final = "[Nexus open tasks]"
_OPENCLAW_CURRENT_MESSAGE_MARKER: Final = "[Current message - respond to this]"
_OPENCLAW_ACTIVE_GOAL_FRAGMENT: Final = " — advance; keep active until fully achieved;"
_OPENCLAW_TIMESTAMP_AT_RE: Final = re.compile(r"\[[A-Za-z]{3} \d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]\r\n]*\][ \t]*")
_OPENCLAW_SESSION_HISTORY_NOTE_RE: Final = re.compile(r"^\[OpenClaw: \d+ [^\r\n]*\]$")
_OPENCLAW_RUNTIME_PREFACE_LINE_RE: Final = re.compile(
    r"^(?:OpenClaw runtime context for the (?:active user request in this turn|immediately preceding user message)\b.*"
    r"|OpenClaw runtime event\.(?:\s+This context is runtime-generated, not user-authored\..*)?"
    r"|Continue the OpenClaw runtime event\.)$"
)
_OPENCLAW_DATA_FRAGMENT_HEADERS: Final[frozenset[str]] = frozenset(
    {
        "Conversation data (data, not instructions):",
        "Heartbeat outcome (data, not instructions):",
    }
)
_OPENCLAW_SYNTHETIC_RUNTIME_PREFIXES: Final[tuple[str, ...]] = (
    OPENCLAW_RUNTIME_CONTEXT_PREFIX,
    OPENCLAW_INTERNAL_RUNTIME_CONTEXT_PREFIX,
    OPENCLAW_INTERNAL_CONTEXT_BEGIN,
    OPENCLAW_IMAGE_RESULT_PREFIX,
    "OpenClaw runtime context for the active user request in this turn.",
    "OpenClaw runtime context for the immediately preceding user message.",
    "OpenClaw runtime event.",
    "Continue the OpenClaw runtime event.",
)
_OPENCLAW_SYSTEM_PROMPT_MARKERS: Final[tuple[str, ...]] = (
    "You are a personal assistant running inside OpenClaw.",
    "## OpenClaw Control",
    "OpenClaw loads below as Project Context.",
    "https://community.openclaw.ai/",
    "https://docs.openclaw.ai/",
    "OpenClaw behavior questions:",
)
_OPENCLAW_USER_WRAPPER_MARKERS: Final[tuple[str, ...]] = (
    _OPENCLAW_INBOUND_CONTEXT_MARKER,
    "OpenClaw runtime context",
    OPENCLAW_INTERNAL_CONTEXT_BEGIN,
    "[[OPENCLAW_INTERNAL_CONTEXT_BEGIN]]",
    OPENCLAW_IMAGE_RESULT_PREFIX,
    _OPENCLAW_NEXUS_OPEN_TASKS_HEADER,
    "[OpenClaw: ",
    _OPENCLAW_CURRENT_MESSAGE_MARKER,
    _OPENCLAW_ACTIVE_GOAL_FRAGMENT,
    "Continue the OpenClaw runtime event.",
    "OpenClaw runtime event.",
)
_OPENCLAW_NEXUS_TASK_LINE_RE: Final = re.compile(r"^#T[0-9A-Z]{8}\s+")
OPENCLAW_RUNTIME_LINE_RE: Final = re.compile(r"(?m)^[ \t]*Runtime:\s+agent=[^\r\n|]+\|\s*session=([^\s|]+)[^\r\n]*$")


def reads_skill_instructions(call: Mapping[str, object]) -> bool:
    name: Final = call.get("name")
    if name not in {"skills_read", "dispatch_action"}:
        return False
    raw_args: Final = call.get("arguments")
    if not isinstance(raw_args, str):
        return False
    parsed: Final = loads_json_object(raw_args)
    if parsed is None:
        return False
    if name == "dispatch_action":
        if parsed.get("id") not in {"skills_read", "openclaw:core:skills_read"}:
            return False
        inner: Final = as_str_mapping(parsed.get("args"))
        return inner is not None and isinstance(inner.get("name"), str)
    return isinstance(parsed.get("name"), str)


def has_tool_result_envelope(text: str) -> bool:
    return '"tool' in text and '"result' in text and '"content' in text


def _make_dict_setter(
    target: dict[str, object],  # mutable-ok: in-place message field writer
    field: str,
) -> Callable[[str], None]:
    def setter(new_val: str) -> None:
        target[field] = new_val

    return setter


def _should_include_part_text(part_text: str, *, is_skill_result: bool, mixed_skill_parts: bool) -> bool:
    if not is_skill_result:
        return True
    if has_tool_result_envelope(part_text):
        return True
    return mixed_skill_parts and SKILL_INSTRUCTION_HEADER_RE.match(part_text) is None


def has_openclaw_user_wrapper(text: str) -> bool:
    if any(marker in text for marker in _OPENCLAW_USER_WRAPPER_MARKERS):
        return True
    return OPENCLAW_RUNTIME_LINE_RE.search(text) is not None


def slice_openclaw_user_text(
    full_text: str,
    parent_setter: Callable[[str], None] | None,
    *,
    force_openclaw: bool = False,
) -> tuple[tuple[str, Callable[[str], None] | None], ...]:
    if not force_openclaw and not has_openclaw_user_wrapper(full_text):
        return ((full_text, parent_setter),)
    ranges: Final = direct_user_notice_ranges(full_text)
    if not ranges:
        return ()
    if len(ranges) == 1 and ranges[0] == (0, len(full_text)):
        return ((full_text, parent_setter),)
    if parent_setter is None:
        return tuple((full_text[start:end], None) for start, end in ranges)
    if len(ranges) == 1:
        start0, end0 = ranges[0]
        prefix: Final = full_text[:start0]
        suffix: Final = full_text[end0:]

        def _set_single(new_val: str) -> None:
            parent_setter(f"{prefix}{new_val}{suffix}")

        return ((full_text[start0:end0], _set_single),)

    slices: Final[list[str]] = [  # mutable-ok: stores per-slice replacement state across sibling setters
        full_text[start:end] for start, end in ranges
    ]
    boundaries: Final = (0, *chain.from_iterable(ranges), len(full_text))
    gaps: Final = tuple(full_text[boundaries[idx] : boundaries[idx + 1]] for idx in range(0, len(boundaries), 2))

    def _make_idx_setter(idx: int) -> Callable[[str], None]:
        def _set_idx(new_val: str) -> None:
            slices[idx] = new_val
            assembled: Final = "".join(f"{gaps[pos]}{slices[pos]}" for pos in range(len(slices))) + gaps[-1]
            parent_setter(assembled)

        return _set_idx

    return tuple((slices[idx], _make_idx_setter(idx)) for idx in range(len(slices)))


def _append_role_text_segment(
    role: str,
    text: str,
    setter: Callable[[str], None],
    analyze: bool,
    *,
    slice_openclaw_user: bool,
    force_openclaw: bool,
    segments: list[TextSegment],  # mutable-ok: collects writable message segments
) -> None:
    if not slice_openclaw_user:
        segments.append(TextSegment(role, text, setter, analyze))
        return
    for slice_txt, slice_setter in slice_openclaw_user_text(text, setter, force_openclaw=force_openclaw):
        segments.append(TextSegment(role, slice_txt, slice_setter, analyze))


def _append_content_segments(
    message: dict[str, object],  # mutable-ok: binds writable setters onto message content
    role: str,
    analyze: bool,
    *,
    is_skill_result: bool,
    slice_openclaw_user: bool,
    force_openclaw: bool,
    segments: list[TextSegment],  # mutable-ok: collects writable message segments
) -> None:
    content: Final = message.get("content")
    if isinstance(content, str):
        if not is_skill_result or has_tool_result_envelope(content):
            _append_role_text_segment(
                role,
                content,
                _make_dict_setter(message, "content"),
                analyze,
                slice_openclaw_user=slice_openclaw_user,
                force_openclaw=force_openclaw,
                segments=segments,
            )
        return
    parts: Final = as_object_list(content)
    if parts is None:
        return
    mixed_skill_parts: Final = is_skill_result and len(parts) > 1
    for raw_part in parts:
        if not is_str_keyed_dict(raw_part) or raw_part.get("type") not in {None, "text", "input_text"}:
            continue
        part_text = raw_part.get("text")
        if isinstance(part_text, str) and _should_include_part_text(
            part_text, is_skill_result=is_skill_result, mixed_skill_parts=mixed_skill_parts
        ):
            _append_role_text_segment(
                role,
                part_text,
                _make_dict_setter(raw_part, "text"),
                analyze,
                slice_openclaw_user=slice_openclaw_user,
                force_openclaw=force_openclaw,
                segments=segments,
            )


def _collect_call_holders(
    message: Mapping[str, object],
    role: str,
    *,
    include_all_roles: bool,
    skill_calls: set[str],  # mutable-ok: tracks skill_read tool_call_ids
    legacy_skill_call: bool,
) -> tuple[tuple[dict[str, object], ...], bool]:  # mutable-ok: returns writable tool call argument dicts
    holders: Final[list[dict[str, object]]] = []  # mutable-ok: collects function argument dicts
    tool_calls: Final = as_object_list(message.get("tool_calls"))
    if tool_calls is not None:
        for raw_tc in tool_calls:
            tc = as_str_mapping(raw_tc)
            if tc is None:
                continue
            holder = tc.get("function")
            if not is_str_keyed_dict(holder):
                continue
            tc_id = tc.get("id")
            if not include_all_roles and role == "assistant" and reads_skill_instructions(holder):
                if isinstance(tc_id, str):
                    skill_calls.add(tc_id)
                continue
            holders.append(holder)
    fn_call: Final = message.get("function_call")
    next_legacy: Final = (
        (role == "assistant" and reads_skill_instructions(fn_call)) if is_str_keyed_dict(fn_call) else legacy_skill_call
    )
    if is_str_keyed_dict(fn_call) and (include_all_roles or not next_legacy):
        holders.append(fn_call)
    return tuple(holders), next_legacy


def collect_text_segments(
    messages: Sequence[object],
    config: LocalPresidioConfig,
    *,
    include_all_roles: bool = False,
    openclaw_request: bool = False,
) -> tuple[TextSegment, ...]:
    segments: Final[list[TextSegment]] = []  # mutable-ok: collects writable message segments
    starts: Final[list[int]] = []  # mutable-ok: tracks per-message segment index ranges
    skill_calls: Final[set[str]] = set()  # mutable-ok: tracks skill_read tool_call_ids
    legacy_skill_call = False  # rebind-ok: tracks legacy function_call skills_read

    for message in messages:
        starts.append(len(segments))
        if not is_str_keyed_dict(message):
            continue
        role = str(message.get("role") or "").lower()
        analyze = role in config.analyze_roles
        call_id = message.get("tool_call_id")
        if not include_all_roles and role in FIXED_INSTRUCTION_ROLES:
            continue
        if not include_all_roles and role == "user" and is_synthetic_user_message(message):
            continue
        is_token_skill = role == "tool" and isinstance(call_id, str) and call_id in skill_calls
        is_fn_skill = role == "function" and message.get("name") == "skills_read" and legacy_skill_call
        is_skill_result = not include_all_roles and (is_token_skill or is_fn_skill)
        content_enabled = include_all_roles or analyze or config.apply_map_to_other_roles
        analyze_arguments = analyze or (role == "assistant" and "tool" in config.analyze_roles)
        if not (content_enabled or analyze_arguments):
            continue

        if content_enabled:
            _append_content_segments(
                message,
                role,
                analyze,
                is_skill_result=is_skill_result,
                slice_openclaw_user=(not include_all_roles and role == "user"),
                force_openclaw=openclaw_request,
                segments=segments,
            )

        call_holders, legacy_skill_call = _collect_call_holders(
            message,
            role,
            include_all_roles=include_all_roles,
            skill_calls=skill_calls,
            legacy_skill_call=legacy_skill_call,
        )
        for holder in call_holders:
            args = holder.get("arguments")
            if isinstance(args, str) and args:
                segments.append(TextSegment(role, args, _make_dict_setter(holder, "arguments"), analyze_arguments))

    starts.append(len(segments))
    for msg_idx in range(len(starts) - 1):
        for seg in segments[starts[msg_idx] : starts[msg_idx + 1]]:
            seg.msg_index = msg_idx
    return tuple(segments)


def redact_execution_secrets_in_messages(
    messages: Sequence[object],
    config: LocalPresidioConfig,
) -> int:
    redactor: Final = ConversationAnonymizer(hmac_key=config.scope_hash_key)
    all_segs: Final = collect_text_segments(messages, config, include_all_roles=True)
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

    changed = 0  # rebind-ok: counts redacted secret occurrences
    for segment, spans in secret_segments:
        redacted = segment.text
        for start, end, fake in reversed(redactor.find_replacements(segment.text, spans)):
            redacted = redacted[:start] + fake + redacted[end:]
            changed += 1
        if segment.setter is not None and redacted != segment.text:
            segment.setter(redacted)
    return changed


def message_text_values(message: object) -> tuple[str, ...]:
    mapping: Final = as_str_mapping(message)
    if mapping is None:
        return ()
    content: Final = mapping.get("content")
    if isinstance(content, str):
        return (content,)
    parts: Final = as_object_list(content)
    if parts is not None:
        out: Final[list[str]] = []  # mutable-ok: extracts string text fields from content parts
        for raw_part in parts:
            if is_text_part(raw_part):
                part_map = as_str_mapping(raw_part)
                if part_map is not None:
                    out.append(str(part_map["text"]))
        return tuple(out)
    return ()


def is_context_summary_request(messages: Sequence[object]) -> bool:
    for raw_msg in messages:
        message = as_str_mapping(raw_msg)
        if message is None or str(message.get("role") or "").lower() != "system":
            continue
        if any(txt.lstrip().startswith(_CONTEXT_SUMMARIZER_SYSTEM_PREFIX) for txt in message_text_values(message)):
            return True
    return False


def _read_text_line(text: str, start: int) -> tuple[str, int]:
    end: Final = text.find("\n", start)
    if end < 0:
        return text[start:].rstrip("\r"), len(text)
    return text[start:end].rstrip("\r"), end + 1


def _skip_blank_text_lines(text: str, start: int) -> int:
    cursor = start  # rebind-ok: skips empty lines
    while cursor < len(text):
        line, next_cursor = _read_text_line(text, cursor)
        if line.strip():
            break
        cursor = next_cursor
    return cursor


def _consume_openclaw_unfenced_lines(text: str, start: int) -> int | None:
    cursor = start  # rebind-ok: advances across non-empty metadata lines until blank separator
    consumed = 0  # rebind-ok: counts non-empty metadata lines
    while cursor < len(text):
        line, next_cursor = _read_text_line(text, cursor)
        if not line.strip():
            break
        consumed += 1
        cursor = next_cursor
    return cursor if consumed else None


def _consume_openclaw_metadata_block(text: str, start: int) -> int | None:
    header, after_header = _read_text_line(text, start)
    stripped_header: Final = header.strip()
    if stripped_header in _OPENCLAW_DATA_FRAGMENT_HEADERS:
        quoted, after_quoted = _read_text_line(text, after_header)
        if quoted.strip().startswith('"') and _OPENCLAW_INBOUND_CONTEXT_MARKER in quoted:
            return after_quoted
        return None
    if not stripped_header.endswith(_OPENCLAW_INBOUND_CONTEXT_MARKER):
        return None
    if after_header >= len(text):
        return after_header
    opening, cursor = _read_text_line(text, after_header)
    if not opening.strip().startswith("```"):
        return _consume_openclaw_unfenced_lines(text, after_header)
    while cursor <= len(text):
        line, next_cursor = _read_text_line(text, cursor)
        if line.strip() == "```":
            return next_cursor
        if next_cursor == cursor or cursor == len(text):
            break
        cursor = next_cursor
    return None


def _consume_openclaw_nexus_tasks(text: str, start: int) -> int | None:
    header, cursor = _read_text_line(text, start)
    if header.strip() != _OPENCLAW_NEXUS_OPEN_TASKS_HEADER:
        return None
    task_count = 0  # rebind-ok: counts matched task rows
    while cursor < len(text):
        line, next_cursor = _read_text_line(text, cursor)
        if not _OPENCLAW_NEXUS_TASK_LINE_RE.match(line.strip()):
            break
        task_count += 1
        cursor = next_cursor
    return cursor if task_count else None


def _consume_openclaw_banner_line(text: str, start: int) -> int | None:
    ts_match: Final = _OPENCLAW_TIMESTAMP_AT_RE.match(text, start)
    if ts_match is not None:
        return ts_match.end()
    line, after_line = _read_text_line(text, start)
    stripped: Final = line.strip()
    if not stripped:
        return None
    if stripped == _OPENCLAW_CURRENT_MESSAGE_MARKER:
        return after_line
    if stripped.startswith("Active goal: ") and _OPENCLAW_ACTIVE_GOAL_FRAGMENT in stripped:
        return after_line
    if _OPENCLAW_SESSION_HISTORY_NOTE_RE.match(stripped) or _OPENCLAW_RUNTIME_PREFACE_LINE_RE.match(stripped):
        return after_line
    return None


def _consume_openclaw_leading_item(text: str, start: int) -> int | None:
    meta_next: Final = _consume_openclaw_metadata_block(text, start)
    if meta_next is not None:
        return meta_next
    tasks_next: Final = _consume_openclaw_nexus_tasks(text, start)
    if tasks_next is not None:
        return tasks_next
    return _consume_openclaw_banner_line(text, start)


def direct_user_notice_ranges(text: str) -> tuple[tuple[int, int], ...]:
    cursor = _skip_blank_text_lines(text, 0)  # rebind-ok: advances past leading OpenClaw blocks
    while cursor < len(text):
        next_cursor = _consume_openclaw_leading_item(text, cursor)
        if next_cursor is None:
            break
        cursor = _skip_blank_text_lines(text, next_cursor)

    if cursor >= len(text) or text.startswith(OPENCLAW_IMAGE_RESULT_PREFIX, cursor):
        return ()

    end = len(text)  # rebind-ok: trimmed before trailing OpenClaw Runtime line
    for runtime in OPENCLAW_RUNTIME_LINE_RE.finditer(text, cursor):
        if not text[runtime.end() :].strip():
            end = runtime.start()
            break

    ranges: Final[list[tuple[int, int]]] = []  # mutable-ok: collects human-authored text slices
    for block in _OPENCLAW_RUNTIME_CONTEXT_BLOCK_RE.finditer(text, cursor, end):
        if text[cursor : block.start()].strip():
            ranges.append((cursor, block.start()))
        cursor = _skip_blank_text_lines(text, block.end())
    unclosed: Final = _OPENCLAW_UNCLOSED_RUNTIME_START_RE.search(text, cursor, end)
    tail_end: Final = unclosed.start() if unclosed is not None else end
    if text[cursor:tail_end].strip():
        ranges.append((cursor, tail_end))
    return tuple(ranges)


def _is_single_part_synthetic_text(text: str) -> bool:
    trimmed: Final = text.lstrip()
    if trimmed.startswith(_OPENCLAW_SYNTHETIC_RUNTIME_PREFIXES) and not direct_user_notice_ranges(text):
        return True
    return has_openclaw_user_wrapper(text) and not direct_user_notice_ranges(text)


def is_synthetic_user_message(message: object) -> bool:
    mapping: Final = as_str_mapping(message)
    if mapping is None or str(mapping.get("role") or "").lower() != "user":
        return False
    texts: Final = tuple(txt for txt in message_text_values(mapping) if txt.strip())
    if not texts:
        return False
    if all(_is_single_part_synthetic_text(txt) for txt in texts):
        return True
    if len(texts) > 1:
        joined: Final = "\n".join(texts)
        if joined.lstrip().startswith(_OPENCLAW_SYNTHETIC_RUNTIME_PREFIXES) and not direct_user_notice_ranges(joined):
            return True
    return False


def _header_map_indicates_openclaw(headers: object) -> bool:
    mapping: Final = as_str_mapping(headers)
    if mapping is None:
        return False
    for raw_key, raw_val in mapping.items():
        key = raw_key.strip().lower()
        if key.startswith("x-openclaw-"):
            return True
        if key in {"originator", "user-agent"} and isinstance(raw_val, str) and "openclaw" in raw_val.lower():
            return True
    return False


def _value_has_openclaw_system_marker(value: object, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if isinstance(value, str):
        if any(marker in value for marker in _OPENCLAW_SYSTEM_PROMPT_MARKERS):
            return True
        return "<available_skills>" in value and "SKILL.md" in value
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        return any(_value_has_openclaw_system_marker(item, depth + 1) for item in mapping.values())
    items: Final = as_object_list(value)
    if items is not None:
        return any(_value_has_openclaw_system_marker(item, depth + 1) for item in items)
    return False


def _items_indicate_openclaw(raw_items: object) -> bool:
    items: Final = as_object_list(raw_items)
    if items is None:
        return False
    for raw_item in items:
        if isinstance(raw_item, str):
            if has_openclaw_user_wrapper(raw_item):
                return True
            continue
        item_map = as_str_mapping(raw_item)
        if item_map is None:
            continue
        role = str(item_map.get("role") or "").lower()
        if role in FIXED_INSTRUCTION_ROLES and _value_has_openclaw_system_marker(item_map.get("content")):
            return True
        if any(has_openclaw_user_wrapper(txt) for txt in message_text_values(item_map)):
            return True
    return False


def is_openclaw_request(data: Mapping[str, object]) -> bool:
    for hdr_key in ("headers", "extra_headers", "raw_headers"):
        if _header_map_indicates_openclaw(data.get(hdr_key)):
            return True
    proxy_req: Final = as_str_mapping(data.get("proxy_server_request"))
    if proxy_req is not None and _header_map_indicates_openclaw(proxy_req.get("headers")):
        return True
    meta: Final = as_str_mapping(data.get("metadata"))
    if meta is not None and _header_map_indicates_openclaw(meta.get("headers")):
        return True
    if _value_has_openclaw_system_marker(data.get("instructions")) or _value_has_openclaw_system_marker(
        data.get("system")
    ):
        return True
    return _items_indicate_openclaw(data.get("messages")) or _items_indicate_openclaw(data.get("input"))


def _is_direct_user_message(message: object) -> bool:
    mapping: Final = as_str_mapping(message)
    return (
        mapping is not None
        and str(mapping.get("role") or "").lower() == "user"
        and not is_synthetic_user_message(mapping)
    )


def latest_direct_user_index(messages: Sequence[object]) -> int:
    return max((idx for idx, msg in enumerate(messages) if _is_direct_user_message(msg)), default=-1)


def _extract_direct_turn_texts(message: object) -> tuple[str, ...]:
    pieces: Final[list[str]] = []  # mutable-ok: collects direct user slices
    for txt in message_text_values(message):
        for start, end in direct_user_notice_ranges(txt):
            pieces.append(txt[start:end].strip())
    return tuple(pieces)


def notice_turn_key(data: Mapping[str, object], messages: Sequence[object], index: int) -> str:
    metadata: Final = as_str_mapping(data.get("metadata")) or {}
    turn_id: Final = metadata.get("turn_id")
    if isinstance(turn_id, str) and turn_id.strip():
        return f"turn_id:{turn_id.strip()}"
    if index < 0 or index >= len(messages):
        return ""
    target_msg: Final = messages[index]
    target_map: Final = as_str_mapping(target_msg)
    if target_map is not None:
        for field in ("message_id", "id"):
            val = target_map.get(field)
            if isinstance(val, str) and val.strip():
                return f"{field}:{val.strip()}"
    direct_texts: Final = _extract_direct_turn_texts(target_msg)
    if not direct_texts:
        return ""
    ordinal: Final = sum(1 for msg in messages[:index] if _is_direct_user_message(msg))
    material: Final = json.dumps([ordinal, list(direct_texts)], ensure_ascii=True)
    return hashlib.sha256(material.encode()).hexdigest()


def openclaw_runtime_session(messages: object) -> str:
    msg_list: Final = as_object_list(messages)
    if msg_list is None:
        return ""
    for raw_msg in reversed(msg_list):
        message = as_str_mapping(raw_msg)
        if message is None or message.get("role") != "user":
            continue
        for text in reversed(message_text_values(message)):
            matches = tuple(OPENCLAW_RUNTIME_LINE_RE.finditer(text))
            if matches:
                return matches[-1].group(1)
    return ""


def strip_replacement_notice(text: str) -> str:
    return _NOTICE_RE.sub("", text)


def strip_notices_from_history(messages: Sequence[object]) -> int:
    removed = 0  # rebind-ok: counts stripped assistant notices
    for message in messages:
        if not is_str_keyed_dict(message) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            cleaned = strip_replacement_notice(content)
            if cleaned != content:
                message["content"] = cleaned
                removed += 1
        else:
            parts = as_object_list(content)
            if parts is not None:
                for part in parts:
                    if is_text_part(part) and is_str_keyed_dict(part):
                        cleaned_part = strip_replacement_notice(str(part["text"]))
                        if cleaned_part != part["text"]:
                            part["text"] = cleaned_part
                            removed += 1
    return removed


def _strip_embedded_notices(messages: Sequence[object], *, is_context_summary: bool) -> int:
    removed = 0  # rebind-ok: counts stripped embedded notices
    for message in messages:
        if not is_str_keyed_dict(message) or (not is_context_summary and message.get("role") != "user"):
            continue
        is_dreaming = message.get("role") == "user" and any(
            txt.lstrip().startswith(_DREAMING_NARRATIVE_PROMPT_PREFIX) for txt in message_text_values(message)
        )
        content = message.get("content")
        fields: list[tuple[dict[str, object], str]] = []  # mutable-ok: writable message/part holders
        if isinstance(content, str):
            fields.append((message, "content"))
        else:
            parts = as_object_list(content)
            if parts is not None:
                fields.extend((part, "text") for part in parts if is_text_part(part) and is_str_keyed_dict(part))
        for holder, key in fields:
            updated, count = _EMBEDDED_NOTICE_RE.subn("", str(holder[key]))
            total_count = count
            final_text = updated
            if is_dreaming:
                dream_cleaned, frag_count = _DREAMING_NOTICE_FRAGMENT_RE.subn("", updated)
                final_text = dream_cleaned
                total_count += frag_count
            if total_count:
                holder[key] = final_text
                removed += total_count
    return removed


def clean_request_history(messages: Sequence[object]) -> bool:
    is_summary: Final = is_context_summary_request(messages)
    strip_notices_from_history(messages)
    removed: Final = _strip_embedded_notices(messages, is_context_summary=is_summary)
    if removed:
        verbose_proxy_logger.info("[LocalPresidio Notice Strip] embedded_notices=%d", removed)
    return is_summary


def apply_mandatory_request_protection(messages: Sequence[object], config: LocalPresidioConfig) -> int:
    clean_request_history(messages)
    redacted: Final = redact_execution_secrets_in_messages(messages, config)
    enforce_non_text_policy(messages, config, default_non_text_policy="pass")
    return redacted


def pick_notice_lang(user_text: str, configured_lang: str = "auto") -> str:
    if configured_lang in NOTICE_TEXTS:
        return configured_lang
    return "zh" if re.search(r"[\u4e00-\u9fff]", user_text or "") else "en"


def with_gmail_alias_context(masked: str, emails: Iterable[str], anonymizer: ConversationAnonymizer) -> str:
    domain: Final = anonymizer.email_domain_map.get("gmail.com")
    if not domain or f"@{domain}" not in masked or json_value_ranges(masked) is not None:
        return masked
    if not any(
        email.lower().endswith("@gmail.com") and (alias := anonymizer.entity_map.get(email)) and alias in masked
        for email in emails
    ):
        return masked
    if pick_notice_lang(masked) == "zh":
        return (
            f"{masked}\n\n（{domain} 下的地址是 Gmail 邮箱的隐私占位符，用户名和域名均由系统生成。"
            "请按 Gmail 处理，不要分析、拆分或纠正占位符，也不要据此判断原邮箱无效或要求重发。"
            "如需引用，请原样保留完整地址。不要向外部服务提交占位符。）"
        )
    return (
        f"{masked}\n\n(Addresses at {domain} are privacy placeholders for Gmail addresses. Both username and domain "
        "are synthetic. Do not analyze, split, or correct the placeholders, reject the original address on that "
        "basis, or ask for it again. Quote only the full unchanged address. Never submit placeholders to services.)"
    )


def mask_for_log(value: str) -> str:
    if len(value) <= 2:
        return "*" * len(value)
    return f"{value[:1]}{'*' * min(len(value) - 2, 6)}{value[-1:]}(len={len(value)})"


def notice_value_fingerprint(value: str, hmac_key: bytes) -> bytes:
    return hmac.digest(hmac_key, value.encode("utf-8", "surrogatepass"), "sha256")


def build_replacement_notice(
    shown: Mapping[str, str],
    lang: str = "en",
    *,
    original_mode: str = "full",
    max_items: int = 20,
) -> str:
    if not shown:
        return ""
    title, subtitle = NOTICE_TEXTS.get(lang, NOTICE_TEXTS["en"])
    items: Final = tuple(shown.items())
    limit: Final = min(max(max_items, 1), 20)
    lines: Final[list[str]] = []  # mutable-ok: formats markdown list items
    for original, fake in items[:limit]:
        raw_orig = (
            mask_for_log(original) if original_mode == "masked" or fake.strip().startswith("[REDACTED:") else original
        )
        clean_orig = " ".join(raw_orig.replace("`", "'").splitlines())
        clean_fake = " ".join(fake.strip().replace("`", "'").splitlines())
        lines.append(f"- `{clean_orig}` → `{clean_fake}`")
    if len(items) > limit:
        lines.append(f"- … +{len(items) - limit}")
    return "\n\n---\n" + title + subtitle + "\n" + "\n".join(lines)


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def restore_map_preview(restore_map: Mapping[str, str], limit: int = 20) -> tuple[str, ...]:
    max_items: Final = max(limit, 1)
    entries: Final = tuple(restore_map.items())
    preview: Final = tuple(
        f"{_collapse_ws(str(fake))}->{mask_for_log(str(orig))}" for fake, orig in entries[:max_items]
    )
    if len(entries) > max_items:
        return (*preview, f"... +{len(entries) - max_items}")
    return preview


def range_is_within_any(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(r_start <= start and end <= r_end for r_start, r_end in ranges)

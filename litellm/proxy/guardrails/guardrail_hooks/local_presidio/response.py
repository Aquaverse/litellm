from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from typing import Final

from litellm.cost.shared.guardrail_cost import object_items
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object

from .restorer import (
    ChatToolBuffer,
    chat_argument_edits,
    choice_has_tool_calls,
    get_container_field,
    restore_sensitive_text,
    set_container_field,
    stream_holdback,
)


async def display(
    text: str,
    *,
    restore: Mapping[str, str],
    allowed: Callable[[], Awaitable[bool]],
    left_context: str = "",
    final: bool = True,
    phone_tail_requested: bool = False,
) -> str:
    if not restore or not text:
        return text
    restored: Final = restore_sensitive_text(
        text, restore, left_context=left_context, allow_bare_tail=final and phone_tail_requested
    )
    return restored if restored != text and await allowed() else text


async def restore_response(
    response: object,
    *,
    restore: Mapping[str, str],
    tool_restore: Mapping[str, str],
    phone_tail_requested: bool,
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None = None,
    privacy_notice: Mapping[str, object] | None = None,
) -> None:
    choices: Final = object_items(get_container_field(response, "choices"))
    edits: Final[list[tuple[object, str, str]]] = []  # mutable-ok: authorize the client copy atomically
    for choice in choices:
        message = get_container_field(choice, "message")
        content = get_container_field(message, "content")
        if isinstance(content, str) and restore:
            visible = restore_sensitive_text(content, restore, allow_bare_tail=phone_tail_requested)
            if visible != content:
                edits.append((message, "content", visible))
        elif restore:
            for block in object_items(content):
                if get_container_field(block, "type") not in ("text", "output_text"):
                    continue
                text = get_container_field(block, "text")
                if isinstance(text, str):
                    visible = restore_sensitive_text(text, restore, allow_bare_tail=phone_tail_requested)
                    if visible != text:
                        edits.append((block, "text", visible))
        edits.extend(chat_argument_edits(message, tool_restore, tool_names))
    show: Final = privacy_notice and len(choices) == 1 and not choice_has_tool_calls(choices[0])
    if (edits or show) and await allowed():
        if show:
            set_container_field(response, "privacy_notice", privacy_notice)
        for target, key, replacement in edits:
            set_container_field(target, key, replacement)


def _event(event: Mapping[str, object], choice: Mapping[str, object]) -> str:
    return "data: " + json.dumps({**event, "choices": [choice]}) + "\n\n"


def _split_text(value: str, context: str, restore: Mapping[str, str], phone_tail_requested: bool) -> tuple[str, str]:
    possible_tail: Final = phone_tail_requested and not context and len(value) <= 32
    if possible_tail and re.fullmatch(r"\s*[0-9]{0,4}\s*", value):
        return "", value
    hold: Final = stream_holdback(value, context, restore)
    return (value[:-hold], value[-hold:]) if hold else (value, "")


async def _finish(
    event: Mapping[str, object],
    pending: str,
    context: str,
    tools: ChatToolBuffer,
    *,
    restore: Mapping[str, str],
    tool_restore: Mapping[str, str],
    phone_tail_requested: bool,
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None,
) -> str:
    visible: Final = restore_sensitive_text(
        pending, restore, left_context=context, allow_bare_tail=phone_tail_requested
    )
    original, converted = tools.finish(tool_restore, tool_names)
    disclose: Final = visible != pending or original != converted
    authorized: Final = disclose and await allowed()
    delta: Final[dict[str, object]] = {}  # mutable-ok: final delta carries only outstanding fields
    if pending:
        delta["content"] = visible if authorized else pending
    if original:
        delta["tool_calls"] = [
            {"index": i, "function": {"arguments": args}} for i, args in (converted if authorized else original).items()
        ]
    if not delta:
        return ""
    header: Final = {k: v for k, v in event.items() if k not in ("choices", "usage")}
    return _event(header, {"index": 0, "delta": delta, "finish_reason": None})


async def restore_stream(
    source: AsyncGenerator[str | bytes, None],
    *,
    restore: Mapping[str, str],
    tool_restore: Mapping[str, str],
    phone_tail_requested: bool,
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None = None,
    privacy_notice: Mapping[str, object] | None = None,
) -> AsyncGenerator[str, None]:
    pending = ""  # rebind-ok: text awaiting a token boundary
    context = ""  # rebind-ok: preceding context for numeric tails
    last: Mapping[str, object] = {}  # rebind-ok: retain SSE identifiers for a missing finish event
    tools: Final = ChatToolBuffer()
    has_tools = False  # rebind-ok: remember tools across fragmented deltas
    notice_sent = False  # rebind-ok: at most one terminal notice per request

    async def flush() -> str:
        nonlocal last
        if not last:
            return ""
        event: Final = last
        last = {}  # rebind-ok: finish, usage and DONE may all signal the same end
        return await _finish(
            event,
            pending,
            context,
            tools,
            restore=restore,
            tool_restore=tool_restore,
            phone_tail_requested=phone_tail_requested,
            allowed=allowed,
            tool_names=tool_names,
        )

    try:
        async for chunk in source:
            line = chunk.decode() if isinstance(chunk, bytes) else chunk
            event = loads_json_object(line[5:]) if line.startswith("data:") else None
            choices = object_items(event.get("choices")) if event else ()
            choice = as_str_mapping(choices[0]) if len(choices) == 1 else None
            if event is None or choice is None:
                done = line.startswith("data:") and line[5:].strip() == "[DONE]"
                usage = event is not None and event.get("usage") is not None
                if (done or usage) and (ending := await flush()):
                    yield ending
                yield line
                continue
            last = event
            delta = as_str_mapping(choice.get("delta")) or {}
            has_tools = has_tools or choice_has_tool_calls(choice)
            if tool_restore:
                tools.collect(delta)
            content = delta.get("content")
            if isinstance(content, str):
                ready, pending = _split_text(pending + content, context, restore, phone_tail_requested)
                visible = await display(ready, restore=restore, allowed=allowed, left_context=context, final=False)
                context = (context + visible)[-128:]
                set_container_field(delta, "content", visible)
            if choice.get("finish_reason") is not None:
                if delta:
                    yield _event({k: v for k, v in event.items() if k != "usage"}, {**choice, "finish_reason": None})
                if tail := await flush():
                    yield tail
                show = (
                    bool(privacy_notice)
                    and not notice_sent
                    and not has_tools
                    and choice["finish_reason"] == "stop"
                    and await allowed()
                )
                notice_sent = notice_sent or show
                header = {**event, "privacy_notice": privacy_notice} if show else event
                yield _event(header, {**choice, "delta": {}})
            else:
                yield _event(event, choice)
        if remaining := await flush():
            yield remaining
    finally:
        await source.aclose()

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.rust_bridge import _rust

from .contact_checks import ContactCheckFilter, hide_check_results
from .notices import NoticeBuffer, strip_replacement_notice
from .reply_fields import MAX_REPLY_CHARS, ReplyFields
from .restorer import (
    ChatToolBuffer,
    TextRestorer,
    chat_argument_edits,
    choice_has_tool_calls,
    get_container_field,
    restore_sensitive_text,
    set_container_field,
    stream_restorer,
)
from .stream_bytes import provider_lines


async def display(
    text: str,
    *,
    restore: Mapping[str, str],
    allowed: Callable[[], Awaitable[bool]],
    left_context: str = "",
    final: bool = True,
    phone_tail_requested: bool = False,
    hidden_checks: frozenset[str] = frozenset(),
    reply_fields: ReplyFields | None = None,
) -> str:
    visible: Final = strip_replacement_notice(text) if final and not left_context else text
    filtered: Final = hide_check_results(visible, hidden_checks)
    safe: Final = reply_fields.validate(filtered) if reply_fields and final and not left_context else filtered
    if not restore or not safe:
        return safe
    restored: Final = restore_sensitive_text(
        safe, restore, left_context=left_context, allow_bare_tail=final and phone_tail_requested
    )
    return restored if restored != safe and await allowed() else safe


def _discard_provider_notices(response: object) -> bool:
    def containers() -> Iterator[object]:
        yield response
        for choice in object_items(get_container_field(response, "choices")):
            yield choice
            for field in ("message", "delta"):
                message = get_container_field(choice, field)
                if message is not None:
                    yield message
                    yield from object_items(get_container_field(message, "content"))

    removed = False  # rebind-ok: a passthrough event needs re-encoding only if a notice was present
    for container in containers():
        fields = container if is_str_keyed_dict(container) else get_container_field(container, "model_extra")
        if is_str_keyed_dict(fields) and "privacy_notice" in fields:
            fields.pop("privacy_notice")
            removed = True
    return removed


def _visible_blocks(content: object) -> Iterator[tuple[object, str]]:
    def texts() -> Iterator[tuple[object, str]]:
        for block in object_items(content):
            text = get_container_field(block, "text")
            if isinstance(text, str) and get_container_field(block, "type") in ("text", "output_text"):
                yield block, text

    blocks: Final = tuple(texts())
    visible_text: Final = strip_replacement_notice("".join(text for _, text in blocks))
    remaining = len(visible_text)  # rebind-ok: split at original offsets
    for block, text in blocks:
        visible = text[:remaining]
        remaining -= len(visible)
        yield block, visible


async def restore_response(
    response: object,
    *,
    restore: Mapping[str, str],
    tool_restore: Mapping[str, str],
    phone_tail_requested: bool,
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None = None,
    privacy_notice: Mapping[str, object] | None = None,
    hidden_checks: frozenset[str] = frozenset(),
    reply_fields: ReplyFields | None = None,
) -> None:
    _discard_provider_notices(response)
    choices: Final = object_items(get_container_field(response, "choices"))
    edits: Final[list[tuple[object, str, str]]] = []  # mutable-ok: authorize the client copy atomically
    restorer: Final = TextRestorer(restore)

    def prepare(target: object, key: str, text: str, fields: ReplyFields | None = None) -> None:
        filtered: Final = hide_check_results(text, hidden_checks)
        safe: Final = fields.validate(filtered) if fields else filtered
        if safe != get_container_field(target, key):
            set_container_field(target, key, safe)
        if restore:
            visible: Final = restorer.restore(safe, allow_bare_tail=phone_tail_requested)
            if visible != safe:
                edits.append((target, key, visible))

    for choice in choices:
        message = get_container_field(choice, "message")
        content = get_container_field(message, "content")
        if isinstance(content, str):
            complete = (
                get_container_field(choice, "finish_reason") == "stop"
                and not choice_has_tool_calls(choice)
                and not get_container_field(message, "refusal")
            )
            prepare(message, "content", strip_replacement_notice(content), reply_fields if complete else None)
        else:
            for block, text in _visible_blocks(content):
                prepare(block, "text", text)
        edits.extend(chat_argument_edits(message, tool_restore, tool_names))
    show: Final = privacy_notice and len(choices) == 1 and not choice_has_tool_calls(choices[0])
    if (edits or show) and await allowed():
        if show:
            set_container_field(response, "privacy_notice", privacy_notice)
        for target, key, replacement in edits:
            set_container_field(target, key, replacement)


def _event(event: Mapping[str, object], choice: Mapping[str, object]) -> str:
    return "data: " + json.dumps({**event, "choices": [choice]}) + "\n\n"


def _provider_event(line: str) -> tuple[str, Mapping[str, object] | None]:
    event: Final = loads_json_object(line[5:]) if line.startswith("data:") else None
    if event and _discard_provider_notices(event):
        return "data: " + json.dumps(event) + "\n\n", event
    return line, event


async def _finish(
    event: Mapping[str, object],
    kernel: _rust.PresidioStream,
    tools: ChatToolBuffer,
    *,
    tool_restore: Mapping[str, str],
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None,
    tail: str,
) -> str:
    visible, unchanged, _ = kernel.feed("", tail, True)
    pending: Final = visible if unchanged is None else unchanged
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


class _ReplyBuffer:
    def __init__(self, fields: ReplyFields | None, hidden_checks: frozenset[str]) -> None:
        self._fields = fields
        self._notice: Final = NoticeBuffer()
        self._checks: Final = ContactCheckFilter(hidden_checks) if hidden_checks else None
        self._line: Final[list[str]] = []  # mutable-ok: retain an incomplete line across deltas
        self.refused = False
        self._parts: Final[list[str]] = []  # mutable-ok: buffer a bounded structured answer until validation
        self._length = 0

    def feed(self, content: str) -> str:
        return self._feed_visible(self._notice.feed(content))

    def _feed_visible(self, content: str) -> str:
        if not self._fields:
            return self._feed_lines(content)
        self._length += len(content)
        if self._length > MAX_REPLY_CHARS:
            self._fields = None
            return self._feed_lines(self._take() + content)
        if content:
            self._parts.append(content)
        return ""

    def _feed_lines(self, content: str) -> str:
        if not self._checks:
            return content
        prefix, newline, suffix = content.rpartition("\n")
        if not newline:
            self._line.append(suffix)
            return ""
        ready: Final = self._checks.apply("".join(self._line) + prefix + newline)
        self._line.clear()
        self._line.append(suffix)
        return ready

    def _take(self) -> str:
        text: Final = "".join(self._parts)
        self._parts.clear()
        return text

    def finish(self, complete: bool) -> str:
        ready: Final = self._feed_visible(self._notice.finish())
        pending: Final = "".join(self._line) + self._take()
        self._line.clear()
        safe: Final = self._checks.apply(pending) if self._checks else pending
        return ready + (self._fields.validate(safe) if complete and self._fields and not self.refused else safe)


def _failed_finish(choice: Mapping[str, object]) -> bool:
    fields: Final = as_str_mapping(choice.get("provider_specific_fields")) or {}
    reasons: Final = (choice["finish_reason"], fields.get("native_finish_reason"))
    return any(
        isinstance(reason, str) and reason.casefold() in ("error", "network_error", "failed", "cancelled", "canceled")
        for reason in reasons
    )


async def _close_stream(
    source: AsyncGenerator[str | bytes, None],
    on_complete: Callable[[bool], Awaitable[None]] | None,
    completed: bool,
) -> None:
    closed = False  # rebind-ok: failed cleanup must still trigger the completion callback
    try:
        await source.aclose()
        closed = True  # rebind-ok: only a clean close can confirm delivery
    finally:
        if on_complete is not None:
            await on_complete(closed and completed)


async def restore_stream(
    source: AsyncGenerator[str | bytes, None],
    *,
    restore: Mapping[str, str],
    tool_restore: Mapping[str, str],
    phone_tail_requested: bool,
    allowed: Callable[[], Awaitable[bool]],
    tool_names: frozenset[str] | None = None,
    privacy_notice: Mapping[str, object] | None = None,
    hidden_checks: frozenset[str] = frozenset(),
    reply_fields: ReplyFields | None = None,
    on_complete: Callable[[bool], Awaitable[None]] | None = None,
) -> AsyncGenerator[str, None]:
    kernel: Final = stream_restorer(restore, managed=True, bare_tail=phone_tail_requested)
    last: Mapping[str, object] = {}  # rebind-ok: retain SSE identifiers for a missing finish event
    tools: Final = ChatToolBuffer()
    has_tools = False  # rebind-ok: remember tools across fragmented deltas
    notice_sent = False  # rebind-ok: at most one terminal notice per request

    reply: Final = _ReplyBuffer(reply_fields, hidden_checks)

    async def flush(*, complete: bool = False) -> str:
        nonlocal last
        if not last:
            return ""
        event: Final = last
        last = {}  # rebind-ok: finish, usage and DONE may all signal the same end
        tail: Final = reply.finish(complete and not has_tools)
        return await _finish(
            event,
            kernel,
            tools,
            tail=tail,
            tool_restore=tool_restore,
            allowed=allowed,
            tool_names=tool_names,
        )

    finished = False  # rebind-ok: a terminal choice and a DONE marker can arrive separately
    failed = False  # rebind-ok: an error frame invalidates any subsequent synthetic end marker
    done = False  # rebind-ok: cancellation may end iteration before the first frame
    try:
        async for chunk in provider_lines(source):
            line, event = _provider_event(chunk)
            choices = object_items(event.get("choices")) if event else ()
            choice = as_str_mapping(choices[0]) if len(choices) == 1 else None
            failed = failed or (event is not None and event.get("error") is not None)
            if event is None or choice is None:
                marker = line.startswith("data:") and line[5:].strip() == "[DONE]"
                done = done or marker
                usage = event is not None and event.get("usage") is not None
                if (marker or usage) and (ending := await flush()):
                    yield ending
                yield line
                continue
            last = event
            delta = as_str_mapping(choice.get("delta")) or {}
            has_tools = has_tools or choice_has_tool_calls(choice)
            if tool_restore:
                tools.collect(delta)
            content = delta.get("content")
            if delta.get("refusal"):
                reply.refused = True
            if isinstance(content, str):
                candidate, unchanged, _ = kernel.feed("", reply.feed(content), False)
                if unchanged is not None and not await allowed():
                    kernel.denied()
                    set_container_field(delta, "content", unchanged)
                else:
                    set_container_field(delta, "content", candidate)
                if "\ufffd" in content or "\ufffd" in candidate:
                    verbose_proxy_logger.warning(
                        "stream_utf8 stage=managed before_restore=%d after_restore=%d",
                        content.count("\ufffd"),
                        candidate.count("\ufffd"),
                    )
            if choice.get("finish_reason") is not None:
                finished = True
                failed = failed or _failed_finish(choice)
                if delta:
                    yield _event({k: v for k, v in event.items() if k != "usage"}, {**choice, "finish_reason": None})
                if tail := await flush(complete=choice["finish_reason"] == "stop"):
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
    except (Exception, asyncio.CancelledError):
        failed = True  # rebind-ok: a read error invalidates even a previous DONE marker
        raise
    finally:
        await _close_stream(source, on_complete, completed=done and finished and not failed)

"""OpenAI function tools and privacy processing for managed chat."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import Annotated, Final, Literal, Self, TypeAlias

from fastapi import HTTPException
from pydantic import Field, JsonValue, TypeAdapter, model_validator
from pydantic_core import PydanticCustomError

from . import privacy as policies
from .chat_analysis import ManagedSession, ScanContext, trusted_tool
from .models import MAX_ARGUMENT_CHARS, MAX_CHAT_CHARS, MAX_TOOL_CALLS
from .notices import clean_request_history, latest_direct_user_index
from .privacy import Contract, Preferences, Privacy, Protection, Source, protect
from .recognizers import CREDENTIAL_FIELD_RE

_Name: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
_CallId: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.:-]{1,256}$")]
_ARGUMENTS: Final = TypeAdapter(dict[str, JsonValue])


class FunctionName(Contract):
    name: _Name


class Function(FunctionName):
    description: str | None = Field(default=None, repr=False)
    parameters: Mapping[str, JsonValue] | None = Field(default=None, repr=False)
    strict: bool | None = None


class Tool(Contract):
    type: Literal["function"]
    function: Function


class ToolChoice(Contract):
    type: Literal["function"]
    function: FunctionName


class Invocation(FunctionName):
    arguments: str = Field(repr=False, max_length=MAX_ARGUMENT_CHARS)


class ToolCall(Contract):
    id: _CallId
    type: Literal["function"]
    function: Invocation


class MessageFields(Contract):
    role: Literal["user", "assistant", "system", "developer", "tool"]
    name: _Name | None = None
    tool_call_id: _CallId | None = None
    tool_calls: tuple[ToolCall, ...] | None = Field(default=None, min_length=1, max_length=MAX_TOOL_CALLS)
    reasoning_content: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def check_role(self) -> Self:
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise PydanticCustomError("invalid_tool_call_id_role", "Only tool messages require a tool call ID")
        if self.role != "assistant" and (self.tool_calls or self.reasoning_content is not None):
            raise PydanticCustomError("invalid_assistant_fields", "Expected assistant tool calls or reasoning")
        return self


class Message(MessageFields):
    content: str = Field(max_length=MAX_CHAT_CHARS, repr=False)


_PHONE_CONTEXT: Final = re.compile(r"(?:电话|手机|主号|副号|备用号|联系号码|\b(?:phone|mobile|tel)\b)", re.I)
_TAIL_QUESTION: Final = re.compile(
    r"(?:尾号|尾数|(?:最后|后|末)\s*(?:四|4)\s*位|\blast\s+(?:four|4)\s+digits?\b)", re.I
)


def phone_tail_requested(latest: Message) -> bool:
    if latest.role != "user":
        return False
    question: Final = latest.content[-512:]
    return bool(_PHONE_CONTEXT.search(question) and _TAIL_QUESTION.search(question))


def _rewrite(value: JsonValue, visit: Callable[[str], str], key: str = "") -> JsonValue:
    if isinstance(value, dict):
        return {_fixed(name, visit): _rewrite(item, visit, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item, visit, key) for item in value]
    if value is None or isinstance(value, bool):
        return value
    if CREDENTIAL_FIELD_RE.fullmatch(key):
        assignment: Final = f"{key}={json.dumps(value, ensure_ascii=False)}"
        if visit(assignment) != assignment:
            return "[REDACTED]"
        return value
    text: Final = visit(str(value))
    return text if text != str(value) else value


class _ProtectedIdentifier(Exception):
    pass


def _fixed(text: str, visit: Callable[[str], str]) -> str:
    if visit(text) != text:
        raise _ProtectedIdentifier
    return text


def _call(call: ToolCall, visit: Callable[[str], str]) -> ToolCall:
    _fixed(call.id, visit)
    _fixed(call.function.name, visit)
    args: Final = _ARGUMENTS.validate_json(call.function.arguments)
    rewritten: Final = _rewrite(args, visit)
    return call.model_copy(
        update={
            "function": call.function.model_copy(
                update={"arguments": json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))}
            )
        }
    )


def _message(msg: Message, content: str, visit: Callable[[str], str]) -> Message:
    if msg.name:
        _fixed(msg.name, visit)
    if msg.tool_call_id:
        _fixed(msg.tool_call_id, visit)
    return msg.model_copy(
        update={
            "content": content,
            "reasoning_content": visit(msg.reasoning_content) if msg.reasoning_content else msg.reasoning_content,
            "tool_calls": tuple(_call(call, visit) for call in msg.tool_calls) if msg.tool_calls else None,
        }
    )


def _tool(tool: Tool, visit: Callable[[str], str]) -> Tool:
    fn: Final = tool.function
    _fixed(fn.name, visit)
    return tool.model_copy(
        update={
            "function": fn.model_copy(
                update={
                    "description": visit(fn.description) if fn.description else fn.description,
                    "parameters": _rewrite(dict(fn.parameters), visit) if fn.parameters is not None else None,
                }
            )
        }
    )


def protect_chat(
    messages: tuple[Message, ...],
    tools: tuple[Tool, ...] | None,
    sources: tuple[Source, ...],
    privacy: Privacy,
    prefs: Preferences,
    image_texts: tuple[str, ...] = (),
    *,
    session: ManagedSession | None = None,
    metadata: Mapping[str, object] | None = None,
    message_indexes: tuple[int, ...] = (),
) -> tuple[Protection, tuple[Message, ...], tuple[Tool, ...] | None]:
    # Collect decoded JSON leaves with the message bodies so one request shares one alias map.
    parts: Final[list[tuple[Source, str]]] = []  # mutable-ok: ordered traversal of nested tool arguments

    def collect(source: Source, text: str) -> str:
        if len(parts) >= 20000:
            raise HTTPException(422, "too_many_tool_fields")
        parts.append((source, text))
        return text

    try:
        for msg, src in zip(messages, sources, strict=True):
            _message(msg, msg.content, partial(collect, src))
        first: Final = len(messages) + len(parts)
        trusted: Final[set[int]] = set()  # mutable-ok: record each verified definition's field offsets
        for tool in tools or ():
            start = len(messages) + len(parts)
            _tool(tool, partial(collect, "body"))
            fn = tool.function
            if privacy.scope == "user" and prefs.body_opt_in and trusted_tool(fn.name, fn.description, fn.parameters):
                trusted.update(range(start, len(messages) + len(parts)))
    except ValueError as exc:
        raise HTTPException(422, "invalid_tool_arguments") from exc
    definitions: Final = range(first, len(messages) + len(parts))
    for text in image_texts:
        collect("attachment", text)
    if sum(len(text) for _, text in parts) + sum(len(m.content) for m in messages) > MAX_CHAT_CHARS:
        raise HTTPException(422, "managed_text_limit")
    # Strip client-only notices before scanning the next turn, after checking the original request size.
    history: Final = tuple({"role": msg.role, "content": msg.content} for msg in messages)
    summary: Final = clean_request_history(history)
    bodies: Final[tuple[tuple[Source, str], ...]] = tuple(
        (source, msg["content"]) for source, msg in zip(sources, history, strict=True)
    )
    instructions: Final = frozenset(
        i for i, message in enumerate(messages) if message.role in ("system", "developer") and sources[i] == "body"
    )
    dialogue: Final = frozenset(
        i
        for i, msg in enumerate(messages)
        if msg.role in ("system", "developer", "user", "assistant") and sources[i] == "body"
    )
    users: Final = frozenset(i for i in dialogue if messages[i].role == "user")
    acknowledgements: Final = frozenset(
        i
        for i in dialogue
        if messages[i].role == "assistant"
        and not messages[i].tool_calls
        and messages[i].reasoning_content is None
        and messages[i].content in ("OK", "Okay", "Done", "好的", "收到", "明白")
    )
    detector: Final = policies.gateway_detector()
    latest: Final = latest_direct_user_index(history)
    notice_users: Final = frozenset(
        i
        for i in users
        if not summary
        and (
            detector.config.show_replacements_scope == "all"
            or i == latest
            or (message_indexes and latest >= 0 and message_indexes[i] == message_indexes[latest])
        )
    )
    context: Final = ScanContext(
        session=session,
        definitions=definitions,
        trusted=frozenset(trusted),
        instructions=instructions,
        dialogue=dialogue,
        users=users,
        notice_users=notice_users,
        tool_inputs=frozenset(i for i, msg in enumerate(messages) if tools and msg.role in ("user", "tool")),
        acknowledgements=acknowledgements,
    )
    protected: Final = protect(
        bodies + tuple(parts), privacy, prefs, detector=detector, context=context, metadata=metadata
    )
    if protected.blocked:
        return protected, (), None
    values: Final = iter(protected.texts[len(messages) :])

    def rewrite(_: str) -> str:
        return next(values)

    try:
        return (
            protected,
            tuple(
                _message(m, text, rewrite) for m, text in zip(messages, protected.texts[: len(messages)], strict=True)
            ),
            tuple(_tool(t, rewrite) for t in tools) if tools is not None else None,
        )
    except _ProtectedIdentifier:
        # Changing an identifier can silently redirect a tool call or break its JSON schema.
        return replace(protected, blocked=True), (), None

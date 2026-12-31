"""OpenAI function tools and privacy processing for managed chat."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from itertools import chain, groupby
from types import MappingProxyType
from typing import Annotated, Final, Literal, Protocol, Self, TypeAlias

from fastapi import HTTPException
from pydantic import Field, JsonValue, TypeAdapter, model_validator
from pydantic_core import PydanticCustomError

from . import privacy as policies
from .attachment_vision import PageBatch
from .chat_analysis import ManagedSession, ScanContext, trusted_tool
from .input_sources import InputRanges, input_range_slice, openclaw_input_ranges
from .models import MAX_ARGUMENT_CHARS, MAX_CHAT_CHARS, MAX_TOOL_CALLS, SpanTuple
from .notices import (
    breaks_after_notice_removal,
    clean_request_history,
    has_tool_result_envelope,
    latest_direct_user_index,
    reads_skill_instructions,
)
from .privacy import Category, Contract, Preferences, Privacy, Protection, Source, protect
from .recognizers import CREDENTIAL_FIELD_RE

_Name: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
_CallId: TypeAlias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.:-]{1,256}$")]
_ARGUMENTS: Final = TypeAdapter(dict[str, JsonValue])
_TOOL_SYMBOL: Final = re.compile(r"[A-Za-z_$][A-Za-z0-9_$-]{0,127}")
_CALL_SYMBOL: Final = re.compile(
    r"(?:call|toolu)[_:-][A-Za-z0-9_.:-]+|[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}"
)
_NUMERIC_CALL_ID: Final = re.compile(r"(?:function-call-|call[_:-])-?[0-9]{16,19}")
_SCHEMA_MAPS: Final = frozenset(("properties", "$defs", "definitions"))
_SUBSCHEMAS: Final = frozenset(("items", "additionalProperties", "not", "if", "then", "else"))
_SCHEMA_ARRAYS: Final = frozenset(("allOf", "anyOf", "oneOf", "prefixItems"))
_SCHEMA_KEYS: Final = (
    _SCHEMA_MAPS
    | _SUBSCHEMAS
    | _SCHEMA_ARRAYS
    | {"$ref", "type", "title", "description", "required", "enum", "default", "examples", "const", "format", "pattern"}
)
_Schemas: TypeAlias = Mapping[str, Mapping[str, JsonValue] | None]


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
    privacy_notice: object = Field(default=None, exclude=True, repr=False)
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


_Field: TypeAlias = Literal["data", "description", "symbol", "numeric_call_id", "metadata"]


class _Visit(Protocol):
    def __call__(self, text: str, /, *, field: _Field = "data") -> str: ...


def _rewrite(
    value: JsonValue, visit: _Visit, key: str = "", *, schema: Mapping[str, JsonValue] | None = None
) -> JsonValue:
    if isinstance(value, dict):
        properties: Final = schema.get("properties") if schema else None
        declared: Final[Mapping[str, JsonValue]] = properties if isinstance(properties, dict) else {}
        return {
            _fixed(name, visit, symbol=name in declared): _rewrite(
                item, visit, name, schema=child if isinstance(child := declared.get(name), dict) else None
            )
            for name, item in value.items()
        }
    if isinstance(value, list):
        items: Final = schema.get("items") if schema else None
        return [_rewrite(item, visit, key, schema=items if isinstance(items, dict) else None) for item in value]
    if value is None or isinstance(value, bool):
        return value
    if CREDENTIAL_FIELD_RE.fullmatch(key):
        assignment: Final = f"{key}={json.dumps(value, ensure_ascii=False)}"
        if visit(assignment, field="metadata") != assignment:
            return "[REDACTED]"
        return value
    text: Final = visit(str(value))
    return text if text != str(value) else value


class _ProtectedIdentifier(Exception):
    pass


def _fixed(text: str, visit: _Visit, *, symbol: bool = False, call_id: bool = False) -> str:
    identifier: Final = (symbol or call_id) and _TOOL_SYMBOL.fullmatch(text) is not None
    field: Final[_Field] = (
        "numeric_call_id"
        if call_id and _NUMERIC_CALL_ID.fullmatch(text)
        else "symbol"
        if identifier or (call_id and _CALL_SYMBOL.fullmatch(text))
        else "metadata"
    )
    if visit(text, field=field) != text:
        raise _ProtectedIdentifier
    return text


def _schema(value: JsonValue, visit: _Visit) -> JsonValue:
    if not isinstance(value, dict):
        return _rewrite(value, visit)
    properties: Final = value.get("properties")

    def field(key: str, item: JsonValue) -> JsonValue:
        if key == "description" and isinstance(item, str):
            return visit(item, field="description")
        if key in _SCHEMA_MAPS and isinstance(item, dict):
            return {_fixed(name, visit, symbol=True): _schema(child, visit) for name, child in item.items()}
        if key == "required" and isinstance(item, list) and isinstance(properties, dict):
            return [
                _fixed(name, visit, symbol=True)
                if isinstance(name, str) and name in properties
                else _rewrite(name, visit)
                for name in item
            ]
        if key in _SUBSCHEMAS:
            return _schema(item, visit)
        if key in _SCHEMA_ARRAYS and isinstance(item, list):
            return [_schema(child, visit) for child in item]
        # Examples, defaults and enum values are user data, even when their keys resemble schema keywords.
        return _rewrite(item, visit, key)

    return {_fixed(key, visit, symbol=key in _SCHEMA_KEYS): field(key, item) for key, item in value.items()}


def _call(call: ToolCall, visit: _Visit, schemas: _Schemas) -> ToolCall:
    _fixed(call.id, visit, call_id=True)
    _fixed(call.function.name, visit, symbol=True)
    args: Final = _ARGUMENTS.validate_json(call.function.arguments)
    rewritten: Final = _rewrite(args, visit, schema=schemas.get(call.function.name))
    return call.model_copy(
        update={
            "function": call.function.model_copy(
                update={"arguments": json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))}
            )
        }
    )


def _message(
    msg: Message, content: str, visit: _Visit, schemas: _Schemas, skill_calls: frozenset[str] = frozenset()
) -> Message:
    if msg.name:
        _fixed(msg.name, visit, symbol=msg.role == "tool")
    if msg.tool_call_id:
        _fixed(msg.tool_call_id, visit, call_id=True)
    return msg.model_copy(
        update={
            "content": content,
            "reasoning_content": visit(msg.reasoning_content, field="metadata")
            if msg.reasoning_content
            else msg.reasoning_content,
            "tool_calls": tuple(
                _call(call, partial(visit, field="metadata") if call.id in skill_calls else visit, schemas)
                for call in msg.tool_calls
            )
            if msg.tool_calls
            else None,
        }
    )


def _tool(tool: Tool, visit: _Visit) -> Tool:
    fn: Final = tool.function
    _fixed(fn.name, visit, symbol=True)
    return tool.model_copy(
        update={
            "function": fn.model_copy(
                update={
                    "description": visit(fn.description, field="description") if fn.description else fn.description,
                    "parameters": _schema(dict(fn.parameters), visit) if fn.parameters is not None else None,
                }
            )
        }
    )


def _user_inputs(
    messages: tuple[Message, ...],
    bodies: tuple[tuple[Source, str], ...],
    message_indexes: tuple[int, ...],
    metadata: Mapping[str, object] | None,
) -> tuple[Mapping[int, InputRanges], frozenset[int], frozenset[int]]:
    # File expansion splits a single user message. An image after a tool-result banner belongs to that banner.
    groups: Final = tuple(
        tuple(group)
        for _, group in groupby(range(len(messages)), message_indexes.__getitem__ if message_indexes else None)
    )
    turns: Final = tuple(
        {
            "role": messages[group[0]].role,
            "tool_calls": messages[group[0]].tool_calls,
            "content": "\n".join(bodies[i][1] for i in group if bodies[i][0] == "body"),
        }
        for group in groups
    )
    user_texts: Final = (
        {
            position: "".join(messages[i].content for i in group if bodies[i][0] == "body")
            for position, group in enumerate(groups)
            if messages[group[0]].role == "user"
        }
        if metadata and "openclaw_input" in metadata
        else {}
    )
    # Offsets refer to wire text before stripping notices.
    explicit: Final = {
        position: ranges
        for position, ranges in openclaw_input_ranges(metadata, user_texts).items()
        if all(messages[i].content == bodies[i][1] for i in groups[position] if bodies[i][0] == "body")
    }

    def expanded_ranges() -> Iterator[tuple[int, InputRanges]]:
        for position, ranges in explicit.items():
            offset = 0  # Count only text code points in this wire message.
            for i in groups[position]:
                if bodies[i][0] == "body":
                    length = len(bodies[i][1])
                    yield i, input_range_slice(ranges, offset, length)
                    offset += length

    latest: Final = latest_direct_user_index(turns, input_ranges=explicit)
    selected: Final = frozenset(groups[latest]) if latest >= 0 else frozenset[int]()
    login_groups: Final = (
        group
        for group in groups
        if len(group) > 1
        and messages[group[0]].role == "user"
        and any(bodies[i][0] == "body" and policies.has_login_context(bodies[i][1]) for i in group)
    )
    return MappingProxyType(dict(expanded_ranges())), selected, frozenset(chain.from_iterable(login_groups))


def _ocr_ranges_after_cleanup(original: str, cleaned: str, ranges: InputRanges) -> InputRanges:
    if original == cleaned or not ranges:
        return ranges
    # Embedded images follow the document text. Accept a shifted prefix only if the complete OCR suffix is intact.
    shift: Final = len(original) - len(cleaned)
    if shift > ranges[0][0] or not cleaned.endswith(original[ranges[0][0] :]):
        raise HTTPException(422, "ambiguous_attachment")
    return tuple((start - shift, end - shift) for start, end in ranges)


def _check_size(fields: Sequence[tuple[Source, str]], messages: tuple[Message, ...]) -> None:
    if sum(len(text) for _, text in fields) + sum(len(m.content) for m in messages) > MAX_CHAT_CHARS:
        raise HTTPException(422, "managed_text_limit")


def _inspect_chat(
    inspect: Callable[[tuple[tuple[Source, str], ...], ScanContext], Protection],
    fields: tuple[tuple[Source, str], ...],
    messages: tuple[Message, ...],
    context: ScanContext,
) -> Protection:
    try:
        return inspect(fields, context)
    except policies.PageTextChanged:
        if not context.pending_pages:
            raise
        # Realign the local rules before any aliases are issued. Reuse the completed vision result.
        pages: Final = dict(zip(context.ocr_fields, context.pending_pages.classified, strict=True))
        rescanned: Final = replace(
            context, pending_pages=None, visual={**context.visual, **{i: page.spans for i, page in pages.items()}}
        )
        updated: Final[tuple[tuple[Source, str], ...]] = tuple(
            (src, pages[i].scan.text if i in pages else text) for i, (src, text) in enumerate(fields, len(messages))
        )
        _check_size(updated, messages)
        return inspect(updated, rescanned)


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
    word_breaks: Mapping[int, frozenset[int]] = MappingProxyType({}),
    ocr_ranges: Mapping[int, InputRanges] = MappingProxyType({}),
    image_positions: tuple[int, ...] = (),
    visual_spans: tuple[tuple[SpanTuple, ...], ...] = (),
    pending_pages: PageBatch | None = None,
    visual_names: frozenset[int] = frozenset(),
    blocked_pages: tuple[Category, ...] = (),
    unreadable_image: bool = False,
) -> tuple[Protection, tuple[Message, ...], tuple[Tool, ...] | None]:
    # Collect decoded JSON leaves with the message bodies so one request shares one alias map.
    schemas: Final = {tool.function.name: tool.function.parameters for tool in tools or ()}
    parts: Final[list[tuple[Source, str]]] = []  # mutable-ok: ordered traversal of nested tool arguments
    symbols: Final[dict[int, _Field]] = {}  # mutable-ok: track structural positions alongside the ordered input fields
    trusted: Final[set[int]] = set()  # mutable-ok: verified definitions and tool descriptions
    metadata_fields: Final[set[int]] = set()  # mutable-ok: record structural fields during traversal

    def collect(source: Source, text: str, *, field: _Field = "data") -> str:
        if len(parts) >= 20000:
            raise HTTPException(422, "too_many_tool_fields")
        if field != "data":
            metadata_fields.add(len(messages) + len(parts))
        if field == "description":
            trusted.add(len(messages) + len(parts))
        if field in ("symbol", "numeric_call_id"):
            symbols[len(messages) + len(parts)] = field
        parts.append((source, text))
        return text

    skill_calls: Final = frozenset(
        call.id
        for call in chain.from_iterable(m.tool_calls or () for m in messages)
        if reads_skill_instructions({"name": call.function.name, "arguments": call.function.arguments})
    )
    try:
        for msg, src in zip(messages, sources, strict=True):
            _message(msg, msg.content, partial(collect, src), schemas, skill_calls)
        first: Final = len(messages) + len(parts)
        for tool in tools or ():
            start = len(messages) + len(parts)
            _tool(tool, partial(collect, "body"))
            fn = tool.function
            if privacy.scope != "all" and prefs.body_opt_in and trusted_tool(fn.name, fn.description, fn.parameters):
                trusted.update(range(start, len(messages) + len(parts)))
    except ValueError as exc:
        raise HTTPException(422, "invalid_tool_arguments") from exc
    definitions: Final = range(first, len(messages) + len(parts))
    for text in image_texts:
        collect("attachment", text)
    _check_size(parts, messages)
    # Strip client-only notices before scanning the next turn, after checking the original request size.
    history: Final = tuple({"role": msg.role, "content": msg.content} for msg in messages)
    summary: Final = clean_request_history(history)
    bodies: Final[tuple[tuple[Source, str], ...]] = tuple(
        (source, msg["content"]) for source, msg in zip(sources, history, strict=True)
    )
    layout_breaks: Final = {
        i: breaks if messages[i].content == bodies[i][1] else breaks_after_notice_removal(messages[i].content, breaks)
        for i, breaks in word_breaks.items()
    }
    instructions: Final = frozenset(i for i, message in enumerate(messages) if message.role in ("system", "developer"))
    skill_instructions: Final = frozenset(
        i
        for i, msg in enumerate(messages)
        if msg.tool_call_id in skill_calls and not has_tool_result_envelope(msg.content)
    )
    dialogue: Final = frozenset(
        i for i, msg in enumerate(messages) if msg.role in ("user", "assistant") and sources[i] == "body"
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
    input_ranges, notice_users, login_fields = _user_inputs(messages, bodies, message_indexes, metadata)
    image_start: Final = len(messages) + len(parts) - len(image_texts)
    notice_images: Final = frozenset(
        image_start + offset for offset, position in enumerate(image_positions) if position in notice_users
    )
    context: Final = ScanContext(
        pending_pages=pending_pages,
        visual={**dict.fromkeys(visual_names, ()), **{image_start + i: spans for i, spans in enumerate(visual_spans)}},
        session=session,
        symbols=frozenset(symbols),
        numeric_call_ids=frozenset(i for i, field in symbols.items() if field == "numeric_call_id"),
        local_fields=instructions.union(metadata_fields, definitions, skill_instructions),
        trusted=frozenset(trusted),
        instructions=instructions,
        dialogue=dialogue,
        completed_tool_turns=frozenset(i for i in dialogue if messages[i].tool_calls),
        users=users,
        input_ranges=input_ranges,
        notice_users=frozenset() if summary else notice_users | notice_images,
        login_fields=login_fields.union(
            image_start + offset for offset, position in enumerate(image_positions) if position in login_fields
        ),
        tool_inputs=frozenset(i for i, msg in enumerate(messages) if tools and msg.role in ("user", "tool")),
        acknowledgements=acknowledgements,
        blocked_pages=blocked_pages,
        ocr_fields=range(image_start, image_start + len(image_texts)),
        unreadable_image=unreadable_image,
    )

    def inspect(fields: tuple[tuple[Source, str], ...], scan: ScanContext) -> Protection:
        return protect(
            bodies + fields,
            privacy,
            prefs,
            detector=detector,
            context=scan,
            metadata=metadata,
            word_breaks=layout_breaks,
            ocr_ranges={
                i: _ocr_ranges_after_cleanup(messages[i].content, bodies[i][1], ranges)
                for i, ranges in ocr_ranges.items()
            },
        )

    protected: Final = _inspect_chat(inspect, tuple(parts), messages, context)
    if protected.blocked:
        return protected, (), None
    values: Final = iter(protected.texts[len(messages) :])

    def rewrite(_: str, *, field: _Field = "data") -> str:
        return next(values)

    try:
        return (
            protected,
            tuple(
                _message(m, protected.workflow_texts.get(i, text) if m.role == "user" else text, rewrite, schemas)
                for i, (m, text) in enumerate(zip(messages, protected.texts[: len(messages)], strict=True))
            ),
            tuple(_tool(t, rewrite) for t in tools) if tools is not None else None,
        )
    except _ProtectedIdentifier:
        # Changing an identifier can silently redirect a tool call or break its JSON schema.
        return replace(protected, blocked=True), (), None

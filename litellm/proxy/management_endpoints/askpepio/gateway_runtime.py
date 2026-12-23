"""Admission and display-only restoration for opt-in managed chat."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import AsyncGenerator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Final, Literal, Self
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import Field, TypeAdapter, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.token_counter import estimate_image_tokens, token_counter
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.restorer import restore_sensitive_text, stream_holdback
from litellm.types.utils import ModelResponse

from .gateway_analysis import ManagedSession
from .gateway_api import runtime_store
from .gateway_diagnostics import EARLY_FAILURES
from .gateway_files import ImagePart, Incoming, Layout, expand
from .gateway_ledger import Context, Entry, Identity, Settings, Snapshot, can_restore, denial, record, resolve, revision
from .gateway_policy import Catalog, Contract, ModelRule, Preferences, Privacy, Protection, Source
from .gateway_providers import Providers, RouterModel, router_model, usd_cny_rate
from .gateway_tools import MAX_CHAT_CHARS, Message, Tool, ToolChoice, protect_chat
from .store import GatewayDB, PrismaAskPepioStore


def enabled(auth: UserAPIKeyAuth) -> bool:
    if os.getenv("ASKPEPIO_GATEWAY_V2_ENABLED") != "1":
        return False
    metadata: Final = as_str_mapping(getattr(auth, "metadata", None))
    return bool(metadata and metadata.get("askpepio_instance_id"))


def check_route(auth: UserAPIKeyAuth, route: str, method: str) -> None:
    if enabled(auth) and (method, route.rstrip("/")) not in (
        ("GET", "/v1/models"),
        ("GET", "/models"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/chat/completions"),
    ):
        raise HTTPException(403, "unsupported_managed_route")


async def allowed_models(auth: UserAPIKeyAuth) -> Mapping[str, int] | None:
    if not enabled(auth):
        return None
    db: Final = runtime_store().gateway_reader()
    org: Final = auth.org_id or ""
    identity, _ = await resolve(db, org, auth.api_key or auth.token or "", None)
    settings: Final = await revision(db, org, "models")
    if not settings.version:
        return {}
    providers: Final = Providers.model_validate((await revision(db, org, "providers")).payload)
    catalog: Final = Catalog.model_validate(settings.payload)
    return {
        m.model: 0 if m.model == catalog.default else 1
        for m in catalog.models
        if m.allows(identity.member_id)
        and providers.available(m)
        and (
            identity.member_id not in catalog.member_providers
            or catalog.permits_providers(identity.member_id, router_model(m.model, usd_cny_rate()).providers)
        )
    }


_PHONE_CONTEXT: Final = re.compile(r"(?:电话|手机|主号|副号|备用号|联系号码|\b(?:phone|mobile|tel)\b)", re.I)
_TAIL_QUESTION: Final = re.compile(
    r"(?:尾号|尾数|(?:最后|后|末)\s*(?:四|4)\s*位|\blast\s+(?:four|4)\s+digits?\b)", re.I
)


class Chat(Contract):
    messages: tuple[Message, ...] = Field(min_length=1, max_length=512)
    model: str = Field(min_length=1, max_length=256)
    stream: bool = False
    store: Literal[False] = False
    metadata: Mapping[str, object] | None = Field(default=None, exclude=True, repr=False)
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    tools: tuple[Tool, ...] | None = Field(default=None, max_length=128)
    tool_choice: Literal["auto", "required", "none"] | ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    n: Literal[1] = 1
    stream_options: Mapping[Literal["include_usage"], bool] | None = None

    def preferences(self, saved: Preferences) -> Preferences:
        opted: Final = (self.metadata or {}).get("pii_replace")
        if isinstance(opted, bool):
            return Preferences(body_opt_in=opted, attachment_opt_in=opted)
        return saved

    def phone_tail_requested(self) -> bool:
        latest: Final = self.messages[-1]
        if latest.role != "user":
            return False
        question: Final = latest.content[-512:]
        return bool(_PHONE_CONTEXT.search(question) and _TAIL_QUESTION.search(question))

    @model_validator(mode="after")
    def validate_chat(self) -> Self:
        if isinstance(self.tool_choice, ToolChoice) and self.tool_choice.function.name not in {
            t.function.name for t in self.tools or ()
        }:
            raise PydanticCustomError("undeclared_tool_choice", "Tool choice must name a declared tool")
        pending: Final[set[str]] = set()  # mutable-ok: match parallel tool replies in any order
        for message in self.messages:
            if message.tool_call_id:
                if message.tool_call_id not in pending:
                    raise PydanticCustomError("unmatched_tool_result", "Unmatched tool result")
                pending.remove(message.tool_call_id)
            elif pending:
                raise PydanticCustomError("missing_tool_result", "Missing tool result")
            elif message.tool_calls:
                pending.update(call.id for call in message.tool_calls)
                if len(pending) != len(message.tool_calls):
                    raise PydanticCustomError("duplicate_tool_call_id", "Duplicate tool call ID")
        if pending:
            raise PydanticCustomError("missing_tool_result", "Missing tool result")
        if sum(len(m.content) for m in self.messages) > MAX_CHAT_CHARS:
            raise PydanticCustomError("chat_text_limit", "Text limit exceeded")
        return self


@dataclass(frozen=True, slots=True)
class Managed:
    call_id: str
    model: str
    messages: tuple[Message | Incoming, ...] = field(repr=False)
    restore: Mapping[str, str] = field(repr=False)
    store: PrismaAskPepioStore = field(repr=False)
    key: str = field(repr=False)
    preference_key: str | None
    tools: tuple[Tool, ...] | None = field(default=None, repr=False)
    legacy_binding: bool = False
    phone_tail_requested: bool = False

    def sanitized(self) -> Mapping[str, object]:
        return {
            "messages": [m.model_dump(mode="json", exclude_none=True) for m in self.messages],
            **(
                {"tools": [t.model_dump(mode="json", exclude_none=True) for t in self.tools]}
                if self.tools is not None
                else {}
            ),
            "disable_fallbacks": True,
            **({"caching": False} if self.legacy_binding or self.restore else {}),
            "metadata": {"turn_off_message_logging": True},
        }

    async def display(self, text: str, *, left_context: str = "", final: bool = True) -> str:
        if not self.restore or not text:
            return text
        restored: Final = restore_sensitive_text(
            text, self.restore, left_context=left_context, allow_bare_tail=final and self.phone_tail_requested
        )
        if restored == text:
            return text
        if not await can_restore(self.store.gateway_reader(), self.call_id, self.key, self.preference_key):
            return text
        return restored

    async def restored(self, response: ModelResponse) -> ModelResponse:
        copy: Final = response.model_copy(deep=True)
        for choice in copy.choices:
            if isinstance(choice.message.content, str):
                choice.message.content = await self.display(choice.message.content)
        return copy

    async def stream(self, source: AsyncGenerator[str | bytes, None]) -> AsyncGenerator[str | bytes, None]:
        pending = ""  # rebind-ok: partial alias across events for the single managed choice
        context = ""  # rebind-ok: restore contextual identifier tails
        last: Mapping[str, object] = {}  # rebind-ok: preserve stream identifiers when flushing without a finish event
        try:
            async for chunk in source:
                line = chunk.decode() if isinstance(chunk, bytes) else chunk
                if not self.restore or not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    if pending and line.startswith("data:") and line[5:].strip() == "[DONE]":
                        yield await self._flush(last, pending, context)
                        pending = ""
                    yield chunk
                    continue
                event = TypeAdapter(dict[str, object]).validate_json(line[5:])
                choices = event.get("choices")
                if not choices:
                    yield chunk
                    continue
                parts = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(choices)
                delta = TypeAdapter(Mapping[str, object]).validate_python(parts[0].get("delta") or {})
                content = delta.get("content")
                if not isinstance(content, str) and not pending:
                    yield chunk
                    continue
                value = pending + (content if isinstance(content, str) else "")
                final = bool(parts[0].get("finish_reason"))
                held_tail = self.phone_tail_requested and not context and len(value) <= 32
                if held_tail and not final and re.fullmatch(r"\s*[0-9]{0,4}\s*", value):
                    hold = len(value)
                else:
                    hold = 0 if final else stream_holdback(value, context, self.restore)
                ready = value[:-hold] if hold else value
                pending = value[-hold:] if hold else ""
                last = event
                visible = await self.display(ready, left_context=context, final=final)
                context = (context + visible)[-128:]
                updated = {**parts[0], "delta": {**delta, "content": visible}}
                yield "data: " + json.dumps({**event, "choices": [updated]}) + "\n\n"
            if pending:
                yield await self._flush(last, pending, context)
        finally:
            await source.aclose()

    async def _flush(self, event: Mapping[str, object], pending: str, context: str) -> str:
        visible: Final = await self.display(pending, left_context=context)
        choice: Final = {"index": 0, "delta": {"content": visible}, "finish_reason": None}
        return "data: " + json.dumps({**event, "choices": [choice]}) + "\n\n"


def current(request: Request) -> Managed | None:
    item: Final = getattr(request.state, "enterprise_admission", None)
    return item if isinstance(item, Managed) else None


# Pydantic locations can contain arbitrary user-supplied keys, including secrets.
_LOG_FIELDS: Final = (
    frozenset(Chat.model_fields)
    | frozenset(Message.model_fields)
    | frozenset(
        """
    type function arguments parameters description strict id text image_url url detail file filename file_data
    include_usage include_obfuscation prompt_cache_key prompt_cache_retention stop response_format
    user service_tier priority reasoning reasoning_details thinking enable_thinking chat_template_kwargs
    cache_control tool_stream extra_body extra_content safety_identifier api_base api_key
    """.split()
    )
)


def _log_rejection(exc: ValidationError) -> None:
    errors: Final = exc.errors(include_input=False, include_context=False, include_url=False)
    for error in errors[:3]:
        loc = error["loc"]
        prefix = ("messages",) if loc and isinstance(loc[0], int) else ()
        path = ".".join(str(part) if isinstance(part, int) or part in _LOG_FIELDS else "?" for part in prefix + loc)
        verbose_proxy_logger.warning("event=managed_chat_rejected path=%s reason=%s", path or "chat", error["type"])


async def prepare(request: Request, auth: UserAPIKeyAuth) -> Managed | None:
    if not enabled(auth):
        return None
    if current(request):
        raise HTTPException(403, "managed_routing_retry")
    try:
        return await _prepare_managed(request, auth)
    except HTTPException as exc:
        if exc.detail in EARLY_FAILURES and auth.org_id:
            trace: Final = str(uuid4())
            verbose_proxy_logger.warning("event=managed_chat_denied request_id=%s reason=%s", trace, exc.detail)
            exc.headers = {**(exc.headers or {}), "X-Request-ID": trace}
            try:
                await _record_denial(auth.org_id, auth.api_key or auth.token or "", trace, exc.detail)
            except Exception:  # noqa: BLE001  # Audit storage failures must preserve the original rejection.
                verbose_proxy_logger.warning("event=managed_denial_audit_failed request_id=%s", trace)
        raise


async def _record_denial(org: str, key: str, trace: str, reason: str) -> None:
    db: Final = runtime_store().gateway_reader()
    owner, _ = await resolve(db, org, key, None)
    await record(
        db,
        Entry(
            call_id=trace,
            org_id=org,
            member_id=owner.member_id,
            instance_id=owner.instance_id,
            agent_id=None,
            run_id=None,
            request_id=trace,
            model="unknown",
            created_at=datetime.now(timezone.utc),
            status="denied",
            reserved=0,
            amount=None,
            usage=None,
            snapshot=Snapshot(rate=None, model_name="unknown", catalog_version=0),
            audit={"reason": reason},
        ),
    )


async def _prepare_managed(request: Request, auth: UserAPIKeyAuth) -> Managed:
    try:
        raw: Final = await request.body()
        if len(raw) > 12_000_000:
            raise HTTPException(413, "managed_payload_too_large")
        fields, layout = await asyncio.to_thread(expand, raw)
        chat: Final = Chat.model_validate(fields)
    except ValidationError as exc:
        _log_rejection(exc)
        raise HTTPException(422, "managed_text_chat_required") from None
    from litellm.proxy import proxy_server

    result: Final = await admit(
        runtime_store(),
        auth.org_id or "",
        auth.api_key or auth.token or "",
        chat,
        request.headers.get("x-askpepio-context"),
        layout=layout,
        cache=proxy_server.hook_cache if proxy_server.hook_cache.redis_cache is not None else None,
    )
    request.state.enterprise_admission = result  # rebind-ok: retain request-local restore map
    return result


@dataclass(frozen=True, slots=True)
class _Access:
    owner: Identity
    context: Context | None
    policy: Settings
    saved: Settings


async def _access(db: GatewayDB, org: str, key: str, context_id: str | None) -> _Access:
    owner, context = await resolve(db, org, key, context_id)
    policy: Final = await revision(db, org, "privacy")
    if not policy.version:
        raise HTTPException(403, "gateway_not_configured")
    saved: Final = await revision(db, org, context.preference_key()) if context else Settings()
    return _Access(owner, context, policy, saved)


@dataclass(frozen=True, slots=True)
class _Checked:
    protected: Protection = field(repr=False)
    messages: tuple[Message | Incoming, ...] = field(repr=False)
    tools: tuple[Tool, ...] | None = field(repr=False)
    image_tokens: int = 0


_RUNTIME_SESSION: Final = re.compile(r"(?m)^[ \t]*Runtime:[^\r\n]*?\|[ \t]*session=([^\s|]{1,512})(?=[\s|]|$)")


def _analysis_session(org: str, chat: Chat, access: _Access, cache: DualCache | None) -> ManagedSession | None:
    meta: Final = chat.metadata or {}
    sources: Final = (meta, as_str_mapping(meta.get("privacy_policy")), as_str_mapping(meta.get("requester_metadata")))
    if not org or any(m and (m.get("no_retention") or m.get("retention_policy") == "no_retention") for m in sources):
        return None
    explicit: Final = next(
        (v for v in (meta.get("session_id"), meta.get("conversation_id")) if isinstance(v, str) and v.strip()),
        None,
    )
    runtime: Final = next(
        (
            m[1]
            for msg in chat.messages
            if msg.role in ("system", "developer") and (m := _RUNTIME_SESSION.search(msg.content))
        ),
        None,
    )
    if not (explicit or runtime):
        return None
    scope: Final = (
        org,
        access.owner.member_id,
        access.owner.instance_id,
        access.context.agent_id if access.context else None,
        explicit,
        runtime,
        access.policy.version,
    )
    return ManagedSession(hashlib.sha256(json.dumps(scope).encode()).hexdigest(), cache)


def _check(
    chat: Chat, layout: Layout | None, access: _Access, org: str = "", cache: DualCache | None = None
) -> _Checked:
    context: Final = access.context
    privacy: Final = Privacy.model_validate(access.policy.payload).for_member(access.owner.member_id)
    prefs: Final = chat.preferences(Preferences.model_validate(access.saved.payload))
    digest: Final = (
        layout.digest
        if layout
        else hashlib.sha256(
            json.dumps(
                [m.model_dump() for m in chat.messages], ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )
    if context and context.messages_sha256 and context.messages_sha256 != digest:
        raise HTTPException(403, "source_mismatch")
    count: Final = layout.count if layout else len(chat.messages)
    if context and any(i < 0 or i >= count for i in context.attachments):
        raise HTTPException(422, "invalid_attachment_index")
    sources: Final[tuple[Source, ...]] = tuple(
        "attachment"
        if layout and i in layout.attachments
        else ("attachment" if (layout.indexes[i] if layout else i) in context.attachments else "body")
        if context and context.messages_sha256
        else "body"
        for i in range(len(chat.messages))
    )
    images: Final[Mapping[int, ImagePart]] = layout.images if layout else {}
    scans: Final = (
        tuple(image.scan() for image in images.values()) if images and privacy.requires_attachment_scan(prefs) else ()
    )
    protected, messages, tools = protect_chat(
        chat.messages,
        chat.tools,
        sources,
        privacy,
        prefs,
        tuple(line.text for line in scans),
        session=_analysis_session(org, chat, access, cache),
    )
    if not layout or not images or protected.blocked:
        return _Checked(protected, messages, tools)
    pictures: Final = (
        {
            i: image.render(line, edits)
            for (i, image), line, edits in zip(images.items(), scans, protected.edits[-len(scans) :], strict=True)
        }
        if scans
        else {i: image.picture for i, image in images.items()}
    )
    tokens: Final = sum(
        estimate_image_tokens(chat.model, p.image_url.url, p.image_url.detail) for p in pictures.values()
    )
    result: Final = replace(protected, texts=protected.texts[: len(protected.texts) - len(scans)], edits=())
    return _Checked(result, tuple(layout.assemble(messages, pictures)), tools, tokens)


@dataclass(frozen=True, slots=True)
class _AdmissionSnapshot:
    access: _Access
    catalog: Catalog
    catalog_version: int
    model: ModelRule | None
    provider_version: int
    fx: Decimal
    details: RouterModel | None


async def _admission_snapshot(
    db: GatewayDB, org: str, key: str, context_id: str | None, name: str
) -> _AdmissionSnapshot:
    access: Final = await _access(db, org, key, context_id)
    model_config: Final = await revision(db, org, "models")
    if not model_config.version:
        raise HTTPException(403, "gateway_not_configured")
    catalog: Final = Catalog.model_validate(model_config.payload)
    model: Final = next((m for m in catalog.models if m.model == name), None)
    directory: Final = await revision(db, org, "providers") if model and model.provider_id else Settings()
    allowed: Final = model is not None and model.allows(access.owner.member_id)
    if model and allowed and not Providers.model_validate(directory.payload).available(model):
        raise HTTPException(403, "legacy_provider_mismatch")
    fx: Final = usd_cny_rate()
    details: Final = router_model(name, fx) if allowed else None
    return _AdmissionSnapshot(access, catalog, model_config.version, model, directory.version, fx, details)


_PRIVACY_POOL: Final = ThreadPoolExecutor(max_workers=4, thread_name_prefix="managed-privacy")


async def admit(
    store: PrismaAskPepioStore,
    org: str,
    key: str,
    chat: Chat,
    context_id: str | None,
    *,
    layout: Layout | None = None,
    cache: DualCache | None = None,
) -> Managed:
    call_id: Final = str(uuid4())
    start: Final = time.monotonic()
    snapshot: Final = await _admission_snapshot(store.gateway_reader(), org, key, context_id, chat.model)
    access: Final = snapshot.access
    owner, context, policy, saved = access.owner, access.context, access.policy, access.saved
    catalog, model, details = snapshot.catalog, snapshot.model, snapshot.details
    privacy: Final = Privacy.model_validate(policy.payload).for_member(owner.member_id)
    pref_key: Final = context.preference_key() if context else None
    prefs: Final = chat.preferences(Preferences.model_validate(saved.payload))
    options: Final[tuple[Source, ...]] = ("body", "attachment")
    effective: Final = tuple(src for src in options if privacy.enabled(src, prefs))
    pool: Final = _PRIVACY_POOL if effective or privacy.requires_attachment_scan(prefs) else None
    ctx: Final = copy_context()
    checked: Final = await asyncio.get_running_loop().run_in_executor(
        pool, lambda: ctx.run(_check, chat, layout, access, org, cache)
    )
    protected, messages, tools = checked.protected, checked.messages, checked.tools
    elapsed: Final = round((time.monotonic() - start) * 1000)
    outcome: Final = "replaced" if protected.hits else "no_match" if effective else "disabled"
    rate: Final = details.rate if details else None
    bound: Final = chat.max_completion_tokens or chat.max_tokens
    if chat.max_tokens and chat.max_completion_tokens:
        raise HTTPException(422, "conflicting_output_limits")
    maximum: Final = details.max_output_tokens if details else None
    if maximum and bound and bound > maximum:
        raise HTTPException(422, "output_limit")
    limit: Final = details.max_input_tokens if details else None
    input_bound: Final = (
        8
        + checked.image_tokens
        + 12 * len(protected.texts)
        + await asyncio.to_thread(token_counter, model=chat.model, text="\n".join(protected.texts))
        if rate or limit
        else 0
    )
    output_bound: Final = bound or (rate.output_limit if rate else None)
    reserve: Final = (
        rate.price(input_bound, output_bound or 0) if rate and (output_bound or not rate.output_price) else None
    )

    # A policy or price change during detection invalidates the prepared request and reservation estimate.
    async with store.gateway_transaction(org) as db:
        if snapshot != await _admission_snapshot(db, org, key, context_id, chat.model):
            raise HTTPException(409, "managed_policy_changed")
        reason: Final = (
            "model_disabled"
            if not model or not model.enabled
            else "outside_model_scope"
            if not model.allows(owner.member_id)
            else "outside_provider_scope"
            if not details or not catalog.permits_providers(owner.member_id, details.providers)
            else "privacy_blocked"
            if protected.blocked
            else "input_limit"
            if limit and input_bound > limit
            else await denial(
                db,
                org,
                owner.member_id,
                chat.model,
                model.daily_limit,
                reserve,
                missing_limit=rate is not None and output_bound is None,
            )
        )
        entry: Final = Entry(
            call_id=call_id,
            org_id=org,
            member_id=owner.member_id,
            instance_id=owner.instance_id,
            agent_id=context.agent_id if context else None,
            run_id=context.run_id if context else None,
            request_id=context.request_id if context else call_id,
            model=chat.model,
            created_at=datetime.now(timezone.utc),
            status="blocked" if reason == "privacy_blocked" else "denied" if reason else "pending",
            reserved=0 if reason else reserve or 0,
            amount=None,
            usage=None,
            snapshot=Snapshot(
                rate=rate,
                model_name=model.name if model else chat.model,
                catalog_version=snapshot.catalog_version,
                usd_cny_rate=snapshot.fx,
                provider_id=model.provider_id if model else None,
                provider_name=", ".join(details.providers) if details and details.providers else None,
                provider_version=snapshot.provider_version or None,
                upstream_code=model.code if model else None,
            ),
            audit={
                "scope": privacy.scope,
                "version": policy.version,
                "preference_version": saved.version,
                "check_ms": elapsed,
                "effective": effective,
                "source_verified": bool(context and context.messages_sha256),
                "inline_attachments": len(layout.attachments) if layout else 0,
                "reason": reason,
                "outcome": "blocked" if protected.blocked else outcome,
                "sources": sorted({hit.source for hit in protected.hits}),
                "hits": [hit.model_dump() for hit in protected.hits[:200]],
                "count": sum(h.count for h in protected.hits),
            },
        )
        await record(db, entry)
    if reason:
        if reason == "input_limit":
            raise HTTPException(422, reason)
        raise HTTPException(429 if reason in ("budget_exceeded", "daily_limit") else 403, reason)
    return Managed(
        call_id,
        chat.model,
        messages,
        protected.restore,
        store,
        key,
        pref_key,
        tools,
        legacy_binding=entry.snapshot.provider_id is not None or owner.member_id in catalog.member_providers,
        phone_tail_requested=chat.phone_tail_requested()
        and any(h.category == "PHONE" and h.action == "replace" for h in protected.hits)
        and not any(h.category in {"CARD", "ID"} and h.action == "replace" for h in protected.hits),
    )

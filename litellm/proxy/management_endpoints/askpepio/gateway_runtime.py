"""Managed chat admission and client authorization for local_presidio."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import AsyncGenerator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Final, Literal, Self
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.token_counter import estimate_image_tokens, token_counter
from litellm.llms.openai.chat_attempts import ChatAttempt, ChatAttempts
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.guardrails.guardrail_hooks.local_presidio import response as privacy_response
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.attachment_vision import (
    check_target,
    image_url,
    render_pages,
    require_readable,
    scan_readable,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat import (
    MAX_CHAT_CHARS,
    Message,
    Tool,
    ToolChoice,
    phone_tail_requested,
    protect_chat,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.chat_analysis import ManagedSession
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.detector_metrics import DetectorMetrics, collect_metrics
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_comparison import ImageComparison, comparison_for
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.input_sources import session_choices
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.privacy import (
    Hit,
    Preferences,
    Privacy,
    PrivacyBlocked,
    Protection,
    Source,
    gateway_detector,
    gateway_guardrail,
    managed_pages,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.reply_fields import ReplyFields
from litellm.types.utils import ModelResponse

from .gateway_api import runtime_store
from .gateway_diagnostics import EARLY_FAILURES
from .gateway_files import ImagePart, ImageURL, Incoming, Layout, Picture, expand
from .gateway_ledger import (
    Context,
    Entry,
    Identity,
    Settings,
    Snapshot,
    can_restore,
    denial,
    record,
    record_dispatches,
    resolve,
    revision,
)
from .gateway_policy import Catalog, Contract, ModelRule
from .gateway_providers import Providers, RouterModel, router_model, usd_cny_rate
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
        choices: Final = session_choices(self.metadata)
        if choices is not None:
            return Preferences(body_opt_in=choices[0], attachment_opt_in=choices[1])
        opted: Final = (self.metadata or {}).get("pii_replace")
        if isinstance(opted, bool):
            return Preferences(body_opt_in=opted, attachment_opt_in=opted)
        return saved

    def phone_tail_requested(self) -> bool:
        return phone_tail_requested(self.messages[-1])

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
class DispatchAudit:
    # The HTTP client wraps hook exceptions. Preserve the distinction between a denial and a database failure.
    managed: Managed = field(repr=False)
    org: str
    denied: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    async def __call__(self, attempts: tuple[ChatAttempt, ...]) -> None:
        try:
            await self.managed.record_attempts(self.org, attempts, required=True)
        except HTTPException as exc:
            if exc.status_code == 403:
                self.denied.set()
            raise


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
    tool_restore: Mapping[str, str] = field(default_factory=dict[str, str], repr=False)

    privacy_notice: Mapping[str, object] | None = field(default=None, repr=False)
    allow_message_logging: bool = False
    hidden_checks: frozenset[str] = frozenset()
    reply_fields: ReplyFields | None = field(default=None, repr=False)
    spend_masking_policy: Privacy | None = field(default=None, repr=False)

    @property
    def needs_restoration(self) -> bool:
        return bool(self.restore or self.tool_restore or self.hidden_checks or self.reply_fields)

    @property
    def _tool_names(self) -> frozenset[str]:
        return frozenset(t.function.name for t in self.tools or ())

    policy_version: int | None = None
    fallback_model: str | None = None
    context_id: str | None = field(default=None, repr=False)
    output_limit: int | None = None
    detector_metrics: DetectorMetrics | None = field(default=None, repr=False, compare=False)

    def publish_detector_metrics(self, data: object) -> None:
        if self.detector_metrics is not None:
            self.detector_metrics.publish(gateway_guardrail(), data)

    def observe(self, org: str) -> ChatAttempts:
        return ChatAttempts(
            self.call_id,
            model_group=self.model,
            policy_version=self.policy_version,
            persist=DispatchAudit(self, org),
            max_attempts=3 if self.fallback_model else 2,
        )

    async def record_attempts(self, org: str, attempts: tuple[ChatAttempt, ...], *, required: bool = False) -> None:
        try:
            if attempts and attempts[-1].kind == "fallback" and attempts[-1].state == "reserved":
                from .gateway_failover import authorize

                if not self.fallback_model:
                    raise RuntimeError("managed_backup_forbidden")
                await authorize(self, org, self.fallback_model, attempts=attempts)
                return
            reservation: Final = bool(attempts and attempts[-1].state == "reserved")
            authorized: Final = await asyncio.wait_for(
                record_dispatches(
                    self.store.gateway_reader(),
                    org,
                    self.call_id,
                    attempts,
                    reservation_key=self.key if reservation else None,
                    preference_key=self.preference_key,
                ),
                timeout=1,
            )
        except Exception as exc:  # noqa: BLE001  # Preserve a completed provider response on audit failure.
            if required and isinstance(exc, HTTPException) and exc.status_code == 403:
                raise
            verbose_proxy_logger.warning("event=managed_dispatch_audit_failed call_id=%s", self.call_id)
            if required:
                raise HTTPException(503, "managed_audit_unavailable", headers={"X-Request-ID": self.call_id}) from None
            return
        if not authorized and required:
            raise HTTPException(403, "managed_policy_changed", headers={"X-Request-ID": self.call_id})

    async def _allowed(self) -> bool:
        return await can_restore(self.store.gateway_reader(), self.call_id, self.key, self.preference_key)

    def sanitized(self) -> Mapping[str, object]:
        from litellm.proxy.spend_tracking.spend_tracking_utils import should_store_prompts_and_responses_in_spend_logs

        log_messages: Final = self.allow_message_logging and should_store_prompts_and_responses_in_spend_logs()
        return {
            "messages": [m.model_dump(mode="json", exclude_none=True) for m in self.messages],
            **(
                {"tools": [t.model_dump(mode="json", exclude_none=True) for t in self.tools]}
                if self.tools is not None
                else {}
            ),
            "disable_fallbacks": True,
            **({"caching": False} if self.legacy_binding or self.needs_restoration else {}),
            "metadata": {} if log_messages else {"turn_off_message_logging": True},
        }

    async def display(self, text: str, *, left_context: str = "", final: bool = True) -> str:
        return await privacy_response.display(
            text,
            restore=self.restore,
            allowed=self._allowed,
            left_context=left_context,
            final=final,
            phone_tail_requested=self.phone_tail_requested,
            hidden_checks=self.hidden_checks,
            reply_fields=self.reply_fields,
        )

    async def restored(self, response: ModelResponse) -> ModelResponse:
        copy: Final = response.model_copy(deep=True)
        await privacy_response.restore_response(
            copy,
            restore=self.restore,
            tool_restore=self.tool_restore,
            phone_tail_requested=self.phone_tail_requested,
            hidden_checks=self.hidden_checks,
            reply_fields=self.reply_fields,
            allowed=self._allowed,
            tool_names=self._tool_names,
            privacy_notice=self.privacy_notice,
        )
        return copy

    def stream(
        self, source: AsyncGenerator[str | bytes, None], attempts: ChatAttempts | None = None
    ) -> AsyncGenerator[str, None]:
        async def complete(done: bool) -> None:
            if attempts is not None:
                try:
                    await attempts.finish_stream(completed=done)
                except HTTPException:
                    # Delivery has already ended. The durable dispatch remains in the headers state.
                    pass

        return privacy_response.restore_stream(
            source,
            on_complete=complete,
            restore=self.restore,
            tool_restore=self.tool_restore,
            phone_tail_requested=self.phone_tail_requested,
            hidden_checks=self.hidden_checks,
            reply_fields=self.reply_fields,
            allowed=self._allowed,
            tool_names=self._tool_names,
            privacy_notice=self.privacy_notice,
        )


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
    started: Final = time.monotonic()
    try:
        return await _prepare_managed(request, auth)
    except HTTPException as exc:
        if exc.status_code == 503 and exc.detail in ("attachment_analysis_failed", "privacy_detector_unavailable"):
            exc.headers = {**(exc.headers or {}), "x-should-retry": "false"}
        if exc.detail in EARLY_FAILURES and auth.org_id:
            trace: Final = (exc.headers or {}).get("X-Request-ID") or str(uuid4())
            verbose_proxy_logger.warning(
                "event=managed_chat_denied request_id=%s reason=%s elapsed_ms=%d",
                trace,
                exc.detail,
                (time.monotonic() - started) * 1000,
            )
            exc.headers = {**(exc.headers or {}), "X-Request-ID": trace}
            try:
                audit: Final = _record_denial(auth.org_id, auth.api_key or auth.token or "", trace, exc.detail)
                if exc.detail == "managed_admission_busy":
                    await asyncio.wait_for(audit, timeout=1)
                else:
                    await audit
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
        expanding: Final = time.monotonic()
        try:
            fields, layout = await asyncio.to_thread(expand, raw)
        finally:
            verbose_proxy_logger.info(
                "event=managed_expand bytes=%d elapsed_ms=%d", len(raw), (time.monotonic() - expanding) * 1000
            )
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
        comparison=comparison_for(gateway_detector().config, fields, auth, request.headers)
        if layout and layout.attachments
        else None,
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

    def effective_policy(self, chat: Chat) -> tuple[Privacy, Preferences]:
        try:
            policy: Final = Privacy.model_validate(self.policy.payload)
            saved: Final = Preferences.model_validate(self.saved.payload)
        except ValidationError:
            raise HTTPException(403, "invalid_privacy_settings") from None
        return policy.for_member(self.owner.member_id), chat.preferences(saved)


async def _access(db: GatewayDB, org: str, key: str, context_id: str | None) -> _Access:
    owner, context = await resolve(db, org, key, context_id)
    try:
        policy: Final = await revision(db, org, "privacy")
        if not policy.version:
            raise HTTPException(403, "gateway_not_configured")
        saved: Final = await revision(db, org, context.preference_key()) if context else Settings()
    except ValidationError:
        raise HTTPException(403, "invalid_privacy_settings") from None
    return _Access(owner, context, policy, saved)


@dataclass(frozen=True, slots=True)
class _Checked:
    protected: Protection = field(repr=False)
    messages: tuple[Message | Incoming, ...] = field(repr=False)
    tools: tuple[Tool, ...] | None = field(repr=False)
    image_tokens: int = 0


_RUNTIME_SESSION: Final = re.compile(r"(?m)^[ \t]*Runtime:[^\r\n]*?\|[ \t]*session=([^\s|]{1,512})(?=[\s|]|$)")
_OPENCLAW_IDENTITY: Final = "You are a personal assistant running inside OpenClaw."
_RELOCATED_RUNTIME: Final = re.compile(
    r"Runtime: (?:name=[^|\r\n]{1,128} \| )?agent=([A-Za-z0-9_-]{1,64}) \| session=(agent:\1:[A-Za-z0-9_.:+-]+)"
    r"(?: \| (?:sessionUrl|host|arch|node|model|default_model|shell|channel|channel_capabilities)=[^\s|]+"
    r"| \| (?:repo|os|active_node|active_node_identity)=[^|\r\n]+){0,13}"
)


def _relocated_session(chat: Chat, sources: tuple[Source, ...]) -> str | None:
    header: Final = chat.messages[0]
    if header.role not in ("system", "developer") or header.content.partition("\n")[0] != _OPENCLAW_IDENTITY:
        return None
    first: Final = next((i for i, msg in enumerate(chat.messages) if msg.role == "user"), None)
    if first is None or sources[first] != "body":
        return None
    body, _, line = chat.messages[first].content.rpartition("\n\n")
    if not body.strip() or sum(msg.content.count("Runtime: ") for msg in chat.messages if msg.role == "user") != 1:
        return None
    match: Final = _RELOCATED_RUNTIME.fullmatch(line)
    return match[2] if match and len(match[2]) <= 512 else None


def _no_retention(meta: Mapping[str, object]) -> bool:
    requester: Final = as_str_mapping(meta.get("requester_metadata")) or {}
    policies: Final = (meta, as_str_mapping(meta.get("privacy_policy")), requester)
    return any(m and (m.get("no_retention") or m.get("retention_policy") == "no_retention") for m in policies)


def _analysis_session(
    org: str, chat: Chat, access: _Access, cache: DualCache | None, sources: tuple[Source, ...]
) -> ManagedSession:
    # A managed call with no reusable identity still requires fresh, request-only aliases.
    meta: Final = chat.metadata or {}
    identified: Final = org and access.owner.member_id and access.owner.instance_id
    if not identified or _no_retention(meta):
        return ManagedSession(digest=None)
    requester: Final = as_str_mapping(meta.get("requester_metadata")) or {}
    ids: Final = (
        meta.get("session_id"),
        meta.get("conversation_id"),
        requester.get("session_id"),
        requester.get("conversation_id"),
    )
    explicit: Final = next(
        (v for v in ids if isinstance(v, str) and v.strip()),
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
    relocated: Final = None if explicit or runtime else _relocated_session(chat, sources)
    if not (explicit or runtime or relocated):
        return ManagedSession(digest=None)
    identity: Final = (
        org,
        access.owner.member_id,
        access.owner.instance_id,
        access.context.agent_id if access.context else None,
    )

    def digest(*conversation: str | None) -> str:
        scope: Final = (*identity, *conversation, access.policy.version)
        return hashlib.sha256(json.dumps(scope).encode()).hexdigest()

    session: Final = digest(explicit, runtime) if explicit or runtime else None
    return ManagedSession(
        digest=digest("openclaw-user", None, relocated) if relocated else session,
        cache=cache,
    )


def _check(
    chat: Chat,
    layout: Layout | None,
    access: _Access,
    org: str = "",
    cache: DualCache | None = None,
    decision: tuple[Privacy, Preferences] | None = None,
) -> _Checked:
    context: Final = access.context
    privacy, prefs = decision or access.effective_policy(chat)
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
    scan: Final = bool(images) and privacy.requires_attachment_scan(prefs)
    cfg: Final = gateway_detector().config
    vision: Final = cfg.attachment_vision if scan else None
    if vision:
        check_target(chat.model)
        if "image" not in cfg.admitted_modalities:
            raise HTTPException(422, "unsupported_modality")
    session: Final = _analysis_session(org, chat, access, cache, sources)
    vision_result: Final = (
        managed_pages(
            tuple((image.raw, image.layer) for image in images.values()),
            privacy,
            prefs,
            chat.metadata,
            time.monotonic() + vision.request_deadline_seconds,
            session,
        )
        if vision
        else ((), None, ())
    )
    initial, pending, blocked_pages = vision_result or ((), None, ())
    local: Final = scan_readable(images.values(), ImagePart.scan) if scan and not vision else ()
    recognized: Final = tuple(page.scan.text for page in initial) or tuple(line.text if line else "" for line in local)
    protected, messages, tools = protect_chat(
        chat.messages,
        chat.tools,
        sources,
        privacy,
        prefs,
        recognized,
        image_positions=tuple(images) if recognized else (),
        visual_spans=tuple(page.spans for page in initial),
        pending_pages=pending,
        blocked_pages=blocked_pages,
        unreadable_image=vision_result is None or None in local,
        visual_names=frozenset(images) if vision else frozenset(),
        session=session,
        metadata=chat.metadata,
        message_indexes=layout.indexes if layout else (),
        word_breaks=layout.word_breaks if layout else {},
        ocr_ranges=layout.ocr_ranges if layout else {},
    )
    if not layout or not images or protected.blocked:
        return _Checked(protected, messages, tools)
    pages: Final = pending.classified if pending else initial
    scans: Final = require_readable(local)
    rendered: Final = render_pages(pages, protected.edits[-len(pages) :], cfg.image_font) if pages else ()
    pictures: Final = (
        {
            i: Picture(
                type="image_url",
                image_url=ImageURL(url=image_url(png), detail=images[i].picture.image_url.detail),
            )
            for i, png in zip(images, rendered, strict=True)
        }
        if pages
        else {
            i: image.render(line, edits)
            for (i, image), line, edits in zip(images.items(), scans, protected.edits[-len(scans) :], strict=True)
        }
        if scans
        else {i: image.picture for i, image in images.items()}
    )
    tokens: Final = sum(
        estimate_image_tokens(chat.model, p.image_url.url, p.image_url.detail) for p in pictures.values()
    )
    result: Final = replace(protected, texts=protected.texts[: len(protected.texts) - len(recognized)], edits=())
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


async def admission_snapshot(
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


# Leave 1.5 s of Prisma's 5 s transaction for policy revalidation, reservation, and commit.
_ADMISSION_LOCK_MS: Final = 3500


@asynccontextmanager
async def admission_transaction(store: PrismaAskPepioStore, org: str, call_id: str) -> AsyncGenerator[GatewayDB]:
    from prisma.errors import PrismaError

    start: Final = time.monotonic()
    headers: Final = {"X-Request-ID": call_id}
    try:
        async with AsyncExitStack() as stack:
            for attempt in (1, 2):
                try:
                    db = await stack.enter_async_context(
                        store.gateway_transaction(org, lock_timeout_ms=_ADMISSION_LOCK_MS)
                    )
                except PrismaError as exc:
                    if not PrismaDBExceptionHandler.is_lock_timeout_error(exc):
                        raise
                    verbose_proxy_logger.warning(
                        "event=managed_org_lock_timeout request_id=%s attempt=%d elapsed_ms=%d",
                        call_id,
                        attempt,
                        round((time.monotonic() - start) * 1000),
                    )
                    if attempt == 2:
                        raise HTTPException(503, "managed_admission_busy", headers=headers) from None
                    continue
                yield db
                return
    except PrismaError as exc:
        if not (
            PrismaDBExceptionHandler.is_transaction_expired_error(exc)
            or PrismaDBExceptionHandler.is_lock_timeout_error(exc)
        ):
            raise
        verbose_proxy_logger.warning(
            "event=managed_admission_timeout request_id=%s elapsed_ms=%d",
            call_id,
            round((time.monotonic() - start) * 1000),
        )
        raise HTTPException(503, "managed_admission_timeout", headers=headers) from None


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
    comparison: ImageComparison | None = None,
) -> Managed:
    call_id: Final = str(uuid4())
    start: Final = time.monotonic()
    snapshot: Final = await admission_snapshot(store.gateway_reader(), org, key, context_id, chat.model)
    access: Final = snapshot.access
    owner, context, policy, saved = access.owner, access.context, access.policy, access.saved
    catalog, model, details = snapshot.catalog, snapshot.model, snapshot.details
    privacy, prefs = access.effective_policy(chat)
    rate: Final = details.rate if details else None
    bound: Final = chat.max_completion_tokens or chat.max_tokens
    if chat.max_tokens and chat.max_completion_tokens:
        raise HTTPException(422, "conflicting_output_limits")
    maximum: Final = details.max_output_tokens if details else None
    if maximum and bound and bound > maximum:
        raise HTTPException(422, "output_limit")
    limit: Final = details.max_input_tokens if details else None
    has_pages: Final = bool(layout and layout.images)
    if has_pages and gateway_detector().config.attachment_vision and privacy.requires_attachment_scan(prefs):
        assert layout is not None
        if not model or not model.enabled:
            raise HTTPException(403, "model_disabled")
        if not model.allows(owner.member_id):
            raise HTTPException(403, "outside_model_scope")
        if not details or not catalog.permits_providers(owner.member_id, details.providers):
            raise HTTPException(403, "outside_provider_scope")
        before: Final = (
            8
            + 12 * len(chat.messages)
            + sum(
                estimate_image_tokens(chat.model, i.picture.image_url.url, i.picture.image_url.detail)
                for i in layout.images.values()
            )
            + await asyncio.to_thread(token_counter, model=chat.model, text="\n".join(m.content for m in chat.messages))
        )
        if limit and before > limit:
            raise HTTPException(422, "input_limit")
        cap: Final = bound or (rate.output_limit if rate else None)
        cost: Final = rate.price(before, cap or 0) if rate and (cap or not rate.output_price) else None
        async with admission_transaction(store, org, call_id) as db:
            rejected: Final = await denial(
                db,
                org,
                owner.member_id,
                chat.model,
                model.daily_limit,
                cost,
                missing_limit=rate is not None and cap is None,
            )
            if rejected:
                raise HTTPException(429 if rejected in ("budget_exceeded", "daily_limit") else 403, rejected)
    pref_key: Final = context.preference_key() if context else None
    options: Final[tuple[Source, ...]] = ("body", "attachment")
    effective: Final = tuple(src for src in options if privacy.enabled(src, prefs))
    pool: Final = _PRIVACY_POOL if effective or privacy.requires_attachment_scan(prefs) else None

    def check_for_admission() -> _Checked:
        try:
            checking: Final = time.monotonic()
            try:
                return _check(chat, layout, access, org, cache, (privacy, prefs))
            finally:
                verbose_proxy_logger.info(
                    "event=managed_check attachment_parts=%d elapsed_ms=%d",
                    len(layout.attachments) if layout else 0,
                    (time.monotonic() - checking) * 1000,
                )
        except PrivacyBlocked as exc:
            # Vision stops before classification and reports distinct reasons, not individual text spans.
            hits: Final = tuple(
                Hit(source=source, category=kind, rule_id=kind, action="block", placeholder="", count=1)
                for source, kind in exc.reasons
            )
            return _Checked(Protection((), hits, {}, True, block_reasons=exc.reasons), (), None)

    with collect_metrics() as detector_metrics:
        detector_metrics.images = comparison
        checked: Final = await asyncio.get_running_loop().run_in_executor(pool, copy_context().run, check_for_admission)
    protected, messages, tools = checked.protected, checked.messages, checked.tools
    elapsed: Final = round((time.monotonic() - start) * 1000)
    outcome: Final = "replaced" if protected.hits else "no_match" if effective else "disabled"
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
    async with admission_transaction(store, org, call_id) as db:
        if snapshot != await admission_snapshot(db, org, key, context_id, chat.model):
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
        if reason == "privacy_blocked":
            error: Final = protected.block_error()
            error.headers = {**(error.headers or {}), "X-Request-ID": call_id}
            raise error
        headers: Final = {"X-Request-ID": call_id}
        if reason == "input_limit":
            raise HTTPException(422, reason, headers=headers)
        raise HTTPException(429 if reason in ("budget_exceeded", "daily_limit") else 403, reason, headers=headers)
    metadata: Final = chat.metadata or {}
    permits_logging: Final = not metadata.get("turn_off_message_logging") and not _no_retention(metadata)
    await detector_metrics.save_images(allowed=permits_logging and protected.allow_message_logging)
    return Managed(
        call_id,
        chat.model,
        messages,
        protected.restore,
        store,
        key,
        pref_key,
        tools,
        privacy_notice=protected.privacy_notice,
        policy_version=policy.version,
        fallback_model=(
            model.fallback_model
            if model
            and not has_pages
            and not tools
            and all(isinstance(m.content, str) and m.role != "tool" and not m.tool_calls for m in messages)
            else None
        ),
        context_id=context_id,
        output_limit=bound,
        detector_metrics=detector_metrics,
        hidden_checks=protected.hidden_checks,
        reply_fields=protected.reply_fields,
        allow_message_logging=protected.allow_message_logging and permits_logging,
        spend_masking_policy=privacy if permits_logging and protected.mask_logs_separately else None,
        tool_restore=protected.tool_restore if chat.tools and chat.tool_choice != "none" else {},
        legacy_binding=entry.snapshot.provider_id is not None or owner.member_id in catalog.member_providers,
        phone_tail_requested=chat.phone_tail_requested() and protected.can_restore_phone_tail(),
    )

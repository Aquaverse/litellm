from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import CustomGuardrail, is_guardrail_intervention
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GuardrailStatus, GuardrailTracingDetail

from .config import LocalPresidioConfig
from .image_comparison import ImageComparison
from .private_preview import OriginalText

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth


class DetectorMetrics:
    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._usage: Final = Counter[str]()
        self._methods: Final = set[str]()
        self.start: Final = time.time()
        self.end: float = self.start
        self.status: GuardrailStatus = "success"
        self.images: ImageComparison | None = None
        self.comparison_id: str | None = None
        self._original: OriginalText | None = None
        self.original_text_id: str | None = None
        self.credential_block: GuardrailTracingDetail = GuardrailTracingDetail()

    def capture_text(
        self, data: Mapping[str, object], config: LocalPresidioConfig, auth: UserAPIKeyAuth | None
    ) -> None:
        self._original = OriginalText.capture(data, config, auth)

    async def save_text(self, data: Mapping[str, object], *, blocked: bool) -> None:
        original: Final = self._original
        self._original = None
        if original is not None:
            self.original_text_id = await original.save(data, blocked=blocked)

    async def save_images(self, *, allowed: bool = True, rejected: bool = False) -> None:
        images: Final = self.images
        self.images = None
        if images is not None and allowed:
            self.comparison_id = await images.save(rejected=rejected)

    def add(self, method: str, counts: Mapping[str, int]) -> None:
        with self._lock:
            self._methods.add(method)
            self._usage.update(counts)

    def publish(self, guard: CustomGuardrail, data: object) -> None:
        if not is_str_keyed_dict(data):
            return
        with self._lock:
            if not self._usage and not self.comparison_id and not self.original_text_id:
                return
            preview: Final = (
                GuardrailTracingDetail(image_comparison_id=self.comparison_id) if self.comparison_id else {}
            )
            original: Final = (
                GuardrailTracingDetail(original_text_id=self.original_text_id) if self.original_text_id else {}
            )
            detail: Final = GuardrailTracingDetail(
                detection_method="+".join(sorted(self._methods)) or ("local_ocr" if self.comparison_id else "local"),
                guardrail_usage=dict(self._usage),
                **preview,
                **original,
                **self.credential_block,
            )
        guard.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=None,
            request_data=data,
            guardrail_status=self.status,
            guardrail_provider="local_presidio",
            event_type=GuardrailEventHooks.pre_call,
            start_time=self.start,
            end_time=self.end,
            duration=max(0, self.end - self.start),
            tracing_detail=detail,
        )


_METRICS: Final[ContextVar[DetectorMetrics | None]] = ContextVar("presidio_detector_metrics", default=None)


def capture_credential_block(categories: tuple[str, ...], method: str) -> None:
    metrics: Final = _METRICS.get()
    if metrics:
        metrics.credential_block = GuardrailTracingDetail(
            guardrail_action="BLOCK", violation_categories=list(categories)
        )
        metrics.add(method, {"vision_calls": 0})


def capture_image(original: bytes, processed: bytes, *, redacted: bool) -> None:
    metrics: Final = _METRICS.get()
    if metrics and metrics.images:
        metrics.images.add(original, processed, redacted=redacted)


@contextmanager
def capture_rejection(png: bytes) -> Generator[None, None, None]:
    try:
        yield
    except HTTPException as exc:
        metrics: Final = _METRICS.get()
        if metrics and metrics.images and exc.status_code in (403, 422):
            metrics.images.reject(png)
        raise


def is_policy_block(exc: BaseException) -> bool:
    detail: Final = as_str_mapping(getattr(exc, "detail", None)) or {}
    outage: Final = detail.get("code") in ("detector_unavailable", "detector_timeout", "audit_write_failed")
    return not outage and isinstance(exc, Exception) and is_guardrail_intervention(exc)


@contextmanager
def collect_metrics(
    guard: CustomGuardrail | None = None, data: object = None
) -> Generator[DetectorMetrics, None, None]:
    metrics: Final = DetectorMetrics()
    token: Final = _METRICS.set(metrics)
    try:
        yield metrics
    except BaseException as exc:
        metrics.status = "guardrail_intervened" if is_policy_block(exc) else "guardrail_failed_to_respond"
        raise
    finally:
        _METRICS.reset(token)
        metrics.end = time.time()
        if guard is not None:
            metrics.publish(guard, data)


def cache_hit(backend: Literal["llm", "onnx", "vision"], model: str = "", *, count: int = 1) -> None:
    metrics: Final = _METRICS.get()
    if metrics and count:
        metrics.add(f"{backend}:{model}" if model else backend, {f"{backend}_cache_hits": count})


@contextmanager
def detector_phase(
    backend: Literal["llm", "vision"], model: str, phase: str, *, joined: bool = False
) -> Generator[None, None, None]:
    metrics: Final = _METRICS.get()
    if metrics is None or not model:
        yield
        return
    started: Final = time.monotonic()
    try:
        yield
    finally:
        elapsed: Final = round((time.monotonic() - started) * 1000)
        metrics.add(
            f"{backend}:{model}",
            {f"{backend}_{phase}_ms": elapsed, **({"llm_coalesced": 1} if joined else {})},
        )


class DetectorTrace:
    """Record transport events without storing headers, URLs, or request content."""

    def __init__(self, backend: Literal["llm", "vision"], model: str) -> None:
        self._method: Final = f"{backend}:{model}"
        self._backend: Final = backend
        self._start: Final = time.monotonic()
        self._phase_start = self._start

    def __call__(self, event: str, _info: object) -> None:
        metrics: Final = _METRICS.get()
        if not metrics:
            return
        prefix, _, state = event.rpartition(".")
        phase: Final = prefix.rpartition(".")[2]
        if state == "started":
            self._phase_start = time.monotonic()
            return
        name: Final = {
            "connect_tcp": "tcp",
            "start_tls": "tls",
            "receive_response_headers": "headers",
            "receive_response_body": "body",
        }.get(phase)
        if name and state == "complete":
            start: Final = self._start if name == "headers" else self._phase_start
            metrics.add(self._method, {f"{self._backend}_{name}_ms": round((time.monotonic() - start) * 1000)})


@dataclass(slots=True)
class _Attempt:
    usage: Mapping[str, object] | None = None
    failed: bool = False


def _tokens(usage: Mapping[str, object], backend: str) -> Mapping[str, int]:
    reported: Final = {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(value := usage.get(key)) is int and 0 <= value <= 2**31 - 1
    }
    if "total_tokens" not in reported and "prompt_tokens" in reported and "completion_tokens" in reported:
        reported["total_tokens"] = reported["prompt_tokens"] + reported["completion_tokens"]
    return {f"{backend}_{key}": value for key, value in reported.items()}


@contextmanager
def detector_call(backend: Literal["onnx", "llm", "vision"], model: str = "") -> Generator[_Attempt, None, None]:
    metrics: Final = _METRICS.get()
    method: Final = f"{backend}:{model}" if model else backend
    if metrics:
        metrics.add(method, {f"{backend}_calls": 1})
    started: Final = time.monotonic()
    attempt: Final = _Attempt()
    try:
        yield attempt
    except BaseException:
        attempt.failed = True
        raise
    finally:
        counts: Final = {
            f"{backend}_latency_ms": round((time.monotonic() - started) * 1000),
            f"{backend}_failures": int(attempt.failed),
            **_tokens(attempt.usage or {}, backend),
        }
        if metrics:
            metrics.add(method, counts)
        verbose_proxy_logger.info("[LocalPresidio] detector=%s usage=%s", method, counts)

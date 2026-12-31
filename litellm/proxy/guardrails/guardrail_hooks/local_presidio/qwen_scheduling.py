"""Process-local admission and de-duplication for synchronous detector calls."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Final, TypeAlias

from .detector_metrics import detector_phase
from .errors import DetectorExecutionError
from .models import DetectedEntity


class DetectorSlots:
    """Work-conserving FIFO queues that alternate when both have waiters."""

    def __init__(self, limit: int) -> None:
        self._limit: Final = limit
        self._free = limit
        self._condition: Final = threading.Condition()
        self._text: Final = deque[object]()
        self._images: Final = deque[object]()
        self._prefer_text = True

    def _next(self) -> object:
        if self._text and (self._prefer_text or not self._images):
            return self._text[0]
        return self._images[0]

    def acquire(self, *, timeout: float, vision: bool = False, cancelled: Callable[[], bool] | None = None) -> bool:
        deadline: Final = time.monotonic() + timeout
        line: Final = self._images if vision else self._text
        ticket: Final = object()
        with self._condition:
            line.append(ticket)
            try:
                while not (cancelled and cancelled()):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    if self._free and self._next() is ticket:
                        self._free -= 1
                        self._prefer_text = vision
                        return True
                    self._condition.wait(min(left, 0.1) if cancelled else left)
                return False
            finally:
                line.remove(ticket)
                if self._free:
                    self._condition.notify_all()

    def release(self) -> None:
        with self._condition:
            if self._free >= self._limit:
                raise ValueError("Detector capacity released twice")
            self._free += 1
            self._condition.notify_all()


_LOCK: Final = threading.Lock()
_POOLS: Final[dict[int, DetectorSlots]] = {}  # mutable-ok: one shared capacity per configured concurrency


def qwen_slots(limit: int) -> DetectorSlots:
    with _LOCK:
        if limit not in _POOLS:
            _POOLS[limit] = DetectorSlots(limit)
        return _POOLS[limit]


_Rows: TypeAlias = tuple[DetectedEntity, ...]


class _Flight:
    def __init__(self) -> None:
        self.done: Final = threading.Event()
        self.rows: _Rows | None = None
        self.failure = "detector_unavailable"


_ACTIVE: Final[dict[str, _Flight]] = {}  # mutable-ok: holds only the active, scoped requests under _LOCK


def share_detection(key: str, model: str, run: Callable[[], _Rows], remaining: Callable[[], float]) -> _Rows:
    candidate: Final = _Flight()
    with _LOCK:
        flight: Final = _ACTIVE.setdefault(key, candidate)
    if flight is not candidate:
        with detector_phase("llm", model, "join", joined=True):
            while not flight.done.wait(min(remaining(), 0.1)):
                pass
            remaining()
            if flight.rows is None:
                raise DetectorExecutionError("Shared detection failed", code=flight.failure, detector="qwen_text")
            return flight.rows

    try:
        flight.rows = run()
    except DetectorExecutionError as exc:
        flight.failure = exc.code
        raise
    else:
        return flight.rows
    finally:
        with _LOCK:
            del _ACTIVE[key]
            flight.done.set()

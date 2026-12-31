from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Final

import pytest

from litellm.proxy.guardrails.guardrail_hooks.local_presidio.detector_metrics import collect_metrics
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.errors import DetectorExecutionError
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import DetectedEntity
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.qwen_scheduling import DetectorSlots, share_detection


def test_busy_images_yield_the_next_slot_to_text_and_alternate_without_starvation() -> None:
    slots: Final = DetectorSlots(1)
    assert slots.acquire(timeout=5, vision=True)
    order: Final[list[str]] = []

    def use(name: str, queued: Event) -> None:
        def ready() -> bool:
            queued.set()
            return False

        assert slots.acquire(timeout=10, vision=name.startswith("image"), cancelled=ready)
        try:
            order.append(name)
        finally:
            slots.release()

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs: Final = []
        for name in ("image-a", "image-b", "text-a", "text-b"):
            queued = Event()
            jobs.append(pool.submit(use, name, queued))
            assert queued.wait(5)
        slots.release()
        for job in jobs:
            job.result()
    assert order == ["text-a", "image-a", "text-b", "image-b"]


def test_images_can_borrow_idle_slots_and_expired_requests_do_not_block_the_queue() -> None:
    slots: Final = DetectorSlots(2)
    assert slots.acquire(timeout=5, vision=True)
    assert slots.acquire(timeout=5, vision=True)
    assert not slots.acquire(timeout=0)
    assert not slots.acquire(timeout=5, vision=True, cancelled=lambda: True)
    slots.release()
    assert slots.acquire(timeout=5)
    slots.release()
    slots.release()


@pytest.mark.parametrize("outcome", ("success", "empty", "timeout", "cancelled_waiter"))
def test_overlap_shares_only_validated_results_and_releases_the_key(outcome: str) -> None:
    entered: Final = Event()
    joined: Final = Event()
    key: Final = f"scope-{outcome}"
    expected: Final = () if outcome == "empty" else (DetectedEntity(2, 4, "PERSON", 1.0),)

    def run() -> tuple[DetectedEntity, ...]:
        entered.set()
        assert joined.wait(5)
        if outcome == "timeout":
            raise DetectorExecutionError("Failed", code="detector_timeout")
        return expected

    def remaining() -> float:
        joined.set()
        if outcome == "cancelled_waiter":
            raise DetectorExecutionError("Cancelled", code="detector_timeout")
        return 5

    def unexpected() -> tuple[DetectedEntity, ...]:
        pytest.fail("A waiter must not launch another detector call")

    with ThreadPoolExecutor(max_workers=1) as pool, collect_metrics() as counts:
        first: Final = pool.submit(share_detection, key, "model", run, lambda: 5)
        assert entered.wait(5)
        if outcome in ("timeout", "cancelled_waiter"):
            with pytest.raises(DetectorExecutionError) as exc:
                share_detection(key, "model", unexpected, remaining)
            assert exc.value.code == "detector_timeout"
        else:
            assert share_detection(key, "model", unexpected, remaining) == expected
        if outcome == "timeout":
            with pytest.raises(DetectorExecutionError):
                first.result()
        else:
            assert first.result() == expected
        assert counts._usage["llm_coalesced"] == 1
        assert counts._usage["llm_calls"] == 0
        assert share_detection(key, "model", lambda: (), remaining=lambda: 5) == ()

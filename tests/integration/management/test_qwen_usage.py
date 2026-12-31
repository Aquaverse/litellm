import json
import uuid
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import write_rows

_PATH: Final = "/guardrails/usage/qwen"
_WINDOW: Final = {"start_date": "2025-02-01", "end_date": "2025-02-02"}


def test_qwen_usage_isolates_detector_channels_and_beijing_dates(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    vision: Final = {
        "guardrail_provider": "local_presidio",
        "detection_method": "llm:other+onnx+vision:qwen3.8-27b",
        "guardrail_usage": {"llm_calls": 40, "vision_calls": 2, "vision_failures": 1, "vision_latency_ms": 70},
    }
    text: Final = {
        "guardrail_provider": "local_presidio",
        "detection_method": "llm:dashscope/Qwen-plus+vision:other",
        "guardrail_usage": {
            "llm_calls": 1,
            "llm_cache_hits": 2,
            "llm_coalesced": 1,
            "llm_prompt_tokens": 11,
            "llm_completion_tokens": 3,
            "llm_total_tokens": 14,
            "llm_latency_ms": 50,
            "vision_calls": 7,
        },
    }
    samples: Final = (
        ("2025-01-31 15:59:59.999", [vision]),
        ("2025-01-31 16:00:00", [vision, text, {**text, "guardrail_provider": "other"}]),
        ("2025-02-01 09:00:00", text),
        ("2025-02-01 16:00:00", [{**vision, "guardrail_usage": {"vision_cache_hits": 3, "vision_calls": "bad"}}]),
        ("2025-02-02 15:59:59.999", [vision, {**text, "guardrail_usage": None}]),
        ("2025-02-02 16:00:00", [text]),
    )
    try:
        for i, (started, entries) in enumerate(samples):
            write_rows(
                """INSERT INTO "LiteLLM_SpendLogs"
                (request_id, call_type, "startTime", "endTime", model, total_tokens, metadata)
                VALUES (%s, 'completion', %s, %s, 'qwen-plus', 9000, %s::jsonb)""",
                (f"{marker}-{i}", started, started, json.dumps({"guardrail_information": entries})),
            )
        result: Final = gateway.get(_PATH, _WINDOW)
        image_row: Final = {
            "channel": "vision",
            "calls": 2,
            "failures": 1,
            "latency_ms": 70,
            "coalesced": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
        assert result["rows"] == [
            {
                "day": "2025-02-01",
                "channel": "llm",
                "calls": 2,
                "cache_hits": 4,
                "coalesced": 2,
                "failures": 0,
                "latency_ms": 100,
                "prompt_tokens": 22,
                "completion_tokens": 6,
                "total_tokens": 28,
            },
            {**image_row, "day": "2025-02-01", "cache_hits": 0},
            {**image_row, "day": "2025-02-02", "cache_hits": 3},
        ]
    finally:
        write_rows('DELETE FROM "LiteLLM_SpendLogs" WHERE request_id LIKE %s', (marker + "-%",))


@pytest.mark.parametrize("end", ["2025-01-31", "2025-03-04"])
def test_qwen_usage_rejects_invalid_windows(gateway: Gateway, end: str) -> None:
    assert gateway.request("GET", _PATH, params={**_WINDOW, "end_date": end}).status_code == 400


def test_qwen_usage_is_only_available_to_proxy_administrators(gateway: Gateway, scenario: Scenario) -> None:
    viewer: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin_viewer"))
    internal: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
    assert gateway.request("GET", _PATH, params=_WINDOW, key=viewer).status_code == 200
    assert gateway.request("GET", "/key/info", key=internal).status_code == 200
    assert gateway.request("GET", _PATH, params=_WINDOW, key=internal).status_code in (401, 403)

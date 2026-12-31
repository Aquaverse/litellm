"""Run explicitly with tests/nexus/run.py disclosure-live after a clean local matrix."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Final

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from tests.integration._support.wire import Reply
from tests.integration.management.test_askpepio_disclosure import (
    CHAT,
    MONTH,
    SCENARIOS,
    MessageList,
    Record,
    exercise,
    open_lab,
)
from tests.nexus.run import ROOT, outcomes


@dataclass(frozen=True, slots=True)
class Sample:
    record: Record
    purpose: str

    @property
    def id(self) -> str:
        return f"{self.record.id}-{self.purpose}-allowed"


def risk(record: Record) -> tuple[int, str]:
    score: Final = (
        3 * (record.format in ("attachment", "followup"))
        + 2 * record.failover
        + 2 * bool(record.alias)
        + (record.language == "mixed")
        + (record.unit == "%")
    )
    return score, sha256(record.id.encode()).hexdigest()


def select() -> Iterator[Sample]:
    for i, original in enumerate(MONTH.records):
        candidates: Final = (r for r in SCENARIOS if r.category == original.category)
        ranked: Final = sorted(candidates, key=risk, reverse=True)
        for j, record in enumerate(ranked[: 15 if i < 2 else 14]):
            yield Sample(record, "internal" if (i + j) % 2 == 0 else "partner")


def check_regression(directory: Path, output: Path) -> None:
    version: Final = (directory / "revision.txt").read_text().splitlines()
    if len(version) != 1 or version != (output / "revision.txt").read_text().splitlines():
        raise SystemExit("Run disclosure-full at this clean revision first.")
    results: Final = outcomes(directory / "disclosure-full.xml")
    required: Final = {
        f"test_disclosure[{r.id}-{purpose}-{access}]"
        for r, purpose, access in product(SCENARIOS, MONTH.purposes, MONTH.routes)
    }
    if len(required) != 2100 or not required.issubset(name.split("::")[-1] for name in results):
        raise SystemExit("Incomplete local matrix.")
    if set(results.values()) != {"passed"}:
        raise SystemExit("Resolve local failures before live inference.")


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)
    total_tokens: int


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    model: str
    usage: Usage


def append(path: Path, **fields: str | int | bool) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(fields, ensure_ascii=False) + "\n")


def run(directory: Path, output: Path, model: str) -> int:
    check_regression(directory, output)
    samples: Final = tuple(select())
    if len({s.record.id for s in samples}) != 100 or Counter(s.purpose for s in samples) != {
        "internal": 50,
        "partner": 50,
    }:
        raise SystemExit("Invalid risk selection.")
    key: Final = dotenv_values(ROOT / ".env", interpolate=False).get("LITELLM_MASTER_KEY")
    if not key:
        raise SystemExit("Set LITELLM_MASTER_KEY in the local .env file.")
    for item in samples:
        append(
            output / "selection.jsonl",
            case=item.id,
            risk=risk(item.record)[0],
            format=item.record.format,
            language=item.record.language,
            failover=item.record.failover,
            alias=bool(item.record.alias),
            model=model,
        )

    with (
        httpx.Client(
            base_url="http://127.0.0.1:4000", trust_env=False, timeout=65, headers={"Authorization": f"Bearer {key}"}
        ) as client,
        tempfile.TemporaryDirectory() as temp,
    ):
        receipts: Final = output / "inference.jsonl"

        def forward(messages: MessageList) -> Reply:
            started: Final = time.monotonic()
            try:
                response: Final = client.post(
                    CHAT,
                    json={
                        "model": model,
                        "messages": messages,
                        "max_tokens": 1024,
                        "reasoning_effort": "low",
                        "stream": False,
                        "store": False,
                    },
                )
                if response.status_code != 200:
                    append(receipts, case=sample.id, status=response.status_code)
                    return Reply(status=400)
                completion: Final = Completion.model_validate_json(response.content)
                receipt: Final = (
                    response.headers.get("x-request-id") or response.headers.get("x-litellm-call-id") or completion.id
                )
                if not receipt or not completion.id or not completion.model or completion.usage.total_tokens < 1:
                    raise ValueError("Missing inference evidence")
                append(
                    receipts,
                    case=sample.id,
                    status=200,
                    model=completion.model,
                    tokens=completion.usage.total_tokens,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    receipt_sha256=sha256(receipt.encode()).hexdigest(),
                    completion_sha256=sha256(completion.id.encode()).hexdigest(),
                )
                return Reply(body=response.content, headers={"x-request-id": receipt})
            except (httpx.HTTPError, ValueError) as error:
                append(receipts, case=sample.id, status=0, error=type(error).__name__)
                return Reply(status=400)

        with open_lab(Path(temp), forward) as lab:
            for index, sample in enumerate(samples, 1):
                try:
                    trace: Final = exercise(
                        lab, sample.record, sample.purpose, "allowed", failover=sample.record.failover
                    )
                except (AssertionError, httpx.HTTPError) as error:
                    frame: Final = traceback.extract_tb(error.__traceback__)[-1]
                    append(
                        output / "results.jsonl",
                        case=sample.id,
                        passed=False,
                        error=type(error).__name__,
                        location=f"{Path(frame.filename).name}:{frame.lineno}",
                    )
                    logging.warning(f"{index}/100 {sample.id} failed")
                    observations: Final = receipts.read_text().splitlines() if receipts.exists() else []
                    if len(observations) != index or json.loads(observations[-1])["status"] != 200:
                        raise SystemExit(
                            "Inference unavailable or outbound check failed. Stopped before further requests."
                        ) from None
                else:
                    append(output / "results.jsonl", case=sample.id, passed=True, trace=trace)
                    logging.warning(f"{index}/100 {sample.id} passed")
    results: Final = tuple(json.loads(row) for row in (output / "results.jsonl").read_text().splitlines())
    calls: Final = tuple(json.loads(row) for row in receipts.read_text().splitlines())
    if len(calls) != 100 or len({r.get("completion_sha256") for r in calls}) != 100:
        raise SystemExit("Expected 100 distinct model completions.")
    passed: Final = sum(r["passed"] for r in results)
    logging.warning(f"Live disclosure passed {passed}/100")
    return 0 if passed == 100 else 1


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))

import asyncio
import base64
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import pytest
import respx

from litellm import Router
from litellm.exceptions import RateLimitError
from litellm.llms.chatgpt.common_utils import ChatGPTClientCredential
from litellm.router_utils.pre_call_checks.chatgpt_concurrency import ConcurrencyMeter
from litellm.router_utils.pre_call_checks.chatgpt_quota import ChatGPTQuota
from litellm.router_utils.pre_call_checks.chatgpt_store import SharedQuotaStore
from tests.integration._support.redis_process import OwnedRedis, owned_redis


@pytest.fixture(scope="module")
def quota_redis(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedRedis]:
    with owned_redis(tmp_path_factory.mktemp("chatgpt-quota")) as server:
        yield server


def _usage(request: httpx.Request) -> httpx.Response:
    account: Final = request.headers["chatgpt-account-id"]
    return httpx.Response(
        200,
        json={
            "rate_limit": {
                "primary_window": {
                    "used_percent": 100 if account == "short" else 10,
                    "limit_window_seconds": 18000,
                    "reset_at": 4102444800,
                },
                "secondary_window": {
                    "used_percent": 100 if account == "weekly" else 20,
                    "limit_window_seconds": 604800,
                    "reset_at": 4102544800,
                },
            }
        },
    )


def _inference(request: httpx.Request) -> httpx.Response:
    account: Final = request.headers["chatgpt-account-id"]
    assert account == "ready"
    assert "chatgpt_auth_file" not in request.content.decode()
    message: Final = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "served", "annotations": []}],
    }
    response: Final = {
        "id": "resp_ready",
        "object": "response",
        "created_at": 1780000000,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [message],
        "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
    }
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "served",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": response},
    )
    return httpx.Response(
        200,
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        headers={
            "content-type": "text/event-stream",
            "x-codex-primary-used-percent": "100",
            "x-codex-primary-window-minutes": "300",
            "x-codex-primary-reset-at": "4102444800",
        },
    )


def _deployment(directory: Path, account: str) -> dict[str, object]:
    auth: Final = directory / f"{account}.json"
    auth.write_text(json.dumps({"access_token": "<TOKEN>", "expires_at": 4102444800, "account_id": account}))
    return {
        "model_name": "pool",
        "model_info": {"mode": "responses", "id": account},
        "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": str(auth)},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["responses", "chat"])
@pytest.mark.parametrize("stream", [True, False])
async def test_two_routers_share_usage_probes_and_pause_on_response_headers(
    tmp_path: Path, quota_redis: OwnedRedis, monkeypatch: pytest.MonkeyPatch, endpoint: str, stream: bool
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    deployments: Final = tuple(_deployment(tmp_path, name) for name in ("short", "weekly", "ready"))
    first, second = (
        Router(
            model_list=list(deployments),
            redis_host=quota_redis.host,
            redis_port=quota_redis.port,
            optional_pre_call_checks=["chatgpt_quota"],
            num_retries=0,
        )
        for _ in range(2)
    )
    with respx.mock as http:
        usage: Final = http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
        inference: Final = http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_inference)
        picks: Final = await asyncio.gather(*(r.select("pool") for r in (first, second)))
        assert [pick["model_info"]["id"] for pick in picks] == ["ready", "ready"]
        messages: Final = [{"role": "user", "content": "test"}]
        result: Final = await (
            first.aresponses(model="pool", input=messages, stream=stream)
            if endpoint == "responses"
            else first.acompletion(model="pool", messages=messages, stream=stream)
        )
        if stream:
            assert [chunk async for chunk in result]
        with pytest.raises(RateLimitError):
            await second.aresponses(model="pool", input=[{"role": "user", "content": "test"}])
        assert (usage.call_count, inference.call_count) == (3, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_managed_attempts_track_stream_lifetime_in_redis(
    quota_redis: OwnedRedis, monkeypatch: pytest.MonkeyPatch, endpoint: str, cancel: bool
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    ref: Final = f"db://codex/{uuid4().hex}"

    async def load_account(name: str) -> ChatGPTClientCredential:
        assert name == ref
        claim: Final = b'{"https://api.openai.com/auth":{"chatgpt_account_id":"ready"}}'
        token: Final = "mock." + base64.urlsafe_b64encode(claim).decode().rstrip("=") + ".mock"
        return ChatGPTClientCredential(token, "ready")

    monkeypatch.setattr(ChatGPTQuota, "load_account", load_account)
    deployment: Final = {
        "model_name": "pool",
        "model_info": {"mode": "responses", "id": "ready"},
        "litellm_params": {"model": "chatgpt/gpt-6.3-astra", "chatgpt_auth_file": ref},
    }
    first, second = (
        Router(
            model_list=[deployment],
            redis_host=quota_redis.host,
            redis_port=quota_redis.port,
            optional_pre_call_checks=["chatgpt_quota"],
            num_retries=0,
        )
        for _ in range(2)
    )
    meter: Final = ConcurrencyMeter(SharedQuotaStore(second.health().store))
    with respx.mock as http:
        http.get("https://chatgpt.com/backend-api/wham/usage").mock(side_effect=_usage)
        http.post("https://chatgpt.com/backend-api/codex/responses").mock(side_effect=_inference)
        messages: Final = [{"role": "user", "content": "test"}]
        stream: Final = await (
            first.aresponses(model="pool", input=messages, stream=True)
            if endpoint == "responses"
            else first.acompletion(model="pool", messages=messages, stream=True)
        )
        assert (await meter.report(ref)).active == 1
        if cancel:
            await stream.aclose()
        else:
            assert [chunk async for chunk in stream]
        report: Final = await meter.report(ref)
        assert report.active == 0 and report.peak == 1
        assert (report.levels[0].succeeded, report.levels[0].cancelled) == (int(not cancel), int(cancel))

import json
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.hooks.proxy_track_cost_callback import failure_spend_start_time
from litellm.proxy.management_endpoints.askpepio.gateway_files import expand
from litellm.proxy.management_endpoints.askpepio.gateway_runtime import prepare


def test_reject_excess_attachments_before_decoding() -> None:
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,invalid"}}
    text: Final = {"role": "user", "content": "test"}
    for rows in (
        [{"role": "user", "content": [image] * 9}],
        [*([text] * 511), {"role": "user", "content": [image, {"type": "text", "text": "end"}]}],
    ):
        with pytest.raises(HTTPException, match="too_many_parts"):
            expand(json.dumps({"messages": rows}).encode())
    with pytest.raises(HTTPException, match="unreadable_attachment"):
        expand(json.dumps({"messages": [{"role": "user", "content": [image] * 8}]}).encode())


@pytest.mark.asyncio
async def test_failed_admission_includes_check_time_without_storing_content() -> None:
    data: Final = {"model": "test", "messages": [{"role": "user", "content": "private"}]}
    processing: Final = ProxyBaseLLMRequestProcessing(data=data)
    with patch("litellm.proxy.management_endpoints.askpepio.gateway_runtime.prepare") as admission:
        admission.side_effect = HTTPException(503, "attachment_analysis_failed")
        before: Final = datetime.now()
        with pytest.raises(HTTPException, match="attachment_analysis_failed"):
            await processing.common_processing_pre_call_logic(
                request=MagicMock(),
                general_settings={},
                user_api_key_dict=UserAPIKeyAuth(),
                proxy_logging_obj=MagicMock(),
                proxy_config=MagicMock(),
                route_type="acompletion",
            )
    after: Final = datetime.now()
    assert before <= failure_spend_start_time(data) <= after
    assert "private" not in str(data)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason", ["attachment_analysis_failed", "privacy_detector_unavailable", "managed_admission_busy"]
)
async def test_only_failed_privacy_checks_suppress_transport_retry(reason: str) -> None:
    with (
        patch("litellm.proxy.management_endpoints.askpepio.gateway_runtime.enabled", return_value=True),
        patch("litellm.proxy.management_endpoints.askpepio.gateway_runtime._prepare_managed") as admission,
    ):
        admission.side_effect = HTTPException(503, reason, headers={"X-Request-ID": "example"})
        with pytest.raises(HTTPException) as failure:
            await prepare(MagicMock(), UserAPIKeyAuth())
    headers: Final = failure.value.headers or {}
    assert headers["X-Request-ID"] == "example"
    assert headers.get("x-should-retry") == (None if reason == "managed_admission_busy" else "false")
    admission.assert_awaited_once()

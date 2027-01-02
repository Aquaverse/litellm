from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
)
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    get_trusted_callback_params,
    initialize_standard_callback_dynamic_params,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.redact_messages import MESSAGE_REDACTION_ENABLE_HEADERS
from litellm.litellm_core_utils.served_output_texts import MASKED_SPEND_TEXTS_KEY, MaskedSpendTexts, served_output_texts
from litellm.proxy.spend_tracking.spend_tracking_utils import should_store_prompts_and_responses_in_spend_logs
from litellm.secret_managers.main import str_to_bool

from .dual_check import is_loopback_url
from .guardrail import LocalPresidioGuardrail
from .models import MAX_CHAT_CHARS
from .privacy import Privacy, gateway_detector, mask_spend_texts
from .recipient_policy import extract_privacy_constraints
from .recognizers import PiiDetector
from .restorer import get_container_field
from .tiered_policy import evaluate_policy_intersection

if TYPE_CHECKING:
    from litellm.proxy.management_endpoints.askpepio.gateway_runtime import Managed


@lru_cache(maxsize=4)
def _local_detector(detector: PiiDetector) -> PiiDetector:
    cfg: Final = detector.config
    if not cfg.remote_analyzer_url or is_loopback_url(cfg.remote_analyzer_url):
        return detector
    return PiiDetector(replace(cfg, remote_analyzer_url="", local_only=True))


def _message(item: object) -> tuple[str, str] | None:
    message: Final = as_str_mapping(item) or {}
    role: Final = message.get("role")
    if not isinstance(role, str) or role not in {"system", "developer", "user", "assistant", "tool"}:
        return None
    content: Final = message.get("content")
    if isinstance(content, str):
        return role, content
    parts: Final = (as_str_mapping(p) or {} for p in as_object_list(content) or ())
    text: Final = "".join(
        value
        for part in parts
        if part.get("type") in ("text", "input_text", "output_text") and isinstance(value := part.get("text"), str)
    )
    return (role, text) if text else None


def _mask(
    messages: tuple[tuple[str, str], ...], policy: Privacy, detector: PiiDetector, result: object
) -> MaskedSpendTexts:
    outputs: Final = tuple(choice.content or choice.refusal or "" for choice in served_output_texts(result) or ())
    texts: Final = (*(text for _, text in messages), *outputs)
    if sum(map(len, texts)) > MAX_CHAT_CHARS:
        return MaskedSpendTexts()
    masked: Final = mask_spend_texts(texts, policy, _local_detector(detector))
    if len(masked) != len(texts):
        return MaskedSpendTexts()
    before: Final = sum(text.count("\ufffd") for text in outputs)
    after: Final = sum(text.count("\ufffd") for text in masked[len(messages) :])
    if before or after:
        verbose_proxy_logger.warning("stream_utf8 stage=spend before_mask=%d after_mask=%d", before, after)
    choices: Final = as_object_list(get_container_field(result, "choices")) or ()
    reasons: Final = tuple(_safe_finish_reason(choice) for choice in choices)
    return MaskedSpendTexts(
        tuple((role, masked[i]) for i, (role, _) in enumerate(messages)),
        masked[len(messages) :],
        reasons if len(reasons) == len(outputs) else (),
    )


def _safe_finish_reason(choice: object) -> str | None:
    reason: Final = get_container_field(choice, "finish_reason")
    if isinstance(reason, str) and reason in {"stop", "length", "content_filter", "tool_calls", "function_call"}:
        return reason
    return None


def _allows_retention(data: Mapping[str, object], detector: PiiDetector) -> bool:
    metadata: Final = as_str_mapping(data.get("metadata")) or {}
    sources: Final = (
        data,
        metadata,
        as_str_mapping(metadata.get("requester_metadata")),
        as_str_mapping(data.get("privacy_policy")),
        as_str_mapping(metadata.get("privacy_policy")),
        as_str_mapping(metadata.get("request_privacy_policy")),
        as_str_mapping(metadata.get("app_privacy_policy")),
    )
    if any(source and source.get("retention_policy") == "no_retention" for source in sources):
        return False
    constraints: Final = extract_privacy_constraints(data, detector.config)
    if constraints.no_retention or constraints.allowed_raw_entities:
        return False
    try:
        return not evaluate_policy_intersection(data, detector.config).no_retention
    except (HTTPException, ValueError, TypeError):
        return False


def configure_spend_masking(data: Mapping[str, object], detector: PiiDetector, policy: Privacy | None = None) -> None:
    logger: Final = data.get("litellm_logging_obj")
    if not isinstance(logger, Logging):
        return
    dynamic: Final = logger.standard_callback_dynamic_params
    already_hidden: Final = dynamic.get("turn_off_message_logging")
    dynamic["turn_off_message_logging"] = True
    logger.model_call_details[MASKED_SPEND_TEXTS_KEY] = MaskedSpendTexts()
    metadata: Final = as_str_mapping(data.get(get_metadata_variable_name_from_kwargs(data))) or {}
    headers: Final = as_str_mapping(metadata.get("headers")) or {}
    if litellm.turn_off_message_logging or not should_store_prompts_and_responses_in_spend_logs(metadata):
        return
    if any(headers.get(key) for key in MESSAGE_REDACTION_ENABLE_HEADERS):
        return
    if policy is None:
        if already_hidden or not _allows_retention(data, detector):
            return
    else:
        # Managed.sanitized hides the unscanned exchange in metadata. Team and parent restrictions still apply.
        restrictions: Final = (
            dict(get_trusted_callback_params(data)),
            data,
            initialize_standard_callback_dynamic_params(),
        )
        if any(
            str_to_bool(str(source["turn_off_message_logging"])) is not False
            for source in restrictions
            if "turn_off_message_logging" in source
        ):
            return
    supplied: Final = data.get("messages", data.get("input"))
    messages: Final = (
        (("user", supplied),)
        if isinstance(supplied, str)
        else tuple(msg for item in as_object_list(supplied) or () if (msg := _message(item)) is not None)
    )
    if messages:
        logger.mask_spend_text = partial(_mask, messages, policy or Privacy(), detector)


def configure_proxy_spend_masking(data: Mapping[str, object], admission: Managed | None) -> None:
    if admission is not None:
        if admission.spend_masking_policy is not None:
            configure_spend_masking(data, gateway_detector(), admission.spend_masking_policy)
        return
    callbacks: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(LocalPresidioGuardrail)
    guards: Final = tuple(g for g in callbacks if isinstance(g, LocalPresidioGuardrail) and g.team_scope_allows(data))
    if guards and not any(guard.handles_pre_call(data) for guard in guards):
        configure_spend_masking(data, guards[0].managed_detector)

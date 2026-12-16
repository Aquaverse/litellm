from __future__ import annotations

from .pre_call_guard import enforce_stage_a_raw_body_precheck, enforce_stage_a_resolved_pre_call
from .reasoning_guard import (
    attach_reasoning_provenance_to_response,
    enforce_stage_a_reasoning_pre_call,
    reasoning_ciphertext_sha256,
    reasoning_hmac_key,
    sign_reasoning_token,
    validate_stage_a_reasoning_params,
)
from .response_and_stream_guard import (
    GenerationOutcome,
    StageAGenerationRecord,
    compute_stage_a_generation_metrics,
    finalize_stage_a_non_streaming_response,
    wrap_stage_a_streaming_iterator,
)
from .support_matrix import (
    STAGE_A_ALLOWED_EXTRA_BODY_KEYS,
    STAGE_A_ALLOWED_RESPONSES_INCLUDES,
    STAGE_A_CHAT_SUPPORTED_PARAMS,
    STAGE_A_ERROR_CATALOG,
    STAGE_A_HOSTED_SERVER_TOOL_TYPES,
    STAGE_A_INTERNAL_PROXY_KEYS,
    STAGE_A_RESPONSES_SUPPORTED_PARAMS,
    StageASchemaSpec,
    get_stage_a_support_matrix,
    is_stage_a_enabled,
    raise_stage_a_http_error,
)

__all__ = (
    "STAGE_A_ALLOWED_EXTRA_BODY_KEYS",
    "STAGE_A_ALLOWED_RESPONSES_INCLUDES",
    "STAGE_A_CHAT_SUPPORTED_PARAMS",
    "STAGE_A_ERROR_CATALOG",
    "STAGE_A_HOSTED_SERVER_TOOL_TYPES",
    "STAGE_A_INTERNAL_PROXY_KEYS",
    "STAGE_A_RESPONSES_SUPPORTED_PARAMS",
    "GenerationOutcome",
    "StageAGenerationRecord",
    "StageASchemaSpec",
    "attach_reasoning_provenance_to_response",
    "compute_stage_a_generation_metrics",
    "enforce_stage_a_raw_body_precheck",
    "enforce_stage_a_reasoning_pre_call",
    "enforce_stage_a_resolved_pre_call",
    "finalize_stage_a_non_streaming_response",
    "get_stage_a_support_matrix",
    "is_stage_a_enabled",
    "raise_stage_a_http_error",
    "reasoning_ciphertext_sha256",
    "reasoning_hmac_key",
    "sign_reasoning_token",
    "validate_stage_a_reasoning_params",
    "wrap_stage_a_streaming_iterator",
)

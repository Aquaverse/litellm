from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel


class LocalPresidioOptionalParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    pii_replace_enable: bool | Literal["true", "false", "metadata"] | None = Field(
        default=None,
        description=(
            "Controls when reversible PII replacement runs: True enables on every request, "
            "False runs mandatory credential redaction only, 'metadata' requires per-request metadata opt-in."
        ),
    )
    pii_replace_metadata_key: str | None = Field(
        default=None,
        description="Metadata key used for per-request PII replacement opt-in (default 'pii_replace').",
    )
    tool_restore_metadata_key: str | None = Field(
        default=None,
        description="Metadata key controlling whether tool call arguments are restored (default 'pii_restore_tools').",
    )
    entities: tuple[str, ...] | None = Field(
        default=None,
        description="Entity types analyzed by the local Presidio engine.",
    )
    detect_address: bool | None = Field(
        default=None,
        description="Detect and replace Chinese, English, and German street addresses.",
    )
    detect_cn_id: bool | None = Field(
        default=None,
        description="Detect and replace 18-digit Mainland China resident ID numbers.",
    )
    detect_de_id: bool | None = Field(
        default=None,
        description="Detect and replace German payroll/tax IDs, SV numbers, birthdates, and DE IBANs.",
    )
    detect_de_person: bool | None = Field(
        default=None,
        description="Detect and replace German person names in German content.",
    )
    mixed_script_analysis: bool | None = Field(
        default=None,
        description="Run a secondary English analysis pass on CJK messages containing Latin name patterns.",
    )
    doc_image_policy: Literal["redact", "pass", "drop", "block"] | None = Field(
        default=None,
        description="Policy for page images accompanying extracted file text (default 'redact').",
    )
    non_text_policy: Literal["redact", "pass", "drop", "block"] | None = Field(
        default=None,
        description="Policy for standalone images and non-text parts when PII replacement is active.",
    )
    attachment_vision: Mapping[str, object] | None = Field(
        default=None, repr=False, description="Opt-in Qwen page recognition with verified local RapidOCR redaction."
    )
    text_llm: Mapping[str, object] | None = Field(
        default=None, repr=False, description="Opt-in external Chat Completions detector for unmasked text."
    )
    image_font: str | None = Field(default=None, description="TrueType font for image pseudonyms.")
    image_max_bytes: int | None = Field(default=None, gt=0, description="Maximum decoded image bytes.")
    ocr_engine: Literal["auto", "rapidocr", "tesseract"] | None = Field(
        default=None,
        description="OCR engine selection for image redaction.",
    )
    ocr_langs: str | None = Field(
        default=None,
        description="Plus-separated Tesseract traineddata language codes (default 'chi_sim+eng').",
    )
    show_replacements: bool | None = Field(
        default=None,
        description="Append a user-visible privacy protection replacement summary to assistant replies.",
    )
    show_replacements_scope: Literal["last", "all"] | None = Field(
        default=None,
        description="Legacy option. Both values limit the summary to the current user's direct input.",
    )
    show_replacements_original: Literal["full", "masked"] | None = Field(
        default=None,
        description="Show full original values or masked previews in the privacy notice.",
    )
    use_model_replacement: bool | None = Field(
        default=None,
        description="Enable optional second-stage OpenAI-compatible model enhancement for natural surrogates.",
    )
    replace_model_api_key: str | None = Field(
        default=None,
        description="API key for the optional second-stage replacement generator.",
    )
    replace_model_base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL for the optional second-stage replacement generator.",
    )
    replace_model_name: str | None = Field(
        default=None,
        description="Model name for the optional second-stage replacement generator.",
    )
    analyzer_config_path: str | None = Field(
        default=None,
        description="Optional path to a Presidio NlpEngineProvider YAML configuration file.",
    )
    remote_analyzer_url: str | None = Field(
        default=None,
        description="Optional base URL of a standalone Presidio ONNX analyzer service (e.g., 'http://127.0.0.1:5001').",
    )
    remote_analyzer_api_key: str | None = Field(
        default=None,
        description="Optional Bearer token used to authenticate with the standalone Presidio ONNX analyzer service.",
    )
    remote_analyzer_timeout_seconds: float | None = Field(
        default=None,
        description="HTTP request timeout in seconds for remote Presidio ONNX analyzer calls (default 10.0).",
    )
    remote_analyzer_chunk_chars: int | None = Field(
        default=None,
        description="Maximum characters sent per remote Presidio ONNX analyze chunk (default 1800).",
    )
    remote_analyzer_concurrency: int | None = Field(
        default=None,
        ge=1,
        description="Maximum concurrent ONNX analysis requests per detector (default 2).",
    )
    remote_analyzer_deadline_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Total budget for remote analysis including queueing, chunks, and retries (default 30 seconds).",
    )
    remote_analyzer_version: str | None = Field(
        default=None,
        description="Analyzer revision used to separate cached detections across model and rule updates.",
    )
    remote_analyzer_max_retries: int | None = Field(
        default=None,
        description="Number of transient timeout or 5xx retries per remote Presidio ONNX chunk (default 0).",
    )
    remote_analyzer_fallback_to_local: bool | None = Field(
        default=None,
        description="Fall back to the local Presidio or regex analyzer when remote ONNX analysis fails (default false).",
    )
    public_persons_path: str | None = Field(
        default=None,
        description="Optional path to a pipe-delimited public figures allowlist file.",
    )
    local_only: bool | None = Field(
        default=None,
        description="Enforce strict LocalOnly mode banning external analyzers, classifiers, callbacks, and hosts.",
    )
    dual_check_enabled: bool | None = Field(
        default=None,
        description="Require both rule/NER detection and semantic classification on every protected request.",
    )
    min_confidence_threshold: float | None = Field(
        default=None,
        description="Minimum score below which detected spans fail closed and pause the request (default 0.70).",
    )
    semantic_classifier_mode: str | None = Field(
        default=None,
        description="Semantic classifier backend mode: 'local', 'http', or 'internal_model'.",
    )
    semantic_classifier_url: str | None = Field(
        default=None,
        description="Optional HTTP endpoint URL when semantic_classifier_mode is 'http'.",
    )
    semantic_classifier_api_key: str | None = Field(
        default=None,
        description="Optional Bearer token for HTTP semantic classifier calls.",
    )
    semantic_classifier_model: str | None = Field(
        default=None,
        description="Optional model name for bounded internal semantic classifier execution.",
    )
    semantic_classifier_timeout_seconds: float | None = Field(
        default=None,
        description="Timeout in seconds for semantic classifier execution (default 5.0).",
    )
    retain_business_payload_in_logs: bool | None = Field(
        default=None,
        description="Whether business request/response text is retained in proxy logs (default false).",
    )
    default_no_retention: bool | None = Field(
        default=None,
        description="Default Zero/No-Retention privacy constraint applied when requests omit explicit flags.",
    )
    audit_fail_closed: bool | None = Field(
        default=None,
        description="Block upstream execution when pre-call metadata audit logging fails (default true).",
    )
    allowed_recipients: list[str] | None = Field(  # mutable-ok: Pydantic request config schema field
        default=None,
        description="Default allowlist of permitted upstream providers or deployment targets.",
    )
    allowed_regions: list[str] | None = Field(  # mutable-ok: Pydantic request config schema field
        default=None,
        description="Default allowlist of permitted upstream processing regions.",
    )
    disallowed_entity_types: list[str] | None = Field(  # mutable-ok: Pydantic request config schema field
        default=None,
        description="Default blocklist of PII entity types that cannot be routed even in pseudonymized form.",
    )
    allowed_raw_entities: list[str] | None = Field(  # mutable-ok: Pydantic request config schema field
        default=None,
        description="Optional default allowlist of entity types permitted without transformation.",
    )
    policy_version: str | None = Field(
        default=None,
        description="Version identifier reported in machine-readable privacy policy receipts.",
    )
    tenant_policy_json: str | None = Field(
        default=None,
        description="Optional JSON string specifying tenant-level L0-L4 baseline privacy rules.",
    )
    allow_ui_restore: bool | None = Field(
        default=None,
        description="Whether assistant visible text responses may restore pseudonymized values (default true).",
    )
    allow_tool_restore: bool | None = Field(
        default=None,
        description="Whether tool-call argument payloads may restore pseudonymized values (default true).",
    )
    min_aggregation_group_size: int | None = Field(
        default=None,
        description="Minimum distinct entities required per bucket when applying AGGREGATE actions (default 2).",
    )
    pdf_output_mode: str | None = Field(
        default=None,
        description="PDF reconstruction mode: 'text' (default) or 'flattened_pdf'.",
    )
    pdf_max_pages: int | None = Field(
        default=None,
        description="Maximum permitted pages per uploaded PDF attachment (default 32).",
    )
    pdf_max_bytes: int | None = Field(
        default=None,
        description="Maximum permitted decoded byte length per uploaded PDF attachment.",
    )
    pdf_min_ocr_chars: int | None = Field(
        default=None,
        description="Minimum non-whitespace OCR characters required on image-only PDF pages (default 4).",
    )
    pdf_min_ocr_confidence: float | None = Field(
        default=None,
        description="Minimum OCR line confidence threshold accepted on PDF pages (default 0.70).",
    )
    admitted_modalities: list[str] | None = Field(  # mutable-ok: Pydantic request config schema field
        default=None,
        description="Admitted input attachment modalities (default ['text', 'image', 'pdf']).",
    )


class LocalPresidioGuardrailConfigModel(GuardrailConfigModel[LocalPresidioOptionalParams]):
    model_config = ConfigDict(frozen=True)

    @staticmethod
    def ui_friendly_name() -> str:
        return "Local Presidio PII Pseudonymization"

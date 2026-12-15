from __future__ import annotations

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
        description="Whether the replacement summary lists only the latest user turn ('last') or 'all'.",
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
        description="HTTP request timeout in seconds for remote Presidio ONNX analyzer calls (default 5.0).",
    )
    public_persons_path: str | None = Field(
        default=None,
        description="Optional path to a pipe-delimited public figures allowlist file.",
    )


class LocalPresidioGuardrailConfigModel(GuardrailConfigModel[LocalPresidioOptionalParams]):
    model_config = ConfigDict(frozen=True)

    @staticmethod
    def ui_friendly_name() -> str:
        return "Local Presidio PII Pseudonymization"

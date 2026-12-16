"""Configuration schema for the Prompt Injection Shield guardrail."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .base import GuardrailConfigModel


class PromptInjectionShieldGuardrailConfigModel(GuardrailConfigModel[BaseModel]):
    """Configuration schema for independent prompt injection detection and allowlists."""

    model_config = ConfigDict(frozen=True)

    enforcement_mode: Literal["block", "audit_only", "disabled"] = Field(
        default="block",
        description="Enforcement behavior when an unauthorized prompt injection is detected.",
    )
    confidence_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum normalized classifier confidence required to trigger a rule finding.",
    )
    local_only: bool = Field(
        default=False,
        description="When true, fail closed if any external remote classifier is configured.",
    )
    mandatory_non_exempt_rule_ids: tuple[str, ...] = Field(
        default=(),
        description="Tenant mandatory rule identifiers that caller allowlists may never exempt.",
    )
    protected_pii_guardrails: tuple[str, ...] = Field(
        default=("local_presidio", "presidio"),
        description="Protected PII/secret guardrails that prompt injection allowlists cannot disable.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        """UI-friendly display name for the guardrail."""
        return "Prompt Injection Shield"

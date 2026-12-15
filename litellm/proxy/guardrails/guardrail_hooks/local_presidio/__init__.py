from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.integrations.custom_guardrail import GuardrailSetupError
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.guardrails import SupportedGuardrailIntegrations

from .config import LocalPresidioConfig
from .guardrail import LocalPresidioDependencies, LocalPresidioGuardrail
from .recognizers import RemotePresidioOnnxAnalyzer

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "pii_replace_enable",
    "pii_replace_metadata_key",
    "tool_restore_metadata_key",
    "entities",
    "detect_address",
    "detect_cn_id",
    "detect_de_id",
    "detect_de_person",
    "mixed_script_analysis",
    "doc_image_policy",
    "non_text_policy",
    "ocr_engine",
    "ocr_langs",
    "show_replacements",
    "show_replacements_scope",
    "show_replacements_original",
    "use_model_replacement",
    "replace_model_api_key",
    "replace_model_base_url",
    "replace_model_name",
    "analyzer_config_path",
    "remote_analyzer_url",
    "remote_analyzer_api_key",
    "remote_analyzer_timeout_seconds",
    "public_persons_path",
)

_NO_EXTRAS: Final[Mapping[str, object]] = MappingProxyType({})


def _extract_config_overrides(litellm_params: LitellmParams) -> Mapping[str, object]:
    optional_params: Final[object] = getattr(litellm_params, "optional_params", None)
    extras: Final = litellm_params.model_extra or _NO_EXTRAS
    extracted: Final[dict[str, object]] = {}  # mutable-ok: builds frozen config override mapping
    for field_name in _CONFIG_FIELDS:
        opt_val = attribute_or_none(optional_params, field_name) if optional_params is not None else None
        top_val = getattr(litellm_params, field_name, None)
        extra_val = extras.get(field_name)
        chosen = opt_val if opt_val is not None else (top_val if top_val is not None else extra_val)
        if chosen is not None:
            extracted[field_name] = chosen
    return MappingProxyType(extracted)


def initialize_guardrail(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
) -> CustomGuardrail:
    import litellm

    try:
        overrides: Final = _extract_config_overrides(litellm_params)
        config: Final = LocalPresidioConfig.from_env(overrides)
        guardrail_name: Final = guardrail["guardrail_name"] or "local_presidio"
        callback: Final = LocalPresidioGuardrail(
            guardrail_name=guardrail_name,
            event_hook=litellm_params.mode,
            default_on=bool(litellm_params.default_on),
            config=config,
        )
    except (ValueError, TypeError, OSError, RuntimeError) as setup_error:
        raise GuardrailSetupError(str(setup_error)) from setup_error

    litellm.logging_callback_manager.add_litellm_callback(  # pyright: ignore[reportUnknownMemberType]  # callback manager is untyped
        callback
    )
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.LOCAL_PRESIDIO.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.LOCAL_PRESIDIO.value: LocalPresidioGuardrail,
}

__all__ = (
    "LocalPresidioConfig",
    "LocalPresidioDependencies",
    "LocalPresidioGuardrail",
    "RemotePresidioOnnxAnalyzer",
    "guardrail_class_registry",
    "guardrail_initializer_registry",
    "initialize_guardrail",
)

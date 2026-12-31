from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Final, Literal, Self, TypeAlias
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, model_validator

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import object_items

DEFAULT_PII_ENTITIES: Final[tuple[str, ...]] = (
    "PERSON",
    "ORGANIZATION",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "IP_ADDRESS",
    "MAC_ADDRESS",
    "URL",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_BANK_NUMBER",
    "US_SSN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "CN_ID_CARD",
    "DE_TAX_ID",
    "DE_SV_NUMBER",
    "DE_BIRTHDATE",
    "DATE_OF_BIRTH",
    "API_KEY",
    "SECRET",
    "OTP",
)

DEFAULT_ANALYZE_ROLES: Final[frozenset[str]] = frozenset({"user", "assistant", "tool", "function"})
VALID_POLICIES: Final[frozenset[str]] = frozenset({"redact", "pass", "drop", "block"})
DEFAULT_OCR_LANGS: Final = "chi_sim+eng"
DEFAULT_REMOTE_ANALYZER_CHUNK_CHARS: Final = 1800
DEFAULT_REMOTE_ANALYZER_CONCURRENCY: Final = 2
DEFAULT_REMOTE_ANALYZER_DEADLINE_SECONDS: Final = 30.0
DEFAULT_REMOTE_ANALYZER_VERSION: Final = "cluener-v2"
_FALLBACK_PROCESS_SALT: Final = os.urandom(32)


def _env_bool(name: str, default: bool) -> bool:
    raw: Final = os.getenv(name)
    if raw is None:
        return default
    lowered: Final = raw.strip().lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    return default


def _parse_int_or_default(raw: str | None, name: str, default: int) -> int:
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        verbose_proxy_logger.warning("[LocalPresidio Config] invalid %s=%r; using default=%d", name, raw, default)
        return default


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    parsed: Final = _parse_int_or_default(os.getenv(name), name, default)
    return max(minimum, parsed) if minimum is not None else parsed


def _parse_float_or_default(raw: str | None, name: str, default: float) -> float:
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        verbose_proxy_logger.warning("[LocalPresidio Config] invalid %s=%r; using default=%s", name, raw, default)
        return default


def _env_float(name: str, default: float, minimum: float | None = None) -> float:
    parsed: Final = _parse_float_or_default(os.getenv(name), name, default)
    return max(minimum, parsed) if minimum is not None else parsed


def _parse_policy(raw: str | None, default: str | None) -> str | None:
    if raw is None:
        return default
    normalized: Final = raw.strip().lower()
    if normalized in VALID_POLICIES:
        return normalized
    return default or "block"


def _parse_csv_words(raw: str | None, *, lower: bool = False) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset((part.strip().lower() if lower else part.strip()) for part in raw.split(",") if part.strip())


def _resolve_scope_hash_key(explicit_key: str | None) -> bytes:
    candidate: Final = (
        explicit_key or os.getenv("PII_SURROGATE_HMAC_KEY", "").strip() or os.getenv("LITELLM_SALT_KEY", "").strip()
    )
    if candidate:
        return hashlib.sha256(candidate.encode("utf-8")).digest()
    return _FALLBACK_PROCESS_SALT


def _normalize_enable_mode(value: bool | str | None) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        lowered: Final = value.strip().lower()
        if lowered in {"true", "false", "metadata"}:
            return lowered
    env_mode: Final = os.getenv("PII_REPLACE_ENABLE", "").strip().lower()
    if env_mode in {"true", "false"}:
        return env_mode
    return ""


def _resolve_env_ref(value: str) -> str:
    trimmed: Final = value.strip()
    if trimmed.startswith("os.environ/"):
        env_key: Final = trimmed.removeprefix("os.environ/").strip()
        return (os.getenv(env_key) or "").strip() if env_key else ""
    return trimmed


# Independent model instances are leased per process. Each uses two ONNX intra-op threads.
RAPIDOCR_WORKERS: Final = min(3, max(1, (os.cpu_count() or 1) // 2), _env_int("PII_RAPIDOCR_WORKERS", 3, 1))


class RapidOptions(BaseModel, frozen=True, extra="forbid"):
    intra_op_num_threads: Literal[2] = 2
    inter_op_num_threads: Literal[1] = 1
    return_word_box: Literal[True] = True


class AttachmentVision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True, strict=True)
    enabled: Literal[True] = True
    rapidocr: RapidOptions = RapidOptions()
    model: Literal["qwen3.8-27b"] = "qwen3.8-27b"
    base_url: str
    api_key: SecretStr = Field(repr=False)
    endpoint_scope: Literal["external", "internal"]
    allow_external_pages: bool = False
    comparison_ttl_seconds: int = Field(default=0, ge=0, le=86400)
    pdf_output: Literal["page_images"] = "page_images"
    concurrency: int = Field(default=2, ge=1, le=16)
    page_timeout_seconds: float = Field(default=30, gt=0, le=120)
    request_deadline_seconds: float = Field(default=90, gt=0, le=600)

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        url: Final = urlsplit(self.base_url)
        host: Final = url.hostname or ""
        if (
            not self.api_key.get_secret_value().strip()
            or any((url.username, url.query, url.fragment))
            or "\\" in self.base_url
        ):
            raise ValueError("invalid attachment vision credentials or URL")
        if self.endpoint_scope == "external":
            if not self.allow_external_pages or self.base_url.rstrip("/") != (
                "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
            ):
                raise ValueError("external page processing not authorized")
        else:
            if self.allow_external_pages or url.scheme not in ("http", "https") or any((not host, "@" in url.netloc)):
                raise ValueError("invalid internal vision route")
            if host != "localhost" and not host.endswith((".svc.cluster.local", ".internal")):
                addr: Final = ip_address(host)
                if not addr.is_private or addr.is_link_local or addr.is_unspecified:
                    raise ValueError("internal vision endpoint required")
        return self


class TextLLM(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True, strict=True)
    allow_external_text: Literal[True]
    model: str = Field(min_length=1, max_length=256, pattern=r"^[a-zA-Z0-9_./:@-]+$")
    base_url: str
    api_key: SecretStr = Field(repr=False)
    region: str = ""
    min_chars: int = Field(default=1, ge=1)
    concurrency: int = Field(default=2, ge=1, le=16)

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        url: Final = urlsplit(self.base_url)
        valid_host: Final = url.scheme == "https" and url.hostname and "@" not in url.netloc
        invalid_char: Final = any(char.isspace() or char in "\\?#" for char in self.base_url)
        if not valid_host or invalid_char or not self.api_key.get_secret_value().strip():
            raise ValueError("invalid text_llm credentials or HTTPS URL")
        return self


TextEndpoint: TypeAlias = TextLLM | AttachmentVision


def _endpoint_options(raw: object, name: str) -> Mapping[str, object] | None:
    if raw is None:
        return None
    options: Final = {
        k: _resolve_env_ref(v) if isinstance(v, str) else v
        for k, v in TypeAdapter(dict[str, object]).validate_python(raw).items()
    }
    enabled: Final = options.get("enabled", False)
    if enabled is False or enabled in ("false", "0", ""):
        return None
    if enabled is not True and enabled not in ("true", "1"):
        raise ValueError(f"invalid {name}.enabled")
    return {key: value for key, value in options.items() if key != "enabled"}


def _raw_to_str_tuple(raw_val: object, env_name: str) -> tuple[str, ...]:
    if raw_val is not None and not isinstance(raw_val, Mapping):
        if isinstance(raw_val, str):
            return tuple(part.strip() for part in raw_val.split(",") if part.strip())
        if isinstance(raw_val, bytes):
            return ()
        return tuple(str(item).strip() for item in object_items(raw_val) if str(item).strip())
    env_val: Final = os.getenv(env_name, "")
    return tuple(part.strip() for part in env_val.split(",") if part.strip())


@dataclass(frozen=True, slots=True)
class LocalPresidioConfig:
    pii_replace_enable: str = ""
    pii_replace_metadata_key: str = "pii_replace"
    tool_restore_metadata_key: str = "pii_restore_tools"
    restore_id_metadata_key: str = "_presidio_restore_id"
    entities: tuple[str, ...] = DEFAULT_PII_ENTITIES
    detect_address: bool = True
    detect_cn_id: bool = True
    detect_de_id: bool = True
    detect_de_person: bool = True
    mixed_script_analysis: bool = True
    analyze_roles: frozenset[str] = DEFAULT_ANALYZE_ROLES
    apply_map_to_other_roles: bool = True
    doc_image_policy: str = "redact"
    non_text_policy: str | None = None
    min_extracted_chars: int = 10
    ocr_engine: str = "auto"
    ocr_langs: str = DEFAULT_OCR_LANGS
    image_max_bytes: int = 10 * 1024 * 1024
    image_font: str = ""
    attachment_vision: AttachmentVision | None = None
    text_llm: TextLLM | None = None
    qwen_text_enabled: bool = False
    qwen_text_min_chars: int = 1200
    ocr_cache_size: int = 32
    analysis_cache_size: int = 256
    restore_map_ttl_seconds: int = 300
    session_map_ttl_seconds: int = 86400
    session_map_max: int = 1000
    show_replacements: bool = False
    show_replacements_scope: str = "last"
    show_replacements_original: str = "full"
    notice_max_items: int = 20
    notice_lang: str = "auto"
    use_model_replacement: bool = False
    model_log_payload: bool = False
    replace_model_api_key: str = ""
    replace_model_base_url: str = ""
    replace_model_name: str = ""
    replace_model_timeout_seconds: float = 30.0
    replace_model_max_attempts: int = 2
    replace_model_max_items: int = 100
    replace_model_context_max: int = 100
    analyzer_config_path: str = ""
    remote_analyzer_url: str = ""
    remote_analyzer_api_key: str = ""
    remote_analyzer_timeout_seconds: float = 10.0
    remote_analyzer_deadline_seconds: float = DEFAULT_REMOTE_ANALYZER_DEADLINE_SECONDS
    remote_analyzer_concurrency: int = DEFAULT_REMOTE_ANALYZER_CONCURRENCY
    remote_analyzer_version: str = DEFAULT_REMOTE_ANALYZER_VERSION
    remote_analyzer_chunk_chars: int = DEFAULT_REMOTE_ANALYZER_CHUNK_CHARS
    remote_analyzer_max_retries: int = 0
    remote_analyzer_fallback_to_local: bool = False
    public_persons_path: str = ""
    extra_excluded_words: frozenset[str] = frozenset({"json", "openclaw"})
    extra_zh_address_excluded_words: frozenset[str] = frozenset()
    extra_zh_person_excluded_words: frozenset[str] = frozenset()
    scope_hash_key: bytes = _FALLBACK_PROCESS_SALT
    local_only: bool = False
    dual_check_enabled: bool = True
    min_confidence_threshold: float = 0.70
    semantic_classifier_mode: str = "local"
    semantic_classifier_url: str = ""
    semantic_classifier_api_key: str = ""
    semantic_classifier_model: str = ""
    semantic_classifier_timeout_seconds: float = 5.0
    retain_business_payload_in_logs: bool = False
    default_no_retention: bool = False
    audit_fail_closed: bool = True
    allowed_recipients: tuple[str, ...] = ()
    allowed_regions: tuple[str, ...] = ()
    disallowed_entity_types: tuple[str, ...] = ()
    allowed_raw_entities: tuple[str, ...] = ()
    policy_version: str = "v1-default"
    tenant_policy_json: str = ""
    allow_ui_restore: bool = True
    allow_tool_restore: bool = True
    min_aggregation_group_size: int = 2
    pdf_output_mode: str = "text"
    pdf_max_pages: int = 32
    pdf_max_bytes: int = 20 * 1024 * 1024
    pdf_min_ocr_chars: int = 4
    pdf_min_ocr_confidence: float = 0.70
    admitted_modalities: tuple[str, ...] = ("text", "image", "pdf")

    def fingerprint(self) -> str:
        flags: Final = (
            self.detect_address,
            self.detect_cn_id,
            self.detect_de_id,
            self.detect_de_person,
            self.mixed_script_analysis,
            bool(self.remote_analyzer_url),
        )
        bits: Final = "".join("1" if flag else "0" for flag in flags)
        return f"{'|'.join(self.entities)}#{bits}#{self.remote_analyzer_version}"

    @classmethod
    def from_env(cls, overrides: Mapping[str, object] | None = None) -> LocalPresidioConfig:
        params: Final[Mapping[str, object]] = overrides or {}
        vision: Final = _endpoint_options(params.get("attachment_vision"), "attachment_vision")
        text_llm: Final = _endpoint_options(params.get("text_llm"), "text_llm")

        def pick_bool(key: str, env_name: str, default: bool) -> bool:
            raw_val: Final = params.get(key)
            if isinstance(raw_val, bool):
                return raw_val
            return _env_bool(env_name, default)

        qwen_enabled: Final = pick_bool("qwen_text_enabled", "PII_QWEN_TEXT_ENABLED", False)
        if text_llm is not None and qwen_enabled:
            raise ValueError("enable only one of text_llm and qwen_text_enabled")

        def pick_int(key: str, env_name: str, default: int, minimum: int | None = None) -> int:
            raw_val: Final = params.get(key)
            if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                return max(minimum, raw_val) if minimum is not None else raw_val
            return _env_int(env_name, default, minimum)

        def pick_str(key: str, env_name: str, default: str) -> str:
            raw_val: Final = params.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                return _resolve_env_ref(raw_val)
            env_val: Final = os.getenv(env_name)
            return env_val.strip() if env_val is not None else default

        raw_entities: Final = params.get("entities")
        entities: Final = (
            tuple(str(item) for item in object_items(raw_entities))
            if raw_entities is not None and not isinstance(raw_entities, (str, bytes, Mapping))
            else DEFAULT_PII_ENTITIES
        )

        raw_roles: Final = params.get("analyze_roles")
        analyze_roles: Final = (
            frozenset(str(item).strip().lower() for item in object_items(raw_roles) if str(item).strip())
            if raw_roles is not None and not isinstance(raw_roles, (str, bytes, Mapping))
            else _parse_csv_words(os.getenv("PII_ANALYZE_ROLES", ",".join(DEFAULT_ANALYZE_ROLES)), lower=True)
        )

        doc_policy_arg: Final = params.get("doc_image_policy")
        doc_image_policy: Final = (
            _parse_policy(
                doc_policy_arg if isinstance(doc_policy_arg, str) else os.getenv("PII_DOC_IMAGE_POLICY"),
                "redact",
            )
            or "redact"
        )
        non_text_arg: Final = params.get("non_text_policy")
        non_text_policy: Final = _parse_policy(
            non_text_arg if isinstance(non_text_arg, str) else os.getenv("PII_NON_TEXT_POLICY"),
            None,
        )

        enable_override: Final = params.get("pii_replace_enable")
        enable_mode: Final = _normalize_enable_mode(
            enable_override if isinstance(enable_override, (bool, str)) else None
        )

        timeout_arg: Final = params.get("replace_model_timeout_seconds")
        timeout_seconds: Final = (
            max(1.0, float(timeout_arg))
            if isinstance(timeout_arg, (int, float)) and not isinstance(timeout_arg, bool)
            else _env_float("REPLACE_MODEL_TIMEOUT_SECONDS", 30.0, 1.0)
        )

        remote_timeout_arg: Final = params.get("remote_analyzer_timeout_seconds")
        remote_timeout_seconds: Final = (
            max(0.5, float(remote_timeout_arg))
            if isinstance(remote_timeout_arg, (int, float)) and not isinstance(remote_timeout_arg, bool)
            else _env_float("PII_REMOTE_ANALYZER_TIMEOUT_SECONDS", 10.0, 0.5)
        )

        remote_key_fallback: Final = (os.getenv("PRESIDIO_API_KEY") or "").strip()

        hmac_arg: Final = params.get("surrogate_hmac_key")
        scope_hash_key: Final = _resolve_scope_hash_key(hmac_arg if isinstance(hmac_arg, str) else None)

        def pick_float(key: str, env_name: str, default: float, minimum: float) -> float:
            raw_val: Final = params.get(key)
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                return max(minimum, float(raw_val))
            return _env_float(env_name, default, minimum)

        def pick_str_tuple(key: str, env_name: str, *, lower: bool = False, upper: bool = False) -> tuple[str, ...]:
            items: Final = _raw_to_str_tuple(params.get(key), env_name)
            if lower:
                return tuple(item.lower() for item in items)
            if upper:
                return tuple(item.upper() for item in items)
            return items

        min_conf_raw: Final = pick_float("min_confidence_threshold", "PII_MIN_CONFIDENCE_THRESHOLD", 0.70, 0.0)
        min_confidence_threshold: Final = min(1.0, min_conf_raw)
        semantic_mode: Final = pick_str("semantic_classifier_mode", "PII_SEMANTIC_CLASSIFIER_MODE", "local").lower()
        semantic_timeout: Final = pick_float(
            "semantic_classifier_timeout_seconds",
            "PII_SEMANTIC_CLASSIFIER_TIMEOUT_SECONDS",
            5.0,
            0.2,
        )
        pdf_ocr_conf_raw: Final = pick_float("pdf_min_ocr_confidence", "PII_PDF_MIN_OCR_CONFIDENCE", 0.70, 0.0)
        pdf_min_ocr_confidence: Final = min(1.0, pdf_ocr_conf_raw)
        raw_pdf_mode: Final = pick_str("pdf_output_mode", "PII_PDF_OUTPUT_MODE", "text").lower()
        pdf_output_mode: Final = raw_pdf_mode if raw_pdf_mode in {"text", "flattened_pdf"} else "text"
        raw_modalities: Final = pick_str_tuple("admitted_modalities", "PII_ADMITTED_MODALITIES", lower=True)
        admitted_modalities: Final = raw_modalities or ("text", "image", "pdf")

        return cls(
            pii_replace_enable=enable_mode,
            pii_replace_metadata_key=pick_str("pii_replace_metadata_key", "PII_REPLACE_METADATA_KEY", "pii_replace"),
            tool_restore_metadata_key=pick_str(
                "tool_restore_metadata_key", "PII_TOOL_RESTORE_METADATA_KEY", "pii_restore_tools"
            ),
            entities=entities,
            detect_address=pick_bool("detect_address", "PII_DETECT_ADDRESS", True),
            detect_cn_id=pick_bool("detect_cn_id", "PII_DETECT_CN_ID", True),
            detect_de_id=pick_bool("detect_de_id", "PII_DETECT_DE_ID", True),
            detect_de_person=pick_bool("detect_de_person", "PII_DETECT_DE_PERSON", True),
            mixed_script_analysis=pick_bool("mixed_script_analysis", "PII_MIXED_SCRIPT_ANALYSIS", True),
            analyze_roles=analyze_roles,
            apply_map_to_other_roles=pick_bool("apply_map_to_other_roles", "PII_APPLY_MAP_TO_OTHER_ROLES", True),
            doc_image_policy=doc_image_policy,
            non_text_policy=non_text_policy,
            min_extracted_chars=pick_int("min_extracted_chars", "PII_MIN_EXTRACTED_CHARS", 10, 0),
            ocr_engine=pick_str("ocr_engine", "PII_OCR_ENGINE", "auto").lower(),
            ocr_langs=pick_str("ocr_langs", "PII_OCR_LANGS", DEFAULT_OCR_LANGS),
            image_max_bytes=pick_int("image_max_bytes", "PII_IMAGE_MAX_BYTES", 10 * 1024 * 1024, 1),
            attachment_vision=AttachmentVision.model_validate(vision) if vision is not None else None,
            text_llm=TextLLM.model_validate(text_llm) if text_llm is not None else None,
            qwen_text_enabled=qwen_enabled,
            qwen_text_min_chars=pick_int("qwen_text_min_chars", "PII_QWEN_TEXT_MIN_CHARS", 1200, 1),
            image_font=pick_str("image_font", "PII_IMAGE_FONT", ""),
            ocr_cache_size=pick_int("ocr_cache_size", "PII_OCR_CACHE_SIZE", 32, 1),
            analysis_cache_size=pick_int("analysis_cache_size", "PII_ANALYSIS_CACHE_SIZE", 256, 1),
            restore_map_ttl_seconds=pick_int("restore_map_ttl_seconds", "PII_RESTORE_MAP_TTL_SECONDS", 300),
            session_map_ttl_seconds=pick_int("session_map_ttl_seconds", "PII_SESSION_MAP_TTL_SECONDS", 86400),
            session_map_max=pick_int("session_map_max", "PII_SESSION_MAP_MAX", 1000),
            show_replacements=pick_bool("show_replacements", "PII_SHOW_REPLACEMENTS", False),
            show_replacements_scope=pick_str("show_replacements_scope", "PII_SHOW_REPLACEMENTS_SCOPE", "last").lower(),
            show_replacements_original=pick_str(
                "show_replacements_original", "PII_SHOW_REPLACEMENTS_ORIGINAL", "full"
            ).lower(),
            notice_max_items=pick_int("notice_max_items", "PII_NOTICE_MAX_ITEMS", 20, 1),
            notice_lang=pick_str("notice_lang", "PII_NOTICE_LANG", "auto").lower(),
            use_model_replacement=pick_bool("use_model_replacement", "PII_REPLACE_USE_MODEL", False),
            model_log_payload=pick_bool("model_log_payload", "PII_REPLACE_MODEL_LOG_PAYLOAD", False),
            replace_model_api_key=pick_str("replace_model_api_key", "OPENAI_API_KEY", ""),
            replace_model_base_url=pick_str("replace_model_base_url", "OPENAI_BASE_URL", ""),
            replace_model_name=pick_str("replace_model_name", "OPENAI_DEFAULT_MODEL", ""),
            replace_model_timeout_seconds=timeout_seconds,
            replace_model_max_attempts=pick_int("replace_model_max_attempts", "REPLACE_MODEL_MAX_ATTEMPTS", 2, 1),
            replace_model_max_items=pick_int("replace_model_max_items", "REPLACE_MODEL_MAX_ITEMS", 100, 1),
            replace_model_context_max=pick_int("replace_model_context_max", "REPLACE_MODEL_CONTEXT_MAX", 100, 0),
            analyzer_config_path=pick_str("analyzer_config_path", "PII_ANALYZER_CONFIG_PATH", ""),
            remote_analyzer_url=pick_str("remote_analyzer_url", "PII_REMOTE_ANALYZER_URL", ""),
            remote_analyzer_api_key=pick_str(
                "remote_analyzer_api_key", "PII_REMOTE_ANALYZER_API_KEY", remote_key_fallback
            ),
            remote_analyzer_timeout_seconds=remote_timeout_seconds,
            remote_analyzer_deadline_seconds=pick_float(
                "remote_analyzer_deadline_seconds",
                "PII_REMOTE_ANALYZER_DEADLINE_SECONDS",
                DEFAULT_REMOTE_ANALYZER_DEADLINE_SECONDS,
                0.1,
            ),
            remote_analyzer_concurrency=pick_int(
                "remote_analyzer_concurrency",
                "PII_REMOTE_ANALYZER_CONCURRENCY",
                DEFAULT_REMOTE_ANALYZER_CONCURRENCY,
                1,
            ),
            remote_analyzer_version=pick_str(
                "remote_analyzer_version", "PII_REMOTE_ANALYZER_VERSION", DEFAULT_REMOTE_ANALYZER_VERSION
            )
            or DEFAULT_REMOTE_ANALYZER_VERSION,
            remote_analyzer_chunk_chars=pick_int(
                "remote_analyzer_chunk_chars",
                "PII_REMOTE_ANALYZER_CHUNK_CHARS",
                DEFAULT_REMOTE_ANALYZER_CHUNK_CHARS,
                256,
            ),
            remote_analyzer_max_retries=pick_int(
                "remote_analyzer_max_retries",
                "PII_REMOTE_ANALYZER_MAX_RETRIES",
                0,
                0,
            ),
            remote_analyzer_fallback_to_local=pick_bool(
                "remote_analyzer_fallback_to_local",
                "PII_REMOTE_ANALYZER_FALLBACK_TO_LOCAL",
                False,
            ),
            public_persons_path=pick_str("public_persons_path", "PII_PUBLIC_PERSONS_PATH", ""),
            extra_excluded_words=_parse_csv_words(os.getenv("PII_EXCLUDED_WORDS", "JSON,OpenClaw"), lower=True),
            extra_zh_address_excluded_words=_parse_csv_words(os.getenv("PII_ZH_ADDRESS_EXCLUDED_WORDS", "")),
            extra_zh_person_excluded_words=_parse_csv_words(os.getenv("PII_ZH_PERSON_EXCLUDED_WORDS", "")),
            scope_hash_key=scope_hash_key,
            local_only=pick_bool("local_only", "PII_LOCAL_ONLY", False),
            dual_check_enabled=pick_bool("dual_check_enabled", "PII_DUAL_CHECK_ENABLED", True),
            min_confidence_threshold=min_confidence_threshold,
            semantic_classifier_mode=semantic_mode or "local",
            semantic_classifier_url=pick_str("semantic_classifier_url", "PII_SEMANTIC_CLASSIFIER_URL", ""),
            semantic_classifier_api_key=pick_str("semantic_classifier_api_key", "PII_SEMANTIC_CLASSIFIER_API_KEY", ""),
            semantic_classifier_model=pick_str("semantic_classifier_model", "PII_SEMANTIC_CLASSIFIER_MODEL", ""),
            semantic_classifier_timeout_seconds=semantic_timeout,
            retain_business_payload_in_logs=pick_bool(
                "retain_business_payload_in_logs", "PII_RETAIN_BUSINESS_PAYLOAD_IN_LOGS", False
            ),
            default_no_retention=pick_bool("default_no_retention", "PII_DEFAULT_NO_RETENTION", False),
            audit_fail_closed=pick_bool("audit_fail_closed", "PII_AUDIT_FAIL_CLOSED", True),
            allowed_recipients=pick_str_tuple("allowed_recipients", "PII_ALLOWED_RECIPIENTS", lower=True),
            allowed_regions=pick_str_tuple("allowed_regions", "PII_ALLOWED_REGIONS", lower=True),
            disallowed_entity_types=pick_str_tuple(
                "disallowed_entity_types", "PII_DISALLOWED_ENTITY_TYPES", upper=True
            ),
            allowed_raw_entities=pick_str_tuple("allowed_raw_entities", "PII_ALLOWED_RAW_ENTITIES", upper=True),
            policy_version=pick_str("policy_version", "PII_POLICY_VERSION", "v1-default"),
            tenant_policy_json=pick_str("tenant_policy_json", "PII_TENANT_POLICY_JSON", ""),
            allow_ui_restore=pick_bool("allow_ui_restore", "PII_ALLOW_UI_RESTORE", True),
            allow_tool_restore=pick_bool("allow_tool_restore", "PII_ALLOW_TOOL_RESTORE", True),
            min_aggregation_group_size=pick_int("min_aggregation_group_size", "PII_MIN_AGGREGATION_GROUP_SIZE", 2, 1),
            pdf_output_mode=pdf_output_mode,
            pdf_max_pages=pick_int("pdf_max_pages", "PII_PDF_MAX_PAGES", 32, 1),
            pdf_max_bytes=pick_int("pdf_max_bytes", "PII_PDF_MAX_BYTES", 20 * 1024 * 1024, 1024),
            pdf_min_ocr_chars=pick_int("pdf_min_ocr_chars", "PII_PDF_MIN_OCR_CHARS", 4, 0),
            pdf_min_ocr_confidence=pdf_min_ocr_confidence,
            admitted_modalities=admitted_modalities,
        )

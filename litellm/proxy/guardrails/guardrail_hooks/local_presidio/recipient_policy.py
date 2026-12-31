from __future__ import annotations

import threading
from collections import deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import object_items
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from .config import LocalPresidioConfig
from .dual_check import is_loopback_url
from .models import AuditSinkProtocol, GuardrailAuditRecord


@dataclass(frozen=True, slots=True)
class RequestPrivacyConstraints:
    local_only: bool = False
    no_retention: bool = False
    allowed_recipients: frozenset[str] = frozenset()
    allowed_regions: frozenset[str] = frozenset()
    disallowed_entity_types: frozenset[str] = frozenset()
    allowed_raw_entities: frozenset[str] = frozenset()
    require_authorization: bool = False

    def has_recipient_constraints(self) -> bool:
        return bool(
            self.local_only
            or self.no_retention
            or self.allowed_recipients
            or self.allowed_regions
            or self.disallowed_entity_types
            or self.require_authorization
        )


def _extra_mapping(obj: object) -> Mapping[str, object] | None:
    direct: Final = as_str_mapping(obj)
    if direct is not None:
        return direct
    model_extra: Final = getattr(obj, "model_extra", None)
    extra_map: Final = as_str_mapping(model_extra)
    dumped: Final[dict[str, object]] = {}  # mutable-ok: merges model fields and extras for policy inspection
    if extra_map is not None:
        dumped.update(extra_map)
    for attr_name in (
        "id",
        "model",
        "api_base",
        "custom_llm_provider",
        "aws_region_name",
        "vertex_location",
        "recipient_id",
        "region",
        "privacy_authorized",
        "no_retention",
        "retention_policy",
        "is_local",
        "zdr",
        "provider",
        "allowed_raw_entities",
        "disallowed_entity_types",
    ):
        val = getattr(obj, attr_name, None)
        if val is not None:
            dumped.setdefault(attr_name, val)
    return dumped or None


def _pick_flag(key: str, mappings: Sequence[Mapping[str, object] | None], default: bool | None = None) -> bool | None:
    for m in mappings:
        if m is None or key not in m:
            continue
        raw = m.get(key)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
    return default


def _pick_str_set(
    key: str,
    mappings: Sequence[Mapping[str, object] | None],
    fallback: tuple[str, ...],
    *,
    lower: bool = False,
    upper: bool = False,
) -> frozenset[str]:
    for m in mappings:
        if m is None or key not in m or m.get(key) is None:
            continue
        raw = m.get(key)
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
        else:
            parts = [str(p).strip() for p in object_items(raw) if str(p).strip()]
        if lower:
            return frozenset(p.lower() for p in parts)
        if upper:
            return frozenset(p.upper() for p in parts)
        return frozenset(parts)
    if lower:
        return frozenset(p.lower() for p in fallback)
    if upper:
        return frozenset(p.upper() for p in fallback)
    return frozenset(fallback)


def extract_privacy_constraints(
    data: Mapping[str, object] | None,
    config: LocalPresidioConfig,
) -> RequestPrivacyConstraints:
    if data is None:
        return RequestPrivacyConstraints(
            local_only=config.local_only,
            no_retention=config.default_no_retention,
            allowed_recipients=frozenset(config.allowed_recipients),
            allowed_regions=frozenset(config.allowed_regions),
            disallowed_entity_types=frozenset(config.disallowed_entity_types),
            allowed_raw_entities=frozenset(config.allowed_raw_entities),
        )
    meta: Final = as_str_mapping(data.get("metadata"))
    req_meta: Final = as_str_mapping(meta.get("requester_metadata")) if meta is not None else None
    meta_policy: Final = as_str_mapping(meta.get("privacy_policy")) if meta is not None else None
    top_policy: Final = as_str_mapping(data.get("privacy_policy"))
    sources: Final = (meta_policy, top_policy, meta, req_meta, data)

    local_only: Final = config.local_only or any(_pick_flag("local_only", (source,)) for source in sources)
    no_retention: Final = config.default_no_retention or any(_infer_no_retention((source,)) for source in sources)
    explicit_auth: Final = bool(_pick_flag("require_privacy_authorization", sources, False))
    allowed_recipients: Final = _pick_str_set("allowed_recipients", sources, config.allowed_recipients, lower=True)
    allowed_regions: Final = _pick_str_set("allowed_regions", sources, config.allowed_regions, lower=True)
    disallowed_entities: Final = _pick_str_set(
        "disallowed_entity_types", sources, config.disallowed_entity_types, upper=True
    )
    allowed_raw: Final = _pick_str_set("allowed_raw_entities", sources, config.allowed_raw_entities, upper=True)
    return RequestPrivacyConstraints(
        local_only=local_only,
        no_retention=no_retention,
        allowed_recipients=allowed_recipients,
        allowed_regions=allowed_regions,
        disallowed_entity_types=disallowed_entities,
        allowed_raw_entities=allowed_raw,
        require_authorization=explicit_auth,
    )


def _infer_recipient_id(sources: Sequence[Mapping[str, object] | None]) -> str:
    for m in sources:
        if m is None:
            continue
        rec = m.get("recipient_id") or m.get("recipient")
        if isinstance(rec, str) and rec.strip():
            return rec.strip().lower()
    for m in sources:
        if m is None:
            continue
        provider = m.get("custom_llm_provider")
        if isinstance(provider, str) and provider.strip():
            return provider.strip().lower()
        model = m.get("model")
        if isinstance(model, str) and "/" in model:
            return model.split("/", 1)[0].strip().lower()
        if isinstance(model, str) and model.strip():
            return model.strip().lower()
    return ""


def _infer_region(sources: Sequence[Mapping[str, object] | None]) -> str:
    for key in ("region", "aws_region_name", "vertex_location", "location"):
        for m in sources:
            if m is None:
                continue
            val = m.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return ""


def _infer_no_retention(sources: Sequence[Mapping[str, object] | None]) -> bool:
    explicit: Final = _pick_flag("no_retention", sources, None)
    if explicit is not None:
        return explicit
    for m in sources:
        if m is None:
            continue
        policy = m.get("retention_policy")
        if isinstance(policy, str) and policy.strip().lower() == "no_retention":
            return True
    return False


def _infer_is_local(sources: Sequence[Mapping[str, object] | None]) -> bool:
    explicit: Final = _pick_flag("is_local", sources, None)
    if explicit is not None:
        return explicit
    for m in sources:
        if m is None:
            continue
        api_base = m.get("api_base")
        if isinstance(api_base, str) and is_loopback_url(api_base):
            return True
        custom_provider = m.get("custom_llm_provider")
        if isinstance(custom_provider, str) and custom_provider.strip().lower() in {"ollama", "vllm", "local"}:
            return False
    return False


@dataclass(frozen=True, slots=True)
class DeploymentRecipientProfile:
    deployment_id: str
    recipient_id: str
    region: str
    privacy_authorized: bool | None
    no_retention: bool
    is_local: bool
    allowed_raw_entities: frozenset[str]
    disallowed_entity_types: frozenset[str]

    @classmethod
    def from_deployment_or_kwargs(cls, source: Mapping[str, object]) -> DeploymentRecipientProfile:
        litellm_params: Final = _extra_mapping(source.get("litellm_params"))
        model_info: Final = _extra_mapping(source.get("model_info"))
        metadata: Final = as_str_mapping(source.get("metadata"))
        meta_model_info: Final = _extra_mapping(metadata.get("model_info")) if metadata is not None else None
        litellm_meta: Final = as_str_mapping(source.get("litellm_metadata"))

        sources: Final = (model_info, meta_model_info, litellm_params, litellm_meta, source)
        found_id: Final = next(
            (
                str(cand["id"]).strip()
                for cand in (model_info, meta_model_info, litellm_meta, source)
                if cand is not None and isinstance(cand.get("id"), str) and str(cand.get("id")).strip()
            ),
            "",
        )
        raw_id: Final = (
            found_id
            if found_id
            else (
                str(metadata["deployment_id"]).strip()
                if metadata is not None and isinstance(metadata.get("deployment_id"), str)
                else ""
            )
        )

        recipient_id: Final = _infer_recipient_id(sources)
        region: Final = _infer_region(sources)
        privacy_authorized: Final = _pick_flag("privacy_authorized", sources, None)
        no_retention: Final = _infer_no_retention(sources)
        is_local: Final = _infer_is_local(sources)
        allowed_raw: Final = _pick_str_set("allowed_raw_entities", sources, (), upper=True)
        disallowed: Final = _pick_str_set("disallowed_entity_types", sources, (), upper=True)
        return cls(
            deployment_id=raw_id,
            recipient_id=recipient_id,
            region=region,
            privacy_authorized=privacy_authorized,
            no_retention=no_retention,
            is_local=is_local,
            allowed_raw_entities=allowed_raw,
            disallowed_entity_types=disallowed,
        )


def evaluate_recipient_compliance(
    profile: DeploymentRecipientProfile,
    constraints: RequestPrivacyConstraints,
    detected_entity_types: AbstractSet[str],
) -> str | None:
    if profile.privacy_authorized is False:
        return f"Deployment '{profile.recipient_id or 'unknown'}' has privacy_authorized=False"
    if constraints.require_authorization and profile.privacy_authorized is not True:
        return f"Deployment '{profile.recipient_id or 'unknown'}' lacks required privacy_authorized=True"
    if constraints.local_only and not profile.is_local:
        return f"Deployment '{profile.recipient_id or 'unknown'}' is not local in LocalOnly mode"
    if constraints.allowed_recipients and profile.recipient_id not in constraints.allowed_recipients:
        return f"Recipient '{profile.recipient_id or 'unknown'}' is not in allowed_recipients"
    if constraints.allowed_regions and profile.region not in constraints.allowed_regions:
        return f"Region '{profile.region or 'unknown'}' is not in allowed_regions"
    if constraints.no_retention and not profile.no_retention:
        return f"Deployment '{profile.recipient_id or 'unknown'}' lacks explicit no_retention guarantee"
    disallowed_hits: Final = frozenset(detected_entity_types) & (
        constraints.disallowed_entity_types | profile.disallowed_entity_types
    )
    if disallowed_hits:
        joined: Final = ",".join(sorted(disallowed_hits))
        return f"Entity types [{joined}] prohibited for deployment '{profile.recipient_id or 'unknown'}'"
    return None


class DefaultMetadataAuditSink(AuditSinkProtocol):
    def __init__(self, max_records: int = 256) -> None:
        self._lock: Final = threading.Lock()
        self._records: Final[deque[GuardrailAuditRecord]] = deque(  # mutable-ok: bounded metadata-only ring buffer
            maxlen=max_records
        )

    async def write_pre_call_audit(self, record: GuardrailAuditRecord) -> None:
        with self._lock:
            self._records.append(record)
        verbose_proxy_logger.info(
            "[LocalPresidio Audit] request_id=%s | protocol=%s | version=%s | recipient=%s | region=%s | "
            "no_retention=%s | local_only=%s | rule_spans=%d | semantic_spans=%d | decision=%s | code=%s",
            record.request_id,
            record.protocol,
            record.payload_version,
            record.recipient_id or "unspecified",
            record.region or "unspecified",
            record.no_retention,
            record.local_only,
            record.rule_span_count,
            record.semantic_span_count,
            record.decision,
            record.blocked_code or "none",
        )

    def snapshot_records(self) -> tuple[GuardrailAuditRecord, ...]:
        with self._lock:
            return tuple(self._records)

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .support_matrix import raise_stage_a_http_error

_ALLOWED_REASONING_EFFORTS: Final[frozenset[str]] = frozenset({"none", "minimal", "low", "medium", "high"})
_ALLOWED_THINKING_TYPES: Final[frozenset[str]] = frozenset({"enabled", "disabled"})
_ALLOWED_RESPONSES_REASONING_KEYS: Final[frozenset[str]] = frozenset(
    {"effort", "summary", "generate_summary", "budget_tokens", "max_tokens", "enabled"}
)
_ALLOWED_SUMMARY_MODES: Final[frozenset[str]] = frozenset({"auto", "concise", "detailed"})
_DEFAULT_DEV_SEED: Final[bytes] = b"litellm-stage-a-local-reasoning-provenance-seed"


@dataclass(frozen=True, slots=True)
class _ReasoningArtifact:
    ciphertext: object
    inline_provenance: str | None


@dataclass(frozen=True, slots=True)
class _TargetRouteContext:
    provider: str
    boundary: str
    recipient_id: str
    recipient_rejected: bool


def reasoning_hmac_key(general_settings: Mapping[str, object] | None = None) -> bytes:
    env_key: Final = os.getenv("LITELLM_REASONING_HMAC_KEY")
    if env_key:
        return env_key.encode("utf-8")
    if general_settings is not None:
        cfg_key: Final = general_settings.get("reasoning_hmac_key")
        if isinstance(cfg_key, str) and cfg_key:
            return cfg_key.encode("utf-8")
    master_key: Final = os.getenv("LITELLM_MASTER_KEY")
    if master_key:
        return master_key.encode("utf-8")
    return hashlib.sha256(_DEFAULT_DEV_SEED).digest()


def reasoning_ciphertext_sha256(ciphertext: str) -> str:
    return hashlib.sha256(ciphertext.encode("utf-8")).hexdigest()


def sign_reasoning_token(
    *,
    ciphertext: str,
    provider: str,
    boundary: str = "",
    scope: str = "",
    secret_key: bytes,
) -> str:
    norm_provider: Final = provider.strip().lower() or "unknown"
    norm_boundary: Final = boundary.strip().lower() or "default"
    norm_scope: Final = scope.strip().lower() or "global"
    digest: Final = reasoning_ciphertext_sha256(ciphertext)
    message: Final = f"v1|{norm_provider}|{norm_boundary}|{norm_scope}|{digest}".encode()
    mac: Final = hmac.new(secret_key, message, hashlib.sha256).hexdigest()
    return f"v1.{norm_provider}.{norm_boundary}.{digest}.{mac}"


def _parse_provenance_token(token: str) -> tuple[str, str, str, str] | None:
    parts: Final = token.split(".")
    if len(parts) != 5 or parts[0] != "v1":
        return None
    return parts[1], parts[2], parts[3], parts[4]


def _sign_artifacts_from_blocks(
    blocks: Sequence[object],
    *,
    provider: str,
    boundary: str,
    scope: str,
    secret_key: bytes,
) -> dict[str, str]:  # mutable-ok: builds sha->provenance token dict
    out: Final[dict[str, str]] = {}  # mutable-ok: collects sha->provenance token pairs
    for raw_blk in blocks:
        blk = as_str_mapping(raw_blk)
        if blk is None:
            continue
        btype = blk.get("type")
        val: object = None
        if btype == "reasoning" or "encrypted_content" in blk:
            val = blk.get("encrypted_content")
        elif btype == "thinking":
            val = blk.get("signature")
        elif btype == "redacted_thinking":
            val = blk.get("data")
        if isinstance(val, str) and val.strip():
            out[reasoning_ciphertext_sha256(val)] = sign_reasoning_token(
                ciphertext=val,
                provider=provider,
                boundary=boundary,
                scope=scope,
                secret_key=secret_key,
            )
    return out


def _extract_response_output_blocks(response: object) -> tuple[object, ...]:
    blocks: Final[list[object]] = []  # mutable-ok: gathers response output/message items
    resp_map: Final = as_str_mapping(response)
    output_raw: Final = resp_map.get("output") if resp_map is not None else getattr(response, "output", None)
    for item in as_object_list(output_raw) or ():
        blocks.append(item)
        item_map = as_str_mapping(item)
        content_raw = item_map.get("content") if item_map is not None else getattr(item, "content", None)
        blocks.extend(as_object_list(content_raw) or ())

    choices_raw: Final = resp_map.get("choices") if resp_map is not None else getattr(response, "choices", None)
    for choice in as_object_list(choices_raw) or ():
        c_map = as_str_mapping(choice)
        msg_obj = c_map.get("message") if c_map is not None else getattr(choice, "message", None)
        msg_map = as_str_mapping(msg_obj)
        tb = msg_map.get("thinking_blocks") if msg_map is not None else getattr(msg_obj, "thinking_blocks", None)
        blocks.extend(as_object_list(tb) or ())
        ri = msg_map.get("reasoning_items") if msg_map is not None else getattr(msg_obj, "reasoning_items", None)
        blocks.extend(as_object_list(ri) or ())
    return tuple(blocks)


def attach_reasoning_provenance_to_response(
    response: object,
    *,
    provider: str,
    boundary: str = "",
    scope: str = "",
    secret_key: bytes,
) -> None:
    blocks: Final = _extract_response_output_blocks(response)
    if not blocks:
        return
    prov_map: Final = _sign_artifacts_from_blocks(
        blocks,
        provider=provider,
        boundary=boundary,
        scope=scope,
        secret_key=secret_key,
    )
    if not prov_map:
        return
    if is_str_keyed_dict(response):
        response["reasoning_provenance"] = prov_map  # rebind-ok: attaches provenance metadata
        return
    extra: Final = getattr(response, "model_extra", None)
    if is_str_keyed_dict(extra):
        extra["reasoning_provenance"] = prov_map


def _validate_positive_int(val: object, *, param: str) -> None:
    if not isinstance(val, int) or isinstance(val, bool) or val < 1:
        raise_stage_a_http_error(
            code="invalid_reasoning_parameter",
            message=f"Parameter '{param}' must be a positive integer",
            param=param,
        )


def validate_stage_a_reasoning_params(*, route_type: str, data: Mapping[str, object]) -> None:
    if route_type == "acompletion":
        effort: Final = data.get("reasoning_effort")
        if effort is not None and (not isinstance(effort, str) or effort not in _ALLOWED_REASONING_EFFORTS):
            raise_stage_a_http_error(
                code="invalid_reasoning_parameter",
                message=f"Unsupported reasoning_effort '{effort}'",
                param="reasoning_effort",
            )
        thinking: Final = data.get("thinking")
        if thinking is not None:
            t_map: Final = as_str_mapping(thinking)
            if t_map is None or t_map.get("type") not in _ALLOWED_THINKING_TYPES:
                raise_stage_a_http_error(
                    code="invalid_reasoning_parameter",
                    message="Parameter 'thinking' must define type as 'enabled' or 'disabled'",
                    param="thinking",
                )
            if t_map.get("type") == "enabled" and t_map.get("budget_tokens") is not None:
                _validate_positive_int(t_map.get("budget_tokens"), param="thinking.budget_tokens")
        return

    reasoning: Final = data.get("reasoning")
    if reasoning is None:
        return
    r_map: Final = as_str_mapping(reasoning)
    if r_map is None:
        raise_stage_a_http_error(
            code="invalid_reasoning_parameter",
            message="Parameter 'reasoning' must be a JSON object",
            param="reasoning",
        )
    unknown_keys: Final = tuple(sorted(k for k in r_map if k not in _ALLOWED_RESPONSES_REASONING_KEYS))
    if unknown_keys:
        raise_stage_a_http_error(
            code="invalid_reasoning_parameter",
            message=f"Unsupported reasoning option '{unknown_keys[0]}'",
            param=f"reasoning.{unknown_keys[0]}",
        )
    r_effort: Final = r_map.get("effort")
    if r_effort is not None and (not isinstance(r_effort, str) or r_effort not in _ALLOWED_REASONING_EFFORTS):
        raise_stage_a_http_error(
            code="invalid_reasoning_parameter",
            message=f"Unsupported reasoning.effort '{r_effort}'",
            param="reasoning.effort",
        )
    for sum_key in ("summary", "generate_summary"):
        s_val = r_map.get(sum_key)
        if s_val is not None and (not isinstance(s_val, str) or s_val not in _ALLOWED_SUMMARY_MODES):
            raise_stage_a_http_error(
                code="invalid_reasoning_parameter",
                message=f"Unsupported reasoning.{sum_key} '{s_val}'",
                param=f"reasoning.{sum_key}",
            )
    for budget_key in ("budget_tokens", "max_tokens"):
        b_val = r_map.get(budget_key)
        if b_val is not None:
            _validate_positive_int(b_val, param=f"reasoning.{budget_key}")


def _infer_provider_from_model_name(model_name: str) -> str:
    lowered: Final = model_name.strip().lower()
    if "/" in lowered:
        return lowered.split("/", 1)[0]
    if lowered.startswith(("claude-", "anthropic")):
        return "anthropic"
    if lowered.startswith(("gemini", "models/gemini")):
        return "gemini"
    if lowered.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return "openai"
    return "unknown"


def resolve_target_provider_and_boundary(
    data: Mapping[str, object],
    llm_router: object = None,
) -> _TargetRouteContext:
    meta: Final = as_str_mapping(data.get("metadata")) or {}
    recipient_id: Final = str(meta.get("recipient") or meta.get("target_endpoint") or "").strip().lower()
    boundary = str(meta.get("encrypted_content_boundary") or "").strip().lower()  # rebind-ok: refined below
    forbidden_raw: Final = as_object_list(meta.get("forbidden_recipients")) or ()
    forbidden: Final = frozenset(str(x).strip().lower() for x in forbidden_raw if isinstance(x, str))
    rejected: Final = (bool(recipient_id) and recipient_id in forbidden) or meta.get("privacy_authorized") is False

    provider = str(meta.get("target_provider") or "").strip().lower()  # rebind-ok: resolved from router or model
    model_name: Final = str(data.get("model") or "").strip()
    if llm_router is not None and model_name:
        deployments_fn: Final = getattr(llm_router, "get_model_list", None) or getattr(llm_router, "model_list", None)
        dep_seq: Final[object] = deployments_fn() if callable(deployments_fn) else deployments_fn
        for dep in object_items(dep_seq):
            dep_map = as_str_mapping(dep)
            if dep_map is None or dep_map.get("model_name") != model_name:
                continue
            lp = as_str_mapping(dep_map.get("litellm_params")) or {}
            if not provider:
                provider = str(lp.get("custom_llm_provider") or "").strip().lower()
                if not provider and isinstance(lp.get("model"), str):
                    provider = _infer_provider_from_model_name(str(lp["model"]))
            if not boundary:
                boundary = (
                    str(lp.get("encrypted_content_boundary") or dep_map.get("encrypted_content_boundary") or "")
                    .strip()
                    .lower()
                )
            break

    if not provider and model_name:
        provider = _infer_provider_from_model_name(model_name)  # rebind-ok: fallback provider inference from name
    return _TargetRouteContext(
        provider=provider or "unknown",
        boundary=boundary,
        recipient_id=recipient_id,
        recipient_rejected=rejected,
    )


def _scan_item_for_artifacts(
    raw_item: object,
    out: list[_ReasoningArtifact],  # mutable-ok: collects immutable reasoning artifacts
) -> None:
    if not is_str_keyed_dict(raw_item):
        return
    inline_raw: Final = raw_item.pop("reasoning_provenance", None)
    inline_tok: Final = inline_raw if isinstance(inline_raw, str) else None
    itype: Final = raw_item.get("type")
    if itype == "reasoning" or "encrypted_content" in raw_item:
        out.append(_ReasoningArtifact(ciphertext=raw_item.get("encrypted_content"), inline_provenance=inline_tok))
    elif itype == "thinking" and "signature" in raw_item:
        out.append(_ReasoningArtifact(ciphertext=raw_item.get("signature"), inline_provenance=inline_tok))
    elif itype == "redacted_thinking" and "data" in raw_item:
        out.append(_ReasoningArtifact(ciphertext=raw_item.get("data"), inline_provenance=inline_tok))

    for nested_key in ("content", "thinking_blocks", "reasoning_items"):
        nested = as_object_list(raw_item.get(nested_key))
        if nested is not None:
            for sub in nested:
                _scan_item_for_artifacts(sub, out)


def _collect_historical_reasoning_artifacts(data: Mapping[str, object]) -> tuple[_ReasoningArtifact, ...]:
    collected: Final[list[_ReasoningArtifact]] = []  # mutable-ok: traverses messages/input lists
    for list_key in ("messages", "input"):
        for item in as_object_list(data.get(list_key)) or ():
            _scan_item_for_artifacts(item, collected)
    return tuple(collected)


def _verify_single_artifact(
    artifact: _ReasoningArtifact,
    *,
    meta_prov_map: Mapping[str, object],
    route_ctx: _TargetRouteContext,
    scope: str,
    secret_key: bytes,
) -> None:
    ciphertext: Final = artifact.ciphertext
    if not isinstance(ciphertext, str) or not ciphertext.strip():
        raise_stage_a_http_error(
            code="reasoning_signature_tampered",
            message="Reasoning ciphertext or signature payload is empty or invalid",
            param="input",
        )
    digest: Final = reasoning_ciphertext_sha256(ciphertext)
    raw_token: Final = artifact.inline_provenance or meta_prov_map.get(digest)
    if not isinstance(raw_token, str):
        if artifact.inline_provenance is not None or meta_prov_map:
            raise_stage_a_http_error(
                code="reasoning_signature_tampered",
                message="Reasoning ciphertext does not match its recorded provenance digest",
                param="reasoning_provenance",
            )
        raise_stage_a_http_error(
            code="reasoning_ciphertext_unverifiable",
            message="Opaque encrypted_content or reasoning signature lacks gateway provenance",
            param="input",
        )

    parsed: Final = _parse_provenance_token(raw_token)
    if parsed is None:
        raise_stage_a_http_error(
            code="reasoning_signature_tampered",
            message="Malformed reasoning provenance signature",
            param="reasoning_provenance",
        )
    orig_provider, orig_boundary, tok_sha, _ = parsed
    expected_tok: Final = sign_reasoning_token(
        ciphertext=ciphertext,
        provider=orig_provider,
        boundary=orig_boundary,
        scope=scope,
        secret_key=secret_key,
    )
    if tok_sha != digest or not hmac.compare_digest(raw_token, expected_tok):
        raise_stage_a_http_error(
            code="reasoning_signature_tampered",
            message="Reasoning ciphertext or provenance signature failed HMAC integrity check",
            param="reasoning_provenance",
        )

    if orig_provider != route_ctx.provider:
        raise_stage_a_http_error(
            code="reasoning_provider_incompatible",
            message=(
                f"Encrypted reasoning from provider '{orig_provider}' "
                f"cannot replay to incompatible provider '{route_ctx.provider}'"
            ),
            param="model",
        )
    if orig_boundary != "default" and route_ctx.boundary and orig_boundary != route_ctx.boundary:
        raise_stage_a_http_error(
            code="reasoning_provider_incompatible",
            message="Encrypted reasoning cannot cross isolated deployment boundaries",
            param="model",
        )
    if route_ctx.recipient_rejected:
        raise_stage_a_http_error(
            code="reasoning_provider_incompatible",
            message="Target recipient is not authorized to receive encrypted reasoning history",
            param="metadata",
        )


def _mark_forbid_silent_reasoning_strip(data: dict[str, object]) -> dict[str, object]:  # mutable-ok: sets metadata flag
    raw_meta: Final = data.get("metadata")
    if is_str_keyed_dict(raw_meta):
        raw_meta["_stage_a_forbid_silent_reasoning_strip"] = True
        return raw_meta
    created: Final[dict[str, object]] = {"_stage_a_forbid_silent_reasoning_strip": True}  # mutable-ok: request metadata
    data["metadata"] = created  # rebind-ok: initializes metadata dict with strip guard flag
    return created


def enforce_stage_a_reasoning_pre_call(
    *,
    route_type: str,
    data: dict[str, object],  # mutable-ok: marks metadata flags & strips internal provenance tokens before upstream
    llm_router: object = None,
    general_settings: Mapping[str, object] | None = None,
) -> None:
    validate_stage_a_reasoning_params(route_type=route_type, data=data)
    meta: Final = _mark_forbid_silent_reasoning_strip(data)
    raw_prov: Final = meta.pop("reasoning_provenance", None)
    artifacts: Final = _collect_historical_reasoning_artifacts(data)
    if not artifacts:
        return

    meta_prov_map: Final = as_str_mapping(raw_prov) or {}
    route_ctx: Final = resolve_target_provider_and_boundary(data, llm_router)
    scope: Final = str(meta.get("tenant_id") or meta.get("user_api_key_team_id") or "global")
    secret_key: Final = reasoning_hmac_key(general_settings)

    for artifact in artifacts:
        _verify_single_artifact(
            artifact,
            meta_prov_map=meta_prov_map,
            route_ctx=route_ctx,
            scope=scope,
            secret_key=secret_key,
        )

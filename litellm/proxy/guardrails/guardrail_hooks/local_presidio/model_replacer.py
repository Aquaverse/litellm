from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import httpx

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # helper is untyped in http_handler
    httpxSpecialProvider,
)

from .address_rules import (
    ADDRESS_PLACEHOLDER_MARKER_RE,
    DOCUMENT_X_PLACEHOLDER_RE,
    address_kind,
    address_named_detail,
    address_sensitive_detail,
    de_locality_name,
    detect_address_country,
    same_explicit_address_locality,
    valid_de_street_fragment,
)
from .config import LocalPresidioConfig
from .lexicons import FREEFORM_PII_TYPES, MODEL_REPLACEMENT_ENTITY_TYPES
from .models import GenderDetectorProtocol, ModelReplacementProviderProtocol
from .person_rules import person_name_lang
from .recognizers import ORG_LEGAL_SUFFIX_RE
from .surrogates import ConversationAnonymizer, organization_education_suffix, phone_profile

_COUNTRY_LANG_MAP: Final[Mapping[str, str]] = {"CN": "zh", "DE": "de", "JP": "ja", "FR": "fr"}

_SYSTEM_PROMPT: Final = (
    "You generate synthetic privacy-preserving replacements. Return JSON only, "
    "with one replacements object mapping every input id to one string. Never "
    "return a complete real input unchanged; copy only coarse address regions "
    "that the address rules below explicitly require. Preserve organization kinds and explicit legal "
    "suffixes. Use distinct natural organization names without trailing numbers. "
    "Keep entity type, language, format and explicit "
    "relationships consistent. Repeated or related people, organizations, email "
    "domains, phones, identifiers and dates must remain mutually coherent. Phone "
    "replacements must preserve both country and mobile/landline kind. For "
    "addresses: preserve every explicitly stated province, city, district/county "
    "and postal code, but never infer a missing administrative level; synthesize "
    "only street/building/house details. Nearby or "
    "hierarchically related input addresses must use nearby or hierarchically "
    "related synthetic details; do not collapse unrelated addresses to one value. "
    "Address values with the same relationship_group are fragments of one address "
    "and must remain compatible parts of one synthetic address. "
    "Use natural-looking simulated street/building details; do not use literal "
    "Sample, Example, Beispiel, Exemple, 示例, 某, X, XX, XXX, or XXXX markers. "
    "A postal code explicitly present in the original must be retained. The letter X in documentation "
    "is only a redaction notation; never output X, XX, XXX, or XXXX as a replacement component. "
    "For address_kind=street_fragment, return only a synthetic natural-looking "
    "street/section fragment in that country; the street name may be a natural local compound. "
    "For address_kind=locality_fragment, preserve the same explicit administrative "
    "levels and postal code and do not invent a street. For address_kind=full, return a full "
    "compatible address. Existing mappings are immutable context and must be "
    "respected. All replacements must be unique unless the original values are identical."
)


def _expand_json_strings(item: object) -> object:
    mapping: Final = as_str_mapping(item)
    if mapping is not None:
        return {key: _expand_json_strings(child) for key, child in mapping.items()}
    items: Final = as_object_list(item)
    if items is not None:
        return [_expand_json_strings(child) for child in items]
    if not isinstance(item, str):
        return item
    trimmed: Final = item.strip()
    candidate: Final = (
        re.sub(r"^```(?:json)?\s*|\s*```$", "", trimmed, flags=re.IGNORECASE) if trimmed.startswith("```") else trimmed
    )
    if not candidate.startswith(("{", "[")):
        return item
    try:
        return _expand_json_strings(json_loaded(candidate))
    except (TypeError, ValueError):
        return item


def _scrub_payload_values(item: object, parent_key: str = "") -> object:
    mapping: Final = as_str_mapping(item)
    if mapping is not None:
        if parent_key == "replacements":
            return {key: "[SYNTHETIC_VALUE]" for key in mapping}
        return {
            key: (
                "[REDACTED]"
                if key in {"value", "original", "fallback", "render_value"}
                else _scrub_payload_values(child, key)
            )
            for key, child in mapping.items()
        }
    items: Final = as_object_list(item)
    if items is not None:
        return [_scrub_payload_values(child, parent_key) for child in items]
    return item


def pretty_model_payload(value: object) -> str:
    return json.dumps(_scrub_payload_values(_expand_json_strings(value)), ensure_ascii=False, separators=(",", ":"))


class OpenAICompatibleReplacementProvider:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 30.0,
        log_payload: bool = False,
    ) -> None:
        self.api_key: Final = api_key
        self.base_url: Final = base_url.rstrip("/")
        self.model: Final = model
        self.timeout_seconds: Final = timeout_seconds
        self.log_payload: Final = log_payload

    @classmethod
    def from_config(cls, config: LocalPresidioConfig) -> OpenAICompatibleReplacementProvider | None:
        if not config.use_model_replacement:
            return None
        if not (config.replace_model_api_key and config.replace_model_base_url and config.replace_model_name):
            verbose_proxy_logger.warning(
                "[LocalPresidio Model Replace Disabled] missing API key, base URL, or model | fallback=local"
            )
            return None
        return cls(
            api_key=config.replace_model_api_key,
            base_url=config.replace_model_base_url,
            model=config.replace_model_name,
            timeout_seconds=config.replace_model_timeout_seconds,
            log_payload=config.model_log_payload,
        )

    @staticmethod
    def _content_text(content: object) -> str:
        if isinstance(content, str):
            return content
        items: Final = as_object_list(content)
        if items is not None:
            parts: Final[list[str]] = []  # mutable-ok: extracts text strings from content parts
            for raw_part in items:
                part = as_str_mapping(raw_part)
                if part is not None:
                    txt = part.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
            return "".join(parts)
        return ""

    @staticmethod
    def _parse_replacements(content: str) -> dict[str, str]:  # mutable-ok: parsed replacement dictionary
        trimmed: Final = content.strip()
        cleaned: Final = (
            re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", trimmed, flags=re.IGNORECASE))
            if trimmed.startswith("```")
            else trimmed
        )
        payload: Final = as_str_mapping(json_loaded(cleaned))
        raw_replacements: Final = payload.get("replacements") if payload is not None else None
        replacements_map: Final = as_str_mapping(raw_replacements)
        if replacements_map is not None:
            return {k: val for k, val in replacements_map.items() if isinstance(val, str)}
        replacements_list: Final = as_object_list(raw_replacements)
        if replacements_list is not None:
            parsed: Final[dict[str, str]] = {}  # mutable-ok: builds id->value mapping
            for raw_entry in replacements_list:
                entry = as_str_mapping(raw_entry)
                if entry is not None:
                    item_id = entry.get("id")
                    val = entry.get("value")
                    if isinstance(item_id, str) and isinstance(val, str):
                        parsed[item_id] = val
            return parsed
        raise ValueError("response has no replacements object")

    async def generate(
        self,
        items: Sequence[Mapping[str, str]],
        existing_mappings: Sequence[Mapping[str, str]],
    ) -> Mapping[str, str]:
        groups: Final[OrderedDict[str, list[Mapping[str, str]]]] = (  # mutable-ok: preserves insertion order
            OrderedDict()
        )
        for item in items:
            groups.setdefault(item["type"], []).append(item)

        payload: Final = {
            "groups": [
                {
                    "type": entity_type,
                    "values": [
                        {
                            "id": item["id"],
                            "value": item["original"],
                            "language": item.get("language", ""),
                            "country": item.get("country", ""),
                            "phone_kind": item.get("phone_kind", ""),
                            "relationship_group": item.get("relationship_group", ""),
                            "address_kind": item.get("address_kind", ""),
                        }
                        for item in group_items
                    ],
                }
                for entity_type, group_items in groups.items()
            ],
            "existing_mappings": list(existing_mappings),
            "output": {"replacements": {"item-id": "synthetic value"}},
        }
        request_body: Final[dict[str, object]] = {  # mutable-ok: response_format popped on retry
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
        }
        if self.log_payload:
            verbose_proxy_logger.warning(
                "[LocalPresidio Model Replace Payload] direction=request | request_body=%s",
                pretty_model_payload(request_body),
            )

        auth_scheme: Final = "Bearer"
        headers: Final = {"Authorization": f"{auth_scheme} {self.api_key}"}
        async_handler: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        url: Final = f"{self.base_url}/chat/completions"
        first_resp: Final = await async_handler.client.post(
            url, headers=headers, json=request_body, timeout=self.timeout_seconds
        )
        response: Final[httpx.Response] = (
            await async_handler.client.post(
                url,
                headers=headers,
                json={k: v for k, v in request_body.items() if k != "response_format"},
                timeout=self.timeout_seconds,
            )
            if first_resp.status_code in {400, 422} and "response_format" in first_resp.text.lower()
            else first_resp
        )
        response.raise_for_status()
        body: Final = as_str_mapping(json_loaded(response.text))
        if self.log_payload:
            verbose_proxy_logger.warning(
                "[LocalPresidio Model Replace Payload] direction=response | body=%s",
                pretty_model_payload(body),
            )
        choices: Final = as_object_list(body.get("choices")) if body is not None else None
        first_choice: Final = as_str_mapping(choices[0]) if choices else None
        if first_choice is None:
            raise ValueError("response has no choices")
        msg: Final = as_str_mapping(first_choice.get("message"))
        content: Final = msg.get("content") if msg is not None else None
        return self._parse_replacements(self._content_text(content))


def build_model_items(
    anonymizer: ConversationAnonymizer,
    originals: Sequence[str],
    max_items: int = 100,
    gender_detector: GenderDetectorProtocol | None = None,
) -> tuple[dict[str, str], ...]:  # mutable-ok: item dicts updated with relationship groups
    grouped: Final[OrderedDict[str, list[str]]] = OrderedDict()  # mutable-ok: groups originals by type
    for orig in originals:
        if orig not in anonymizer.entity_map:
            continue
        ent_type = anonymizer.entity_types.get(orig, "UNKNOWN")
        if ent_type in MODEL_REPLACEMENT_ENTITY_TYPES:
            grouped.setdefault(ent_type, []).append(orig)

    selected: Final[list[str]] = []  # mutable-ok: atomic per-group truncation
    for group in grouped.values():
        if len(selected) + len(group) <= max_items:
            selected.extend(group)

    items: Final[list[dict[str, str]]] = []  # mutable-ok: item list enriched with address groups
    for index, orig in enumerate(selected, 1):
        ent_type = anonymizer.entity_types.get(orig, "UNKNOWN")
        base_lang = anonymizer.entity_languages.get(orig, "")
        item: dict[str, str] = {  # mutable-ok: enriched with country and relationship_group below
            "id": f"r{index}",
            "type": ent_type,
            "original": orig,
            "fallback": anonymizer.entity_map[orig],
            "language": person_name_lang(orig, base_lang, gender_detector) if ent_type == "PERSON" else base_lang,
        }
        if ent_type == "STREET_ADDRESS":
            country = detect_address_country(orig)
            item["country"] = country
            item["address_kind"] = address_kind(orig)
            item["language"] = _COUNTRY_LANG_MAP.get(country, item["language"] or "und")
        elif ent_type == "PHONE_NUMBER":
            p_country, p_kind = phone_profile(orig, item["language"])
            item["country"] = p_country
            item["phone_kind"] = p_kind
        items.append(item)

    address_group = 0  # rebind-ok: sequential relationship group id
    pending_street_group: int | None = None  # rebind-ok: tracks preceding street_fragment group
    for item in items:
        if item["type"] != "STREET_ADDRESS":
            continue
        kind = item["address_kind"]
        if kind == "locality_fragment" and pending_street_group is not None:
            item["relationship_group"] = f"address-{pending_street_group}"
            pending_street_group = None
            continue
        address_group += 1
        item["relationship_group"] = f"address-{address_group}"
        pending_street_group = address_group if kind == "street_fragment" else None
    return tuple(items)


def _valid_street_address_replacement(item: Mapping[str, str], original: str, value: str) -> bool:
    orig_country: Final = item.get("country", "")
    kind: Final = item.get("address_kind", "full")
    if DOCUMENT_X_PLACEHOLDER_RE.search(value) or ADDRESS_PLACEHOLDER_MARKER_RE.search(value):
        return False
    if orig_country == "DE" and kind == "street_fragment":
        return valid_de_street_fragment(value)
    if orig_country == "DE" and kind == "locality_fragment":
        orig_postal: Final = re.search(r"(?<!\d)[1-9]\d{4}(?!\d)", original)
        same_city: Final = de_locality_name(value) == de_locality_name(original)
        return same_city and (not orig_postal or orig_postal.group(0) in value)
    repl_country: Final = detect_address_country(value)
    if orig_country and repl_country != orig_country:
        return False
    if not same_explicit_address_locality(orig_country, original, value):
        return False
    orig_detail: Final = address_sensitive_detail(orig_country, original)
    repl_detail: Final = address_sensitive_detail(orig_country, value)
    orig_named: Final = address_named_detail(orig_country, original)
    repl_named: Final = address_named_detail(orig_country, value)
    if not repl_detail or repl_detail in orig_detail or orig_detail in repl_detail:
        return False
    return not (orig_named and repl_named == orig_named)


def _valid_organization_replacement(original: str, value: str) -> bool:
    if not any(ch.isalpha() for ch in value) or re.search(r"\d\s*$|[@\r\n]", value):
        return False
    if organization_education_suffix(value) != organization_education_suffix(original):
        return False
    orig_legal: Final = ORG_LEGAL_SUFFIX_RE.search(original)
    if not orig_legal:
        return True
    repl_legal: Final = ORG_LEGAL_SUFFIX_RE.search(value)
    if not repl_legal:
        return False
    return (
        re.sub(r"[\W_]+", "", repl_legal.group(0)).casefold() == re.sub(r"[\W_]+", "", orig_legal.group(0)).casefold()
    )


def _valid_entity_specific_replacement(item: Mapping[str, str], ent_type: str, original: str, value: str) -> bool:
    if ent_type == "PERSON":
        orig_tokens: Final = {m.group(0).casefold() for m in re.finditer(r"[^\W\d_]+", original)}
        repl_tokens: Final = {m.group(0).casefold() for m in re.finditer(r"[^\W\d_]+", value)}
        return not bool(orig_tokens & repl_tokens)
    if ent_type == "ORGANIZATION":
        return _valid_organization_replacement(original, value)
    if ent_type == "EMAIL_ADDRESS":
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            return False
        return value.split("@", 1)[0].casefold() != original.split("@", 1)[0].casefold()
    if ent_type == "PHONE_NUMBER":
        if not 7 <= len(re.sub(r"\D", "", value)) <= 18:
            return False
        p_country, p_kind = phone_profile(value, item.get("language", ""))
        kind_ok: Final = item.get("phone_kind") in {"", "unknown"} or p_kind == item.get("phone_kind")
        return p_country == item.get("country") and kind_ok
    if ent_type == "CREDIT_CARD":
        return 13 <= len(re.sub(r"\D", "", value)) <= 19
    if ent_type == "IBAN_CODE":
        compact_val: Final = re.sub(r"\s", "", value)
        compact_orig: Final = re.sub(r"\s", "", original)
        return 15 <= len(compact_val) <= 34 and compact_val[:2].upper() == compact_orig[:2].upper()
    if ent_type == "STREET_ADDRESS":
        return _valid_street_address_replacement(item, original, value)
    return True


def is_valid_model_replacement(item: Mapping[str, str], replacement: object) -> bool:
    if not isinstance(replacement, str):
        return False
    value: Final = replacement.strip()
    original: Final = item["original"].strip()
    if not value or len(value) > max(32, len(original) * 8):
        return False
    same_locality: Final = (
        item.get("type") == "STREET_ADDRESS"
        and item.get("address_kind") == "locality_fragment"
        and value.casefold() == original.casefold()
    )
    has_ctrl: Final = any(ord(ch) < 32 and ch not in "\t\n" for ch in value)
    if (value.casefold() == original.casefold() and not same_locality) or has_ctrl:
        return False
    ent_type: Final = item["type"]
    if ent_type in FREEFORM_PII_TYPES and re.search(r'["\\\r\n]', value):
        return False
    if ent_type != "STREET_ADDRESS":
        norm_val: Final = re.sub(r"\W", "", value, flags=re.UNICODE).casefold()
        norm_orig: Final = re.sub(r"\W", "", original, flags=re.UNICODE).casefold()
        if norm_val == norm_orig:
            return False
    return _valid_entity_specific_replacement(item, ent_type, original, value)


def _prune_incoherent_groups(
    anonymizer: ConversationAnonymizer,
    items: Sequence[Mapping[str, str]],
    expected_fallbacks: Mapping[str, str],
    accepted: dict[str, str],  # mutable-ok: prunes partial multi-token person or address groups
    unchanged_localities: frozenset[str],
    rejected: Callable[[str, int], None],
) -> None:
    for item in items:
        if item["type"] != "PERSON" or " " not in item["original"].strip():
            continue
        full_orig = item["original"]
        all_comp = [part for part in full_orig.split() if part in anonymizer.entity_map]
        new_comp = [part for part in all_comp if part in expected_fallbacks]
        group = [full_orig, *new_comp]
        if not any(k in accepted for k in group):
            continue
        has_all = full_orig in accepted and all(k in accepted for k in new_comp)
        full_fake = accepted.get(full_orig, "").casefold()
        comp_fakes = [accepted[k] if k in accepted else anonymizer.entity_map[k] for k in all_comp]
        coherent = has_all and all(
            re.search(rf"(?<!\w){re.escape(comp.casefold())}(?!\w)", full_fake) is not None for comp in comp_fakes
        )
        if not coherent:
            removed = sum(1 for k in group if k in accepted)
            for k in group:
                accepted.pop(k, None)
            rejected("person_group_incoherent", removed)

    address_groups: Final[OrderedDict[str, list[str]]] = OrderedDict()  # mutable-ok: groups address fragments
    for item in items:
        if item["type"] == "STREET_ADDRESS":
            rel_group = item.get("relationship_group") or item["id"]
            address_groups.setdefault(rel_group, []).append(item["original"])
    for group_originals in address_groups.values():
        if all(orig in accepted or orig in unchanged_localities for orig in group_originals):
            continue
        removed_addr = sum(1 for orig in group_originals if orig in accepted)
        for orig in group_originals:
            accepted.pop(orig, None)
        if removed_addr:
            rejected("address_group_incomplete", removed_addr)


def validate_model_overrides(
    anonymizer: ConversationAnonymizer,
    items: Sequence[Mapping[str, str]],
    generated: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, int]]:  # mutable-ok: accepted overrides and rejection stats
    stats: Final[dict[str, int]] = {}  # mutable-ok: diagnostic rejection counter

    def rejected(reason: str, count: int = 1) -> None:
        if count > 0:
            stats[reason] = stats.get(reason, 0) + count

    item_by_id: Final = {item["id"]: item for item in items}
    expected_fallbacks: Final = {item["original"]: item["fallback"] for item in items}
    reserved: Final[set[str]] = {v.casefold() for v in anonymizer.entity_map.values()}  # mutable-ok: collision set
    originals: Final = {v.casefold() for v in anonymizer.entity_map}
    accepted: Final[dict[str, str]] = {}  # mutable-ok: accepted original->replacement map
    unchanged_localities: Final[set[str]] = set()  # mutable-ok: locality-only context items

    rejected("missing", len(set(item_by_id) - set(generated)))
    for item_id, raw_repl in generated.items():
        item = item_by_id.get(item_id)
        if item is None:
            rejected("unknown_id")
            continue
        if not is_valid_model_replacement(item, raw_repl):
            rejected(f"invalid_{item['type'].lower()}")
            continue
        cleaned_repl = raw_repl.strip()
        key = cleaned_repl.casefold()
        if (
            item.get("type") == "STREET_ADDRESS"
            and item.get("address_kind") == "locality_fragment"
            and key == item["original"].strip().casefold()
        ):
            unchanged_localities.add(item["original"])
            continue
        if key == item["fallback"].casefold():
            rejected("same_as_local_fallback")
            continue
        if key in reserved or key in originals:
            rejected("collision_or_original")
            continue
        reserved.add(key)
        accepted[item["original"]] = cleaned_repl

    _prune_incoherent_groups(anonymizer, items, expected_fallbacks, accepted, frozenset(unchanged_localities), rejected)
    return accepted, stats


async def generate_model_replacements(
    provider: ModelReplacementProviderProtocol | None,
    anonymizer: ConversationAnonymizer,
    new_originals: Sequence[str],
    config: LocalPresidioConfig,
    gender_detector: GenderDetectorProtocol | None = None,
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    items: Final = build_model_items(anonymizer, new_originals, config.replace_model_max_items, gender_detector)
    expected: Final = {item["original"]: item["fallback"] for item in items}
    if provider is None or not items:
        return {}, expected
    new_set: Final = frozenset(new_originals)
    all_context: Final = [
        {
            "type": anonymizer.entity_types.get(orig, "UNKNOWN"),
            "value": orig,
            "replacement": repl,
        }
        for orig, repl in anonymizer.entity_map.items()
        if orig not in new_set and anonymizer.entity_types.get(orig) in MODEL_REPLACEMENT_ENTITY_TYPES
    ]
    context: Final = all_context[-config.replace_model_context_max :] if config.replace_model_context_max > 0 else []
    started: Final = time.perf_counter()
    try:
        generated: Final = await provider.generate(items, context)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
        verbose_proxy_logger.warning(
            "[LocalPresidio Model Replace Fallback] requested=%d | error=%s | timeout=%gs | cost=%.0fms",
            len(items),
            type(exc).__name__,
            provider.timeout_seconds,
            (time.perf_counter() - started) * 1000,
        )
        return {}, expected
    accepted, rejections = validate_model_overrides(anonymizer, items, generated)
    verbose_proxy_logger.info(
        "[LocalPresidio Model Replace] requested=%d | accepted=%d | rejections=%s | cost=%.0fms",
        len(items),
        len(accepted),
        rejections,
        (time.perf_counter() - started) * 1000,
    )
    return accepted, expected

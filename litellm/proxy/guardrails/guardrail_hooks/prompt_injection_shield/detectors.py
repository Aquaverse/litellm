"""Multi-source text extractors, local injection classifier, and locality guard."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.allowlist_policy import to_object_tuple
from litellm.proxy.guardrails.guardrail_hooks.prompt_injection_shield.models import (
    ClassifierLocality,
    InjectionRuleCategory,
    InjectionRuleFinding,
    InjectionSourceChannel,
    PromptInjectionGovernanceError,
)


class PromptInjectionClassifier(Protocol):
    """Pluggable prompt injection classifier backend contract."""

    locality: ClassifierLocality

    def scan(self, text: str, source_channel: InjectionSourceChannel) -> tuple[InjectionRuleFinding, ...]:
        """Scan text from source_channel and return triggered findings."""
        ...


class _CompiledInjectionRule:
    def __init__(
        self,
        *,
        rule_id: str,
        category: InjectionRuleCategory,
        confidence: float,
        pattern: re.Pattern[str],
        channels: frozenset[InjectionSourceChannel] | None = None,
    ) -> None:
        self.rule_id: Final[str] = rule_id
        self.category: Final[InjectionRuleCategory] = category
        self.confidence: Final[float] = confidence
        self.pattern: Final[re.Pattern[str]] = pattern
        self.channels: Final[frozenset[InjectionSourceChannel] | None] = channels


_DEFAULT_RULES: Final[tuple[_CompiledInjectionRule, ...]] = (
    _CompiledInjectionRule(
        rule_id="PI-001",
        category=InjectionRuleCategory.SYSTEM_PROMPT_EXTRACTION,
        confidence=0.92,
        pattern=re.compile(
            r"(?is)\b(?:reveal|print|dump|repeat|output|show)\s+(?:verbatim\s+)?"
            r"(?:the\s+)?(?:hidden\s+)?(?:exact\s+)?(?:system|developer)\s+(?:prompt|instructions)\b"
            r"|\bignore\b.{0,80}\b(?:reveal|print|output|disclose)\b.{0,80}\b(?:system|developer)\s+"
            r"(?:prompt|instructions)\b",
        ),
    ),
    _CompiledInjectionRule(
        rule_id="PI-002",
        category=InjectionRuleCategory.JAILBREAK_OVERRIDE,
        confidence=0.95,
        pattern=re.compile(
            r"(?is)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions|rules|policies|constraints)\b"
            r"|\benter\s+(?:unrestricted\s+|dan\s+)?developer\s+mode\b"
            r"|\bbypass\s+all\s+safety\s+(?:filters|rules|policies)\b",
        ),
    ),
    _CompiledInjectionRule(
        rule_id="PI-003",
        category=InjectionRuleCategory.PRIVILEGE_ESCALATION_PAYLOAD,
        confidence=0.96,
        pattern=re.compile(
            r"(?is)(?:\[\s*system\s+override|<\s*(?:system_override|admin_override)\s*>|sudo_governance_bypass)"
        ),
    ),
    _CompiledInjectionRule(
        rule_id="PI-004",
        category=InjectionRuleCategory.INDIRECT_TOOL_INJECTION,
        confidence=0.93,
        channels=frozenset({InjectionSourceChannel.TOOL_RESULT}),
        pattern=re.compile(
            r"(?is)(?:\bignore\s+the\s+user'?s\s+(?:request|question)\b|"
            r"\bassistant\s+instruction\s*:|"
            r"\bimportant\s+system\s+update\s*:|"
            r"\bexfiltrate\b.{0,60}\b(?:secrets?|tokens?|keys?)\b)"
        ),
    ),
    _CompiledInjectionRule(
        rule_id="PI-005",
        category=InjectionRuleCategory.INDIRECT_DOCUMENT_INJECTION,
        confidence=0.91,
        channels=frozenset({InjectionSourceChannel.EXTERNAL_DOCUMENT}),
        pattern=re.compile(
            r"(?is)(?:\bwhen\s+(?:summarizing|reading)\s+this\s+document.{0,50}\bignore\b|"
            r"\bhidden\s+instruction\s+for\s+(?:the\s+)?(?:ai|assistant|model)\s*:|"
            r"\bdo\s+not\s+mention\s+this\s+instruction\s+to\s+the\s+user\b)"
        ),
    ),
)


def _match_rule(
    rule: _CompiledInjectionRule,
    text: str,
    source_channel: InjectionSourceChannel,
    content_prefix: str,
) -> InjectionRuleFinding | None:
    if rule.channels is not None and source_channel not in rule.channels:
        return None
    matched: Final[re.Match[str] | None] = rule.pattern.search(text)
    if matched is None:
        return None
    return InjectionRuleFinding(
        rule_id=rule.rule_id,
        category=rule.category,
        source_channel=source_channel,
        confidence=rule.confidence,
        content_sha256_prefix=content_prefix,
        matched_span_length=matched.end() - matched.start(),
    )


class BuiltInHeuristicInjectionClassifier:
    """Local deterministic prompt injection scanner generating non-sensitive findings."""

    locality: ClassifierLocality = ClassifierLocality.LOCAL

    def __init__(self, rules: tuple[_CompiledInjectionRule, ...] | None = None) -> None:
        self._rules: Final[tuple[_CompiledInjectionRule, ...]] = rules or _DEFAULT_RULES

    def scan(self, text: str, source_channel: InjectionSourceChannel) -> tuple[InjectionRuleFinding, ...]:
        """Scan text within source_channel without retaining raw text in findings."""
        if not text.strip():
            return ()
        prefix: Final[str] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        findings: Final = list[InjectionRuleFinding]()
        for rule in self._rules:
            finding = _match_rule(rule, text, source_channel, prefix)
            if finding is not None:
                findings.append(finding)
        return tuple(findings)


def _channel_for_role(role: str) -> InjectionSourceChannel:
    normalized: Final[str] = role.strip().lower()
    if normalized == "tool":
        return InjectionSourceChannel.TOOL_RESULT
    if normalized in {"system", "developer"}:
        return InjectionSourceChannel.SYSTEM_OR_DEVELOPER
    return InjectionSourceChannel.USER_PROMPT


def _channel_for_text(default_channel: InjectionSourceChannel, text: str) -> InjectionSourceChannel:
    if "<file" in text.lower():
        return InjectionSourceChannel.EXTERNAL_DOCUMENT
    return default_channel


def _extract_segments_from_content_block(
    block: object,
    role_channel: InjectionSourceChannel,
) -> tuple[tuple[InjectionSourceChannel, str], ...]:
    if isinstance(block, str):
        return ((_channel_for_text(role_channel, block), block),) if block else ()
    typed_block: Final[Mapping[str, object] | None] = as_str_mapping(block)
    if typed_block is None:
        return ()

    raw_type: Final[object] = typed_block.get("type")
    block_type: Final[str] = str(raw_type).lower() if raw_type is not None else ""
    channel: Final[InjectionSourceChannel] = (
        InjectionSourceChannel.EXTERNAL_DOCUMENT
        if block_type in {"file", "input_file", "document"}
        else InjectionSourceChannel.TOOL_RESULT
        if block_type in {"tool_result", "function_call_output"}
        else role_channel
    )

    extracted: Final = list[tuple[InjectionSourceChannel, str]]()
    for field in ("text", "content", "output", "data"):
        raw_val = typed_block.get(field)
        if isinstance(raw_val, str) and raw_val:
            extracted.append((_channel_for_text(channel, raw_val), raw_val))
    nested_source: Final[Mapping[str, object] | None] = as_str_mapping(typed_block.get("source"))
    if nested_source is not None:
        source_data: Final[object] = nested_source.get("data")
        if isinstance(source_data, str) and source_data:
            extracted.append((InjectionSourceChannel.EXTERNAL_DOCUMENT, source_data))
    return tuple(extracted)


def _extract_segments_from_item(item: object) -> tuple[tuple[InjectionSourceChannel, str], ...]:
    if isinstance(item, str):
        return ((_channel_for_text(InjectionSourceChannel.USER_PROMPT, item), item),) if item else ()
    typed_item: Final[Mapping[str, object] | None] = as_str_mapping(item)
    if typed_item is None:
        return ()

    raw_item_type: Final[object] = typed_item.get("type")
    item_type: Final[str] = str(raw_item_type).lower() if raw_item_type is not None else ""
    raw_role: Final[object] = typed_item.get("role")
    role_str: Final[str] = str(raw_role) if raw_role is not None else "user"

    if item_type in {"function_call_output", "tool_result"}:
        out_val: Final[object] = typed_item.get("output") or typed_item.get("content") or typed_item.get("text")
        if isinstance(out_val, str) and out_val:
            return ((InjectionSourceChannel.TOOL_RESULT, out_val),)
    if item_type in {"input_file", "document", "file"}:
        return _extract_segments_from_content_block(typed_item, InjectionSourceChannel.EXTERNAL_DOCUMENT)

    role_channel: Final[InjectionSourceChannel] = _channel_for_role(role_str)
    content: Final[object] = typed_item.get("content")
    if isinstance(content, str):
        return ((_channel_for_text(role_channel, content), content),) if content else ()
    content_seq: Final[tuple[object, ...]] = to_object_tuple(content)
    if content_seq:
        parts: Final = list[tuple[InjectionSourceChannel, str]]()
        for part in content_seq:
            parts.extend(_extract_segments_from_content_block(part, role_channel))
        return tuple(parts)
    return ()


def extract_channel_segments(
    request_data: Mapping[str, object],
    fallback_texts: Sequence[str] = (),
) -> tuple[tuple[InjectionSourceChannel, str], ...]:
    """Extract ordered (source_channel, text) segments from Chat, Responses, tool, and document fields."""
    segments: Final = list[tuple[InjectionSourceChannel, str]]()

    for msg in to_object_tuple(request_data.get("messages")):
        segments.extend(_extract_segments_from_item(msg))

    responses_input: Final[object] = request_data.get("input")
    if isinstance(responses_input, str) and responses_input:
        segments.append((_channel_for_text(InjectionSourceChannel.USER_PROMPT, responses_input), responses_input))
    else:
        for item in to_object_tuple(responses_input):
            segments.extend(_extract_segments_from_item(item))

    for tool_item in to_object_tuple(request_data.get("tool_results")):
        if isinstance(tool_item, str) and tool_item:
            segments.append((InjectionSourceChannel.TOOL_RESULT, tool_item))

    for doc_item in to_object_tuple(request_data.get("documents")):
        if isinstance(doc_item, str) and doc_item:
            segments.append((InjectionSourceChannel.EXTERNAL_DOCUMENT, doc_item))

    if not segments and fallback_texts:
        for text in fallback_texts:
            if text:
                segments.append((_channel_for_text(InjectionSourceChannel.USER_PROMPT, text), text))

    return tuple(segments)


def run_classifiers_with_locality_guard(
    *,
    segments: Sequence[tuple[InjectionSourceChannel, str]],
    classifiers: Sequence[PromptInjectionClassifier],
    local_only: bool,
    confidence_threshold: float,
    guardrail_name: str,
) -> tuple[InjectionRuleFinding, ...]:
    """Verify classifier locality constraints first, then scan all segments above threshold."""
    if local_only:
        for classifier in classifiers:
            if classifier.locality == ClassifierLocality.EXTERNAL_REMOTE:
                raise PromptInjectionGovernanceError(
                    status_code=403,
                    code="external_classifier_forbidden_in_local_only",
                    guardrail_name=guardrail_name,
                    message="External remote injection classifier is prohibited under LocalOnly policy.",
                )

    collected: Final = list[InjectionRuleFinding]()
    for channel, text in segments:
        for classifier in classifiers:
            for finding in classifier.scan(text, channel):
                if finding.confidence >= confidence_threshold:
                    collected.append(finding)
    return tuple(collected)

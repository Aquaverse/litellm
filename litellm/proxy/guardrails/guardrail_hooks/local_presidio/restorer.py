from __future__ import annotations

import copy
import json
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import StringIO
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, json_loaded, set_item

from .models import MAX_ARGUMENT_CHARS, MAX_CHAT_CHARS, MAX_TOOL_CALLS, PrivacyPolicyReceipt, RestoreMap
from .recognizers import EMAIL_PATTERN, PHONE_PATTERN, json_value_ranges, overlaps_ranges
from .surrogates import (
    LATIN_LOWER_TOKEN_CHAR_CLASS,
    is_latin_token_char,
    restore_key_allows_bare_possessive_s,
    restore_key_needs_right_boundary,
)

_STREAM_TEXT_FIELD_NAMES: Final[frozenset[str]] = frozenset(
    {
        "arguments",
        "content",
        "delta",
        "input",
        "output",
        "output_text",
        "partial_json",
        "reasoning",
        "reasoning_content",
        "refusal",
        "summary",
        "text",
        "thinking",
    }
)
_OBJECT_TEXT_FIELD_FALLBACKS: Final[frozenset[str]] = frozenset(
    {
        "choices",
        "message",
        "delta",
        "content",
        "reasoning_content",
        "provider_specific_fields",
        "tool_calls",
        "function_call",
        "function",
        "arguments",
        "reasoning",
        "output",
        "output_text",
        "summary",
        "thinking",
        "text",
        "finish_reason",
        "stop_reason",
    }
)


_CompiledRegex: TypeAlias = tuple[re.Pattern[str], tuple[str, ...]]


def _lower_email_domain(value: str) -> str:
    local, at, domain = value.rpartition("@")
    return f"{local}@{domain.lower()}" if at and domain.isascii() else value


def _alias_pattern(core: str, email_counts: Mapping[str, int]) -> str:
    if "@" in core and email_counts.get(_lower_email_domain(core)) == 1 and re.fullmatch(EMAIL_PATTERN.regex, core):
        local, _, domain = core.partition("@")
        return rf"{re.escape(local)}@(?ai:{re.escape(domain)})"
    return re.escape(core)


class _RestoreRegexCache:
    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._cache: Final[dict[tuple[str, ...], _CompiledRegex]] = {}  # mutable-ok: bounded regex cache

    def get(self, restore_map: Mapping[str, str]) -> tuple[re.Pattern[str], tuple[str, ...]] | None:
        keys: Final = tuple(sorted((k for k in restore_map if k.strip()), key=lambda k: (-len(k.strip()), k)))
        if not keys:
            return None
        with self._lock:
            cached: Final = self._cache.get(keys)
            if cached is not None:
                return cached
            if len(self._cache) > 256:
                self._cache.clear()
            email_counts: Final = Counter(_lower_email_domain(k.strip()) for k in keys if "@" in k)
            pieces: Final[list[str]] = []  # mutable-ok: regex group union pieces
            for key in keys:
                core = key.strip()
                escaped = _alias_pattern(core, email_counts)
                token_boundary = restore_key_needs_right_boundary(core)
                with_left = rf"(?<![{LATIN_LOWER_TOKEN_CHAR_CLASS}]){escaped}" if token_boundary else escaped
                with_lspace = r"(?:(?<=[^\x00-\x7f\s]) )?" + with_left if key.startswith(" ") else with_left
                with_rspace = with_lspace + r"(?: (?=[^\x00-\x7f\s]))?" if key.endswith(" ") else with_lspace
                if token_boundary:
                    suffix = (
                        rf"(?![a-rt-zà-öø-ÿ0-9_]|s[{LATIN_LOWER_TOKEN_CHAR_CLASS}])"
                        if restore_key_allows_bare_possessive_s(core)
                        else rf"(?![{LATIN_LOWER_TOKEN_CHAR_CLASS}])"
                    )
                    final_piece = with_rspace + suffix
                else:
                    final_piece = with_rspace
                pieces.append(f"({final_piece})")
            compiled: Final = (re.compile("|".join(pieces)), keys)
            self._cache[keys] = compiled
            return compiled


_REGEX_CACHE: Final = _RestoreRegexCache()

_DATE_SHAPE_RE: Final = re.compile(r"^\d{1,4}[./-]\d{1,2}[./-]\d{1,4}$")
_IPV4_SHAPE_RE: Final = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_NUMERIC_IDENTIFIER_RE: Final = re.compile(r"^(?:\+?[0-9][0-9 \t./()\-*]{5,}[0-9Xx]|[A-Z]{2}\d{2}[0-9A-Z ]{10,}\d{4})$")
_IDENTIFIER_SEP_RE: Final = re.compile(r"[ \t./()\-*]+")
_TAIL_TOKEN_RE: Final = re.compile(r"^\d{3}[\dXx]$")
_ASCII_ALNUM_RE: Final = re.compile(r"[0-9A-Za-z]")
_TAIL_OPEN_WRAP: Final = r"""[ \t*_`"'“‘「『（(\[【#]*"""
_TAIL_CLOSE_WRAP: Final = r"""[*_`"'”’」』）)\]】]*"""
_TAIL_DIRECT_CUE: Final = (
    r"(?:尾号|尾数|(?:后|末|最后)[ \t]*(?:四|4)[ \t]*位"
    r"|(?i:(?:ending|ends)[ \t]+(?:in|with)|last[ \t]+(?:4|four)[ \t]+digits?|tail(?:[ \t]+digits?)?"
    r"|endet[ \t]+auf|endung|letzten?[ \t]+(?:4|vier)[ \t]+ziffern))"
)
_TAIL_VERB_GAP: Final = r"(?:[ \t]*(?:为|是|指|(?i:is|of)))?(?:[ \t]*[:：=])?"
_TAIL_COORD_GAP: Final = r"[ \t]*(?:更新为|改为|改成|变为|换成|替换为|调整为|或|和|及|与|/|、|,|，|->|→|(?i:to|or|and))"
_TAIL_CUE_SUFFIX_RE: Final = re.compile(
    rf"{_TAIL_DIRECT_CUE}{_TAIL_VERB_GAP}{_TAIL_OPEN_WRAP}"
    rf"(?:\d{{3}}[\dXx]{_TAIL_CLOSE_WRAP}{_TAIL_COORD_GAP}{_TAIL_VERB_GAP}{_TAIL_OPEN_WRAP})?\Z"
)
_TAIL_CONTEXT_WINDOW: Final = 64


class _TailRegexCache:
    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._cache: Final[dict[tuple[str, ...], re.Pattern[str]]] = {}  # mutable-ok: bounded tail regex cache

    def get(self, tail_keys: tuple[str, ...]) -> re.Pattern[str] | None:
        if not tail_keys:
            return None
        with self._lock:
            cached: Final = self._cache.get(tail_keys)
            if cached is not None:
                return cached
            if len(self._cache) > 256:
                self._cache.clear()
            joined: Final = "|".join(re.escape(key) for key in tail_keys)
            compiled: Final = re.compile(rf"(?<![0-9A-Za-z])(?:{joined})(?![0-9A-Za-z])")
            self._cache[tail_keys] = compiled
            return compiled


_TAIL_REGEX_CACHE: Final = _TailRegexCache()


_DIGIT_NAMES: Final = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_DIGIT_WORDS: Final = MappingProxyType({**{word: str(i) for i, word in enumerate(_DIGIT_NAMES)}, "oh": "0"})
_SPOKEN_GAP: Final = r"[ \t,\uff0c\u2013\u2014-]{1,4}"
_SPOKEN_STEP: Final = rf"{_SPOKEN_GAP}(?:{'|'.join(_DIGIT_WORDS)})(?!\w)"
_SPOKEN_PHONE: Final = re.compile(rf"(?ai)(?<!\w)plus((?:{_SPOKEN_STEP}){{8,15}})(?!{_SPOKEN_STEP}|{_SPOKEN_GAP}\d)")
_SPOKEN_PREFIX: Final = re.compile(
    rf"(?ai)(?<!\w)(?:p|pl|plu|plus(?:{_SPOKEN_STEP}){{0,15}}(?:{_SPOKEN_GAP}\w{{0,5}})?)\Z"
)
_PHONE_DIGITS: Final = re.compile(r"\+[1-9][0-9]{7,14}")


def _restore_spoken_phones(
    text: str, restore_map: Mapping[str, str], protected: Sequence[tuple[int, int]], left_context: str
) -> tuple[str, int]:
    if not _SPOKEN_PHONE.search(text):
        return text, 0
    phones: Final[dict[str, str | None]] = {}  # mutable-ok: invalidate conflicting aliases in one pass
    for fake, original in restore_map.items():
        if not fake.startswith("+") or not re.fullmatch(PHONE_PATTERN.regex, original):
            continue
        key = _IDENTIFIER_SEP_RE.sub("", fake)
        if "*" not in fake and _PHONE_DIGITS.fullmatch(key):
            phones[key] = original if phones.get(key, original) == original else None
    hits = 0  # rebind-ok: count exact matches only

    def replace(match: re.Match[str]) -> str:
        nonlocal hits
        if not match.start() and left_context and re.search(r"[A-Za-z0-9_]\Z", left_context):
            return match[0]
        if overlaps_ranges(match.start(), match.end(), protected):
            return match[0]
        digits: Final = "".join(_DIGIT_WORDS[word[0]] for word in re.finditer("[a-z]+", match[1].lower()))
        value: Final = phones.get("+" + digits)
        if not value:
            return match[0]
        hits += 1  # rebind-ok: count each restored phone
        return value

    restored: Final = _SPOKEN_PHONE.sub(replace, text)
    return restored, hits


def _extract_identifier_tail_pair(fake_core: str, orig_core: str) -> tuple[str, str] | None:
    if not fake_core or not orig_core:
        return None
    if _DATE_SHAPE_RE.fullmatch(fake_core) or _IPV4_SHAPE_RE.fullmatch(fake_core):
        return None
    if not _NUMERIC_IDENTIFIER_RE.fullmatch(fake_core) or not _NUMERIC_IDENTIFIER_RE.fullmatch(orig_core):
        return None
    fake_compact: Final = _IDENTIFIER_SEP_RE.sub("", fake_core)
    orig_compact: Final = _IDENTIFIER_SEP_RE.sub("", orig_core)
    if len(fake_compact) < 7 or len(orig_compact) < 7:
        return None
    fake_tail: Final = fake_compact[-4:]
    orig_tail: Final = orig_compact[-4:]
    if not _TAIL_TOKEN_RE.fullmatch(fake_tail) or not _TAIL_TOKEN_RE.fullmatch(orig_tail) or fake_tail == orig_tail:
        return None
    return fake_tail, orig_tail


def _derive_tail_map(restore_map: Mapping[str, str]) -> Mapping[str, str]:
    candidates: Final[dict[str, set[str]]] = {}  # mutable-ok: groups original tails per fake tail
    for raw_fake, raw_orig in restore_map.items():
        pair = _extract_identifier_tail_pair(raw_fake.strip(), raw_orig.strip())
        if pair is not None:
            candidates.setdefault(pair[0], set()).add(pair[1])
    unambiguous: Final[dict[str, str]] = {}  # mutable-ok: filters to unique 4-digit tail mappings
    for fake_tail, orig_tails in candidates.items():
        if len(orig_tails) == 1 and fake_tail not in restore_map:
            unambiguous[fake_tail] = next(iter(orig_tails))
    return MappingProxyType(unambiguous)


def _shift_ranges_in_gap(
    protected_ranges: Sequence[tuple[int, int]],
    gap_start: int,
    gap_end: int,
    delta: int,
    target: list[tuple[int, int]],  # mutable-ok: accumulates shifted protected ranges
) -> None:
    for p_start, p_end in protected_ranges:
        if gap_start <= p_start and p_end <= gap_end:
            target.append((p_start + delta, p_end + delta))


def _is_embedded_alias(match: re.Match[str], key: str, left_context: str = "") -> bool:
    left: Final = match.string[match.start() - 1] if match.start() else left_context[-1:]
    right: Final = match.string[match.end() : match.end() + 1]
    if is_latin_token_char(left) or is_latin_token_char(right):
        return True
    return "@" in key and (
        left in (".", "+", "-", "%", "@")
        or right in ("+", "-", "%", "@")
        or (right == "." and is_latin_token_char(match.string[match.end() + 1 : match.end() + 2]))
    )


def _is_emphasized_email(match: re.Match[str], left_context: str) -> bool:
    start, end = match.span()
    before: Final = left_context[-3:] + match.string[max(0, start - 3) : start]
    opening: Final = re.search(r"""(?:^|[\s([{"'“‘「【〈《，、：。:;,])(__?)\Z""", before)
    if opening is None or not match.string.startswith(opening[1], end):
        return False
    after: Final = match.string[end + len(opening[1]) : end + len(opening[1]) + 2]
    return bool(re.match(r"""(?:\Z|[\s)\]}"'”’」】〉》，、：。？！:;,!?]|\.(?:\s|\Z))""", after))


def _restore_text_with_hits(
    text: str,
    restore_map: Mapping[str, str],
    *,
    protected_ranges: Sequence[tuple[int, int]] = (),
    left_context: str = "",
) -> tuple[str, int]:
    if not text:
        return text, 0
    if not left_context and not protected_ranges and text.lstrip().startswith(("{", "[")):
        if json_value_ranges(text) is not None:
            return _restore_arguments_with_hits(text, restore_map, protect_ids=True)
        if re.match(r'^\s*(?:\{\s*"|\[\s*[{"\[])', text):
            return text, 0
    compiled: Final = _REGEX_CACHE.get(restore_map)
    if compiled is None:
        return text, 0
    pattern, keys = compiled

    pieces: Final[list[str]] = []  # mutable-ok: builds primary restored string
    step2_protected: Final[list[tuple[int, int]]] = []  # mutable-ok: protects already-restored and excluded spans
    cursor = 0  # rebind-ok: tracks input offset across primary regex matches
    out_len = 0  # rebind-ok: tracks output offset across primary regex matches
    hits = 0  # rebind-ok: counts total primary and contextual tail replacements

    for match in pattern.finditer(text):
        m_start, m_end = match.start(), match.end()
        idx = match.lastindex
        if idx is None or overlaps_ranges(m_start, m_end, protected_ranges):
            continue
        key = keys[idx - 1]
        if (
            "@" in key
            and _is_embedded_alias(match, key, left_context)
            and not _is_emphasized_email(match, left_context)
        ):
            continue
        gap = text[cursor:m_start]
        if protected_ranges:
            _shift_ranges_in_gap(protected_ranges, cursor, m_start, out_len - cursor, step2_protected)
        pieces.append(gap)
        out_len += len(gap)
        repl = restore_map[key]
        pieces.append(repl)
        step2_protected.append((out_len, out_len + len(repl)))
        out_len += len(repl)
        cursor = m_end
        hits += 1

    if protected_ranges:
        _shift_ranges_in_gap(protected_ranges, cursor, len(text), out_len - cursor, step2_protected)
    pieces.append(text[cursor:])
    step1_text: Final = "".join(pieces) if hits else text

    tail_map: Final = _derive_tail_map(restore_map)
    tail_pattern: Final = _TAIL_REGEX_CACHE.get(tuple(sorted(tail_map)))
    tail_hits = 0  # rebind-ok: counts contextual tail replacements

    def replace_tail(match: re.Match[str]) -> str:
        nonlocal tail_hits
        if overlaps_ranges(match.start(), match.end(), step2_protected):
            return match.group(0)
        preceding: Final = (left_context + step1_text[: match.start()])[-_TAIL_CONTEXT_WINDOW:]
        if _TAIL_CUE_SUFFIX_RE.search(preceding) is None:
            return match.group(0)
        tail_hits += 1  # rebind-ok: increments contextual tail hit counter
        return tail_map[match.group(0)]

    step2_text: Final = tail_pattern.sub(replace_tail, step1_text) if tail_pattern else step1_text
    final_text, spoken_hits = _restore_spoken_phones(step2_text, restore_map, step2_protected, left_context)
    return final_text, hits + tail_hits + spoken_hits


def _tail_stream_holdback(text: str, left_context: str, restore_map: Mapping[str, str]) -> int:
    if not text:
        return 0
    tail_map: Final = _derive_tail_map(restore_map)
    if not tail_map:
        return 0
    max_probe: Final = min(4, len(text))
    for k in range(max_probe, 0, -1):
        suffix = text[-k:]
        if not any(key.startswith(suffix) for key in tail_map):
            continue
        prev_char = text[-k - 1] if len(text) > k else (left_context[-1] if left_context else "")
        if prev_char and _ASCII_ALNUM_RE.fullmatch(prev_char):
            continue
        preceding = (left_context + text[:-k])[-_TAIL_CONTEXT_WINDOW:]
        if _TAIL_CUE_SUFFIX_RE.search(preceding) is not None:
            return k
    return 0


def restore_sensitive_text(
    text: str,
    restore_map: Mapping[str, str],
    *,
    protected_ranges: Sequence[tuple[int, int]] = (),
    left_context: str = "",
    allow_bare_tail: bool = False,
) -> str:
    whole_reply: Final = not left_context and not protected_ranges
    if allow_bare_tail and whole_reply and re.fullmatch(r"\s*[0-9]{4}\s*", text):
        digits: Final = text.strip()
        original: Final = _derive_tail_map(restore_map).get(digits)
        if original:
            return text.replace(digits, original)
    restored, _ = _restore_text_with_hits(
        text,
        restore_map,
        protected_ranges=protected_ranges,
        left_context=left_context,
    )
    return restored


def count_restore_hits(text: object, restore_map: Mapping[str, str], *, left_context: str = "") -> int:
    if not isinstance(text, str) or not text:
        return 0
    _, hits = _restore_text_with_hits(text, restore_map, left_context=left_context)
    return hits


_STRUCTURAL_FIELD: Final = re.compile(r'"(?:[a-z0-9_]*_)?(?:id|index|page|page_number)"\s*:\s*$', re.I)


def _restore_arguments_with_hits(
    arguments: str, restore: Mapping[str, str], *, protect_ids: bool = False
) -> tuple[str, int]:
    compiled: Final = _REGEX_CACHE.get(restore)
    if compiled is None:
        return arguments, 0
    pattern, keys = compiled
    hits = 0  # rebind-ok: count only literal aliases in complete JSON string values

    def replace(match: re.Match[str]) -> str:
        nonlocal hits
        if match.lastindex is None:
            return match[0]
        key: Final = keys[match.lastindex - 1]
        if _is_embedded_alias(match, key):
            return match[0]
        hits += 1  # rebind-ok: tally authorized matches independently of JSON escaping
        return restore[key]

    # Decode only values. Keep keys, number precision and incomplete JSON verbatim.
    pieces: Final[list[str]] = []  # mutable-ok: assemble disjoint JSON edits
    cursor = 0  # rebind-ok: end of the last edited string
    for start, end in json_value_ranges(arguments) or ():
        if protect_ids and _STRUCTURAL_FIELD.search(arguments, max(0, start - 160), start - 1):
            continue
        value = json_loaded(arguments[start - 1 : end + 1])
        if isinstance(value, str):
            restored = pattern.sub(replace, value)
            if restored != value:
                pieces.extend((arguments[cursor : start - 1], json.dumps(restored, ensure_ascii=False)))
                cursor = end + 1
    return ("".join((*pieces, arguments[cursor:])) if pieces else arguments), hits


def restore_arguments(arguments: str, restore: Mapping[str, str]) -> str:
    return _restore_arguments_with_hits(arguments, restore)[0]


def _declared(name: object, tool_names: frozenset[str] | None) -> bool:
    return tool_names is None or (isinstance(name, str) and bool(name) and name in tool_names)


def chat_argument_edits(
    message: object, tool_restore: Mapping[str, str], tool_names: frozenset[str] | None = None
) -> Iterator[tuple[object, str, str]]:
    if not tool_restore:
        return
    for call in object_items(get_container_field(message, "tool_calls")):
        function = get_container_field(call, "function")
        arguments = get_container_field(function, "arguments")
        if isinstance(arguments, str) and _declared(get_container_field(function, "name"), tool_names):
            raw = restore_arguments(arguments, tool_restore)
            if raw != arguments:
                yield function, "arguments", raw


def _restore_field(field_name: str, value: str, restore: Mapping[str, str]) -> tuple[str, int]:
    if field_name == "arguments":
        return _restore_arguments_with_hits(value, restore)
    return _restore_text_with_hits(value, restore)


def get_container_field(container: object, field_name: str) -> object:
    mapping: Final = as_str_mapping(container)
    if mapping is not None:
        return mapping.get(field_name)
    return getattr(container, field_name, None)


def set_container_field(container: object, field_name: str, value: object) -> bool:
    try:
        if is_str_keyed_dict(container):
            container[field_name] = value  # rebind-ok: mutates response container field in place
        else:
            setattr(container, field_name, value)
    except (AttributeError, TypeError, ValueError):
        return False
    else:
        return True


_MISSING_ATTR: Final = object()


def _read_object_attr(source: object, field_name: str) -> object:
    try:
        return getattr(source, field_name, _MISSING_ATTR)
    except (AttributeError, TypeError, ValueError):
        return _MISSING_ATTR


def _is_trackable_container(value: object) -> bool:
    return isinstance(value, (dict, list)) or hasattr(value, "__dict__")


def _allow_tool_restore(restore_map: Mapping[str, str]) -> bool:
    return bool(getattr(restore_map, "allow_tool_restore", True))


def _is_unauthorized_tool_argument_field(
    container: object,
    field_name: str,
    restore_map: Mapping[str, str],
) -> bool:
    if _allow_tool_restore(restore_map):
        return False
    if field_name == "arguments":
        return True
    return field_name == "delta" and get_container_field(container, "type") == "response.function_call_arguments.delta"


def _stream_object_field_names(value: object) -> frozenset[str]:
    names: Final[set[str]] = set()  # mutable-ok: collects declared and extra Pydantic fields

    def add_keys(container: object) -> None:
        mapping: Final = as_str_mapping(container)
        if mapping is not None:
            names.update(mapping.keys())

    value_type: Final = type(value)
    class_fields: Final = getattr(value_type, "model_fields", None)
    add_keys(class_fields if class_fields is not None else getattr(value_type, "__fields__", None))
    add_keys(getattr(value, "__pydantic_extra__", None))
    inst_dict: Final = as_str_mapping(getattr(value, "__dict__", None))
    add_keys(inst_dict)
    if inst_dict is not None:
        add_keys(inst_dict.get("model_fields"))
        add_keys(inst_dict.get("__fields__"))
    return frozenset(names)


def _restore_dict_in_place(
    value: dict[str, object],  # mutable-ok: mutates response dict fields in place
    restore_map: Mapping[str, str],
    visited: set[int],  # mutable-ok: cycle guard set
) -> tuple[int, bool, bool]:
    total_hits = 0  # rebind-ok: sums hits across dict fields
    changed = False  # rebind-ok: tracks whether any dict field changed
    finished = value.get("done") is True or value.get("finish_reason") is not None  # rebind-ok: tracks finish signal
    for key, item in list(value.items()):
        if isinstance(item, str):
            if _is_unauthorized_tool_argument_field(value, key, restore_map):
                continue
            restored, hits = _restore_field(key, item, restore_map)
            value[key] = restored  # rebind-ok: mutates response dict field in place
            total_hits += hits
            changed = changed or (restored != item)
        else:
            c_hits, c_changed, c_fin = restore_object_strings_in_place(item, restore_map, visited)
            total_hits += c_hits
            changed = changed or c_changed
            finished = finished or c_fin
    return total_hits, changed, finished


def _restore_list_in_place(
    raw_list: object,
    items: Sequence[object],
    restore_map: Mapping[str, str],
    visited: set[int],  # mutable-ok: cycle guard set
) -> tuple[int, bool, bool]:
    l_hits = 0  # rebind-ok: sums hits across list elements
    l_changed = False  # rebind-ok: tracks whether any list element changed
    l_finished = False  # rebind-ok: tracks finish signal across list elements
    for idx, item in enumerate(items):
        if isinstance(item, str):
            hits = count_restore_hits(item, restore_map)
            restored = restore_sensitive_text(item, restore_map)
            set_item(raw_list, idx, restored)
            l_hits += hits
            l_changed = l_changed or (restored != item)
        else:
            c_hits, c_changed, c_fin = restore_object_strings_in_place(item, restore_map, visited)
            l_hits += c_hits
            l_changed = l_changed or c_changed
            l_finished = l_finished or c_fin
    return l_hits, l_changed, l_finished


def _restore_attrs_in_place(
    value: object,
    restore_map: Mapping[str, str],
    visited: set[int],  # mutable-ok: cycle guard set
) -> tuple[int, bool, bool]:
    o_hits = 0  # rebind-ok: sums hits across object attributes
    o_changed = False  # rebind-ok: tracks whether any object attribute changed
    o_finished = getattr(value, "finish_reason", None) is not None  # rebind-ok: tracks finish signal
    for field_name in _stream_object_field_names(value) | _OBJECT_TEXT_FIELD_FALLBACKS:
        item = _read_object_attr(value, field_name)
        if item is _MISSING_ATTR:
            continue
        if isinstance(item, str):
            if _is_unauthorized_tool_argument_field(value, field_name, restore_map):
                continue
            restored, hits = _restore_field(field_name, item, restore_map)
            if set_container_field(value, field_name, restored):
                o_hits += hits
                o_changed = o_changed or (restored != item)
        else:
            c_hits, c_changed, c_fin = restore_object_strings_in_place(item, restore_map, visited)
            o_hits += c_hits
            o_changed = o_changed or c_changed
            o_finished = o_finished or c_fin
    return o_hits, o_changed, o_finished


def restore_object_strings_in_place(
    value: object,
    restore_map: Mapping[str, str],
    seen: set[int] | None = None,  # mutable-ok: cycle guard across nested response graph
) -> tuple[int, bool, bool]:
    visited: Final[set[int]] = seen if seen is not None else set()  # mutable-ok: cycle guard set
    val_id: Final = id(value)
    if val_id in visited:
        return 0, False, False
    if _is_trackable_container(value):
        visited.add(val_id)
    if is_str_keyed_dict(value):
        return _restore_dict_in_place(value, restore_map, visited)
    items: Final = as_object_list(value)
    if items is not None:
        return _restore_list_in_place(value, items, restore_map, visited)
    if hasattr(value, "__dict__"):
        return _restore_attrs_in_place(value, restore_map, visited)
    return 0, False, False


def choice_has_tool_calls(choice: object) -> bool:
    if get_container_field(choice, "finish_reason") == "tool_calls":
        return True
    for field_name in ("message", "delta"):
        sub = get_container_field(choice, field_name)
        if sub is not None and get_container_field(sub, "tool_calls"):
            return True
    return False


def _get_choice_text_container(choice: object) -> tuple[object | None, str]:
    choice_map: Final = as_str_mapping(choice)
    if choice_map is not None:
        msg: Final = choice_map.get("message")
        msg_map: Final = as_str_mapping(msg)
        if msg_map is not None and isinstance(msg_map.get("content"), str):
            return msg, "content"
        if isinstance(choice_map.get("text"), str):
            return choice, "text"
        return None, ""
    msg_obj: Final = getattr(choice, "message", None)
    if isinstance(getattr(msg_obj, "content", None), str):
        return msg_obj, "content"
    if isinstance(getattr(choice, "text", None), str):
        return choice, "text"
    return None, ""


def detach_response(response: object) -> object:
    try:
        return copy.deepcopy(response)
    except (TypeError, copy.Error):
        return response


def attach_privacy_receipt(response: object, receipt: PrivacyPolicyReceipt) -> None:
    receipt_dict: Final = receipt.to_dict()
    if is_str_keyed_dict(response):
        response["privacy_receipt"] = receipt_dict  # rebind-ok: attaches privacy receipt to response dict
        return
    extra: Final = getattr(response, "model_extra", None)
    if is_str_keyed_dict(extra):
        extra["privacy_receipt"] = receipt_dict
        return
    hidden_params: Final = getattr(response, "_hidden_params", None)
    if is_str_keyed_dict(hidden_params):
        hidden_params["privacy_receipt"] = receipt_dict


def restore_response(response: object, restore_map: Mapping[str, str], hook_name: str) -> object:
    choices: Final = object_items(get_container_field(response, "choices"))
    if choices:
        restored_choices = 0  # rebind-ok: counts modified choices
        total_hits = 0  # rebind-ok: counts total fake->real replacements
        for choice in choices:
            message = get_container_field(choice, "message")
            calls = get_container_field(message, "tool_calls")
            edits = tuple(chat_argument_edits(message, restore_map)) if _allow_tool_restore(restore_map) else ()
            for target, key, replacement in edits:
                set_container_field(target, key, replacement)
            c_hits, c_changed, _ = (
                restore_object_strings_in_place(choice, restore_map, {id(calls)})
                if not isinstance(restore_map, RestoreMap) or restore_map.allow_ui_restore
                else (0, False, False)
            )
            total_hits += c_hits + len(edits)
            if c_changed or edits:
                restored_choices += 1
        verbose_proxy_logger.info(
            "[LocalPresidio Restore Done] hook=%s | choices=%d | restored_choices=%d | total_hits=%d",
            hook_name,
            len(choices),
            restored_choices,
            total_hits,
        )
        return response

    if isinstance(restore_map, RestoreMap) and not restore_map.allow_ui_restore:
        return response
    hits, changed, _ = restore_object_strings_in_place(response, restore_map)
    if hits or changed:
        verbose_proxy_logger.info(
            "[LocalPresidio Restore Done] hook=%s | choices=0 | changed=%s | total_hits=%d",
            hook_name,
            changed,
            hits,
        )
    return response


def _append_notice_non_chat(response: object, notice: str) -> bool:
    output_items: Final = object_items(get_container_field(response, "output"))
    if output_items:
        has_tool: Final = any(
            get_container_field(item, "type") in {"function_call", "custom_tool_call"} for item in output_items
        )
        if has_tool:
            return False
        for item in reversed(output_items):
            content_list = object_items(get_container_field(item, "content"))
            for part in reversed(content_list):
                text_val = get_container_field(part, "text")
                if isinstance(text_val, str):
                    return set_container_field(part, "text", text_val + notice)
            text_val = get_container_field(item, "text")
            if isinstance(text_val, str):
                return set_container_field(item, "text", text_val + notice)
        return False

    content_blocks: Final = object_items(get_container_field(response, "content"))
    if content_blocks:
        stop_reason: Final = get_container_field(response, "stop_reason")
        if stop_reason == "tool_use" or any(get_container_field(b, "type") == "tool_use" for b in content_blocks):
            return False
        for block in reversed(content_blocks):
            if get_container_field(block, "type") in {None, "text"}:
                text_val = get_container_field(block, "text")
                if isinstance(text_val, str):
                    return set_container_field(block, "text", text_val + notice)
    return False


def append_notice_to_response(response: object, restore_map: RestoreMap) -> None:
    if not (restore_map.notice or restore_map.privacy_notice):
        return
    choices: Final = object_items(get_container_field(response, "choices"))
    if restore_map.privacy_notice:
        if len(choices) == 1 and not choice_has_tool_calls(choices[0]):
            set_container_field(response, "privacy_notice", restore_map.privacy_notice)
        return
    if not choices:
        _append_notice_non_chat(response, restore_map.notice)
        return
    if choice_has_tool_calls(choices[0]):
        return
    container, field_name = _get_choice_text_container(choices[0])
    if container is None:
        return
    current: Final = str(get_container_field(container, field_name) or "")
    set_container_field(container, field_name, current + restore_map.notice)


def append_notice_to_stream_chunk(response: object, restore_map: RestoreMap) -> None:
    if not restore_map.notice:
        return
    choices: Final = object_items(get_container_field(response, "choices"))
    for choice in choices:
        if get_container_field(choice, "finish_reason") is None or choice_has_tool_calls(choice):
            continue
        delta = get_container_field(choice, "delta")
        if delta is None:
            continue
        current = str(get_container_field(delta, "content") or "")
        set_container_field(delta, "content", current + restore_map.notice)
        return


def _scan_fake_suffix_lengths(text: str, restore_map: Mapping[str, str]) -> tuple[int, int, int]:
    normalized: Final = _lower_email_domain(text)

    def ends_with(prefix: str) -> bool:
        return (normalized if "@" in prefix else text).endswith(prefix)

    max_len = 0  # rebind-ok: tracks longest partial prefix match at end of text
    longest_complete = 0  # rebind-ok: tracks longest complete fake value suffix
    longest_boundary_complete = 0  # rebind-ok: tracks complete token requiring right-boundary check
    for fake_val in restore_map:
        core = _lower_email_domain(fake_val.strip())
        if ends_with(core):
            longest_complete = max(longest_complete, len(core))
            if "@" in core or restore_key_needs_right_boundary(core):
                longest_boundary_complete = max(longest_boundary_complete, len(core))
        if restore_key_allows_bare_possessive_s(core) and text.endswith(core + "s"):
            longest_boundary_complete = max(longest_boundary_complete, len(core) + 1)
        for prefix_len in range(1, len(core)):
            if prefix_len > max_len and ends_with(core[:prefix_len]):
                max_len = prefix_len
    return max_len, longest_complete, longest_boundary_complete


def longest_fake_prefix_suffix(text: str, restore_map: Mapping[str, str]) -> int:
    max_len, longest_complete, longest_boundary_complete = _scan_fake_suffix_lengths(text, restore_map)

    def with_left_context(length: int) -> int:
        start_pos: Final = len(text) - length
        return length + 1 if start_pos > 0 and is_latin_token_char(text[start_pos - 1]) else length

    def with_boundary_evidence(length: int, *, include_left_context: bool = True) -> int:
        safe_end: Final = len(text) - length
        expanded_len = length  # rebind-ok: expands holdback if preceding token awaits boundary check
        expanded = False  # rebind-ok: records whether expansion occurred
        for fake_val in restore_map:
            core = fake_val.strip()
            if restore_key_needs_right_boundary(core) and text[:safe_end].endswith(core):
                expanded_len += len(core)
                expanded = True
                break
        if include_left_context or expanded:
            return with_left_context(expanded_len)
        return expanded_len

    if longest_boundary_complete:
        return max(
            with_boundary_evidence(max_len) if max_len else 0,
            with_boundary_evidence(longest_boundary_complete),
        )
    if longest_complete > max_len:
        return 0
    if max_len:
        return with_boundary_evidence(max_len)
    if text and is_latin_token_char(text[-1]):
        return with_boundary_evidence(1, include_left_context=False)
    return 0


_TERMINAL_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "message_delta",
        "message_stop",
        "content_block_stop",
        "response.completed",
        "response.done",
        "response.output_text.done",
        "response.function_call_arguments.done",
        "response.output_item.done",
    }
)


def _mapping_has_terminal_field(mapping: Mapping[str, object]) -> bool:
    if mapping.get("done") is True or mapping.get("finish_reason") is not None:
        return True
    if mapping.get("stop_reason") is not None:
        return True
    ev_type: Final = mapping.get("type")
    return isinstance(ev_type, str) and ev_type in _TERMINAL_EVENT_TYPES


def _object_has_terminal_field(value: object) -> bool:
    if getattr(value, "done", False) is True or getattr(value, "finish_reason", None) is not None:
        return True
    if getattr(value, "stop_reason", None) is not None:
        return True
    ev_type: Final = getattr(value, "type", None)
    return isinstance(ev_type, str) and ev_type in _TERMINAL_EVENT_TYPES


def stream_has_finish_signal(value: object, seen: set[int] | None = None) -> bool:  # mutable-ok: cycle guard
    visited: Final[set[int]] = seen if seen is not None else set()  # mutable-ok: cycle guard set
    val_id: Final = id(value)
    if val_id in visited:
        return False
    if _is_trackable_container(value):
        visited.add(val_id)
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        if _mapping_has_terminal_field(mapping):
            return True
        return any(stream_has_finish_signal(item, visited) for item in mapping.values() if not isinstance(item, str))
    items: Final = as_object_list(value)
    if items is not None:
        return any(stream_has_finish_signal(item, visited) for item in items if not isinstance(item, str))
    if hasattr(value, "__dict__"):
        if _object_has_terminal_field(value):
            return True
        for field_name in _stream_object_field_names(value):
            item = _read_object_attr(value, field_name)
            if item is not _MISSING_ATTR and not isinstance(item, str) and stream_has_finish_signal(item, visited):
                return True
    return False


def _raw_stream_has_finish_signal(raw: str) -> bool:
    if "data: [DONE]" in raw:
        return True
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload = stripped[5:].lstrip()
        if payload == "[DONE]":
            return True
        if not payload:
            continue
        try:
            parsed = json_loaded(payload)
        except ValueError:
            continue
        if stream_has_finish_signal(parsed):
            return True
    try:
        return stream_has_finish_signal(json_loaded(raw))
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _Tool:
    name: StringIO = field(default_factory=StringIO)
    arguments: StringIO = field(default_factory=StringIO)


@dataclass(frozen=True, slots=True)
class ChatToolBuffer:
    """One choice's parallel calls. Parse JSON only once all argument fragments have arrived."""

    calls: defaultdict[int, _Tool] = field(  # mutable-ok: accumulate interleaved fragments by tool index
        default_factory=lambda: defaultdict[int, _Tool](_Tool)
    )

    def collect(self, delta: object) -> None:
        tools: Final = self.calls
        for call in object_items(get_container_field(delta, "tool_calls")):
            index = get_container_field(call, "index")
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < MAX_TOOL_CALLS:
                continue
            tool = tools[index]
            if tool.arguments.closed:
                continue
            function = get_container_field(call, "function")
            name = get_container_field(function, "name")
            fragment = name if isinstance(name, str) else ""
            value = get_container_field(function, "arguments")
            args = value if isinstance(value, str) else ""
            used = sum(t.arguments.tell() for t in tools.values() if not t.arguments.closed)
            limit = min(MAX_ARGUMENT_CHARS - tool.arguments.tell(), MAX_CHAT_CHARS - used)
            if len(args) > limit or tool.name.tell() + len(fragment) > 64:
                # Once an argument exceeds the chat limits, replay it verbatim and pass subsequent fragments through.
                set_container_field(function, "arguments", tool.arguments.getvalue() + args)
                tool.arguments.close()
                tool.name.close()
                continue
            tool.name.write(fragment)
            if args:
                tool.arguments.write(args)
                set_container_field(function, "arguments", "")

    def finish(
        self, restore: Mapping[str, str], tool_names: frozenset[str] | None = None
    ) -> tuple[Mapping[int, str], Mapping[int, str]]:
        tools: Final = self.calls
        original: Final = {
            i: t.arguments.getvalue() for i, t in tools.items() if not t.arguments.closed and t.arguments.tell()
        }
        converted: Final = {
            i: restore_arguments(args, restore) if _declared(tools[i].name.getvalue(), tool_names) else args
            for i, args in original.items()
        }
        tools.clear()
        return original, converted


@dataclass(slots=True)
class StreamRestoreState:
    restore_map: RestoreMap
    buffers: dict[str, str] = field(default_factory=dict)  # mutable-ok: per-field cross-chunk holdback buffer
    tail_contexts: dict[str, str] = field(default_factory=dict)  # mutable-ok: per-field emitted tail context window
    has_tool_calls: bool = False
    notice_sent: bool = False
    chunks: int = 0
    hits: int = 0
    changed_chunks: int = 0
    responses_tool_indexes: dict[str, int] = field(default_factory=dict)  # mutable-ok: Responses API tool index map
    responses_argument_streamed: set[str] = field(default_factory=set)  # mutable-ok: tracks streamed tool keys
    last_chunk_kind: str = ""
    tool_buffers: dict[int, ChatToolBuffer] = field(default_factory=dict)  # mutable-ok: isolate streaming choices

    def attach_notice(self, chunk: object) -> bool:
        if not self.restore_map.privacy_notice or not self.restore_map.allow_ui_restore or self.notice_sent:
            return False
        choices: Final = object_items(get_container_field(chunk, "choices"))
        if any(choice_has_tool_calls(choice) for choice in choices):
            self.has_tool_calls = True
        if self.has_tool_calls or len(choices) != 1 or get_container_field(choices[0], "finish_reason") != "stop":
            return False
        self.notice_sent = set_container_field(chunk, "privacy_notice", self.restore_map.privacy_notice)
        return self.notice_sent

    def _chat_tools(self, choices: Sequence[object]) -> None:
        if not self.restore_map or not self.restore_map.allow_tool_restore:
            return
        for position, choice in enumerate(choices):
            index = get_container_field(choice, "index")
            key = index if isinstance(index, int) else position
            delta = get_container_field(choice, "delta")
            if get_container_field(delta, "tool_calls"):
                self.tool_buffers.setdefault(key, ChatToolBuffer()).collect(delta)
            if get_container_field(choice, "finish_reason") is not None and key in self.tool_buffers:
                _, arguments = self.tool_buffers.pop(key).finish(self.restore_map)
                for i, args in arguments.items():
                    _ensure_standard_tool_delta({"choices": [choice]}, i, args)

    def _passthrough_chunk(self, chunk: object) -> tuple[object, bool]:
        self.chunks += 1
        if isinstance(chunk, bytes):
            self.last_chunk_kind = "bytes"
            return chunk, _raw_stream_has_finish_signal(chunk.decode("utf-8", errors="replace"))
        if isinstance(chunk, str):
            self.last_chunk_kind = "str"
            return chunk, _raw_stream_has_finish_signal(chunk)
        return chunk, stream_has_finish_signal(chunk)

    def process_chunk(self, chunk: object) -> tuple[object, bool]:
        restored, finished = self._process_chunk(chunk)
        if finished and (self.tool_buffers or any(_CHAT_TAIL.match(path) for path in self.buffers)):
            return restored, False
        return restored, finished

    def _process_chunk(self, chunk: object) -> tuple[object, bool]:
        choices: Final = object_items(get_container_field(chunk, "choices"))
        self._chat_tools(choices)
        if not self.restore_map.allow_ui_restore:
            return self._passthrough_chunk(chunk)
        if isinstance(chunk, bytes):
            self.last_chunk_kind = "bytes"
            decoded: Final = chunk.decode("utf-8", errors="replace")
            restored_str, b_hits, b_changed, b_fin = _restore_raw_sse_or_json_str(
                decoded,
                self.restore_map,
                buffers=self.buffers,
                tail_contexts=self.tail_contexts,
                flush=False,
                state=self,
            )
            self.chunks += 1
            self.hits += b_hits
            if b_changed:
                self.changed_chunks += 1
            return restored_str.encode("utf-8"), b_fin
        if isinstance(chunk, str):
            self.last_chunk_kind = "str"
            restored_s, s_hits, s_changed, s_fin = _restore_raw_sse_or_json_str(
                chunk,
                self.restore_map,
                buffers=self.buffers,
                tail_contexts=self.tail_contexts,
                flush=False,
                state=self,
            )
            self.chunks += 1
            self.hits += s_hits
            if s_changed:
                self.changed_chunks += 1
            return restored_s, s_fin

        if choices:
            self.last_chunk_kind = "chat"
        elif get_container_field(chunk, "type") in {"content_block_delta", "message_delta"}:
            self.last_chunk_kind = "anthropic"
        elif isinstance(get_container_field(chunk, "type"), str):
            self.last_chunk_kind = "responses"
        if any(choice_has_tool_calls(c) for c in choices):
            self.has_tool_calls = True

        finished: Final = stream_has_finish_signal(chunk)
        walk_ctx: Final = _StreamWalkContext(
            restore_map=self.restore_map,
            buffers=self.buffers,
            tail_contexts=self.tail_contexts,
            # Chat tool arguments have a distinct policy. Never rewrite their JSON as display text.
            seen={id(get_container_field(get_container_field(c, "delta"), "tool_calls")) for c in choices},
            flush=finished,
        )
        hits, changed = _restore_buffered_fields(chunk, walk_ctx)
        if _bridge_responses_tool_events(
            chunk,
            self.restore_map.allow_tool_restore,
            self.responses_tool_indexes,
            self.responses_argument_streamed,
        ):
            self.has_tool_calls = True

        self.chunks += 1
        self.hits += hits
        if changed:
            self.changed_chunks += 1
        if finished and not self.has_tool_calls:
            self.attach_notice(chunk)
            append_notice_to_stream_chunk(chunk, self.restore_map)
        return chunk, finished

    def flush_remaining(self) -> tuple[object, ...]:
        if not self.buffers and not self.tool_buffers:
            return ()
        emitted: Final[list[object]] = []  # mutable-ok: builds tail delta chunks on stream end
        for index, buffer in self.tool_buffers.items():
            _, arguments = buffer.finish(self.restore_map)
            if arguments:
                calls = [{"index": i, "function": {"arguments": args}} for i, args in arguments.items()]
                emitted.append({"choices": [{"index": index, "delta": {"tool_calls": calls}}]})
        self.tool_buffers.clear()
        for path, tail in list(self.buffers.items()):
            self.buffers.pop(path, None)
            if not tail:
                continue
            prev_ctx = self.tail_contexts.pop(path, "")
            restored_tail, tail_hits = _restore_text_with_hits(tail, self.restore_map, left_context=prev_ctx)
            if restored_tail != tail:
                self.hits += tail_hits
            chat_tail = _chat_tail_chunk(path, restored_tail, self.last_chunk_kind)
            if chat_tail is not None:
                emitted.append(chat_tail)
            elif self.last_chunk_kind == "bytes":
                payload = json.dumps(
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": restored_tail}},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                emitted.append(f"data: {payload}\n\n".encode())
            elif self.last_chunk_kind == "str":
                emitted.append(restored_tail)
            elif self.last_chunk_kind == "anthropic":
                emitted.append({"type": "content_block_delta", "delta": {"type": "text_delta", "text": restored_tail}})
            elif self.last_chunk_kind == "responses":
                emitted.append({"type": "response.output_text.delta", "delta": restored_tail})
        return tuple(emitted)


_CHAT_TAIL: Final = re.compile(r"(?:sse(?:\[\d+\])?\.)?choices\[(\d+)\]\.(.+)")


def _chat_tail_chunk(path: str, text: str, kind: str) -> object | None:
    match: Final = _CHAT_TAIL.fullmatch(path)
    if match is None:
        return None
    fields: Final = match[2].split(".")
    value: object = text  # rebind-ok: rebuild the original nested field from its innermost leaf
    for field_name in reversed(fields[1:]):
        value = {field_name: value}
    event: Final = {"choices": [{"index": int(match[1]), fields[0]: value}]}
    if kind not in {"str", "bytes"}:
        return event
    frame: Final = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    return frame.encode() if kind == "bytes" else frame


def _safe_path_component(value: object) -> str:
    text: Final = str(value)
    return text if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", text) else "<key>"


def stream_holdback(text: str, left_context: str, restore_map: Mapping[str, str]) -> int:
    if not left_context and text.lstrip().startswith(("{", "[")):
        return len(text)
    base: Final = max(
        longest_fake_prefix_suffix(text, restore_map), _tail_stream_holdback(text, left_context, restore_map)
    )
    # Keep up to 16 words (each at most 5 letters plus 4 separators) to reject longer numbers.
    spoken: Final = _SPOKEN_PREFIX.search(text, max(0, len(text) - (4 + 16 * 9)))
    hold: Final = max(base, len(spoken[0])) if spoken and any(key.startswith("+") for key in restore_map) else base
    end: Final = len(text) - hold
    if "@" not in text or not end:
        return hold
    # A pending character may extend the address, including after a period.
    punctuation: Final = end - int(text[end - 1] == ".")
    domain_end: Final = len(text[:punctuation].removesuffix("_").removesuffix("_"))
    normalized: Final = _lower_email_domain(text[:domain_end])
    longest: Final = max(
        (len(key) for key in restore_map if "@" in key and normalized.endswith(_lower_email_domain(key))), default=0
    )
    return len(text) - domain_end + longest if longest else hold


def _restore_streaming_segment(
    text: str,
    restore_map: Mapping[str, str],
    field_path: str,
    buffers: dict[str, str],  # mutable-ok: cross-chunk buffer mutated per path
    *,
    tail_contexts: dict[str, str] | None = None,  # mutable-ok: tracks recent emitted left context per path
    flush: bool = False,
) -> tuple[str, int, bool]:
    combined: Final = buffers.get(field_path, "") + text
    left_ctx: Final = tail_contexts.get(field_path, "") if tail_contexts is not None else ""
    hold_len: Final = 0 if flush else stream_holdback(combined, left_ctx, restore_map)
    safe_text: Final = combined[:-hold_len] if hold_len else combined
    if hold_len:
        buffers[field_path] = combined[-hold_len:]  # rebind-ok: updates per-field stream holdback buffer
    else:
        buffers.pop(field_path, None)
    restored, hits = _restore_text_with_hits(safe_text, restore_map, left_context=left_ctx)
    if tail_contexts is not None and restored:
        tail_contexts[field_path] = (left_ctx + restored)[-_TAIL_CONTEXT_WINDOW:]  # rebind-ok: updates stream context
    return restored, hits, restored != text


@dataclass(frozen=True, slots=True)
class _StreamWalkContext:
    restore_map: Mapping[str, str]
    buffers: dict[str, str]  # mutable-ok: shared per-stream field holdback map
    seen: set[int]  # mutable-ok: cycle detection set
    flush: bool
    tail_contexts: dict[str, str] = field(default_factory=dict)  # mutable-ok: per-field emitted tail context window


def _restore_buffered_dict(
    value: dict[str, object],  # mutable-ok: mutates stream chunk dict fields in place
    ctx: _StreamWalkContext,
    eff_path: str,
) -> tuple[int, bool]:
    d_hits = 0  # rebind-ok: sums hits across dict fields
    d_changed = False  # rebind-ok: tracks whether any dict field changed
    for key, item in list(value.items()):
        comp = _safe_path_component(key)
        child_path = f"{eff_path}.{comp}" if eff_path else comp
        if isinstance(item, str) and key in _STREAM_TEXT_FIELD_NAMES:
            if _is_unauthorized_tool_argument_field(value, key, ctx.restore_map):
                continue
            restored, hits, f_changed = _restore_streaming_segment(
                item,
                ctx.restore_map,
                child_path,
                ctx.buffers,
                tail_contexts=ctx.tail_contexts,
                flush=ctx.flush,
            )
            if f_changed:
                value[key] = restored  # rebind-ok: mutates stream chunk dict field in place
            d_hits += hits
            d_changed = d_changed or f_changed
        elif not isinstance(item, str):
            c_hits, c_changed = _restore_buffered_fields(item, ctx, child_path, key)
            d_hits += c_hits
            d_changed = d_changed or c_changed
    return d_hits, d_changed


def _restore_buffered_list(
    raw_list: object,
    items: Sequence[object],
    ctx: _StreamWalkContext,
    eff_path: str,
    inherited_field: str,
) -> tuple[int, bool]:
    l_hits = 0  # rebind-ok: sums hits across list elements
    l_changed = False  # rebind-ok: tracks whether any list element changed
    for idx, item in enumerate(items):
        eff_idx = (
            s_idx
            if inherited_field in {"choices", "tool_calls"}
            and isinstance((s_idx := get_container_field(item, "index")), int)
            else idx
        )
        child_path = f"{eff_path}[{eff_idx}]"
        if isinstance(item, str) and inherited_field in _STREAM_TEXT_FIELD_NAMES:
            if not _allow_tool_restore(ctx.restore_map) and inherited_field == "arguments":
                continue
            restored, hits, f_changed = _restore_streaming_segment(
                item,
                ctx.restore_map,
                child_path,
                ctx.buffers,
                tail_contexts=ctx.tail_contexts,
                flush=ctx.flush,
            )
            if f_changed:
                set_item(raw_list, idx, restored)
            l_hits += hits
            l_changed = l_changed or f_changed
        elif not isinstance(item, str):
            child_ctx = _finish_choice(item, ctx, child_path) if ctx.flush and inherited_field == "choices" else ctx
            c_hits, c_changed = _restore_buffered_fields(item, child_ctx, child_path, inherited_field)
            l_hits += c_hits
            l_changed = l_changed or c_changed
    return l_hits, l_changed


def _finish_choice(choice: object, ctx: _StreamWalkContext, path: str) -> _StreamWalkContext:
    if get_container_field(choice, "finish_reason") is None:
        return replace(ctx, flush=False)
    # An empty finish delta must release only this choice's outstanding fields, including non-display text.
    prefix: Final = f"{path}.delta."
    for pending in ctx.buffers:
        if not pending.startswith(prefix):
            continue
        field_name = pending[len(prefix) :]
        if field_name in _STREAM_TEXT_FIELD_NAMES:
            delta = _get_or_init_delta(choice)
            if delta is not None and get_container_field(delta, field_name) is None:
                set_container_field(delta, field_name, "")
    return ctx


def _restore_buffered_attrs(
    value: object,
    ctx: _StreamWalkContext,
    eff_path: str,
) -> tuple[int, bool]:
    o_hits = 0  # rebind-ok: sums hits across object attributes
    o_changed = False  # rebind-ok: tracks whether any object attribute changed
    for field_name in _stream_object_field_names(value):
        item = _read_object_attr(value, field_name)
        if item is _MISSING_ATTR:
            continue
        comp = _safe_path_component(field_name)
        child_path = f"{eff_path}.{comp}" if eff_path else comp
        if isinstance(item, str) and field_name in _STREAM_TEXT_FIELD_NAMES:
            if _is_unauthorized_tool_argument_field(value, field_name, ctx.restore_map):
                continue
            restored, hits, f_changed = _restore_streaming_segment(
                item,
                ctx.restore_map,
                child_path,
                ctx.buffers,
                tail_contexts=ctx.tail_contexts,
                flush=ctx.flush,
            )
            if f_changed and set_container_field(value, field_name, restored):
                o_changed = True
            o_hits += hits
        elif not isinstance(item, str):
            c_hits, c_changed = _restore_buffered_fields(item, ctx, child_path, field_name)
            o_hits += c_hits
            o_changed = o_changed or c_changed
    return o_hits, o_changed


def _restore_buffered_fields(
    value: object,
    ctx: _StreamWalkContext,
    path: str = "",
    inherited_field: str = "",
) -> tuple[int, bool]:
    val_id: Final = id(value)
    if val_id in ctx.seen:
        return 0, False
    if _is_trackable_container(value):
        ctx.seen.add(val_id)

    out_idx: Final = (
        get_container_field(value, "output_index")
        if get_container_field(value, "type") == "response.function_call_arguments.delta"
        else None
    )
    eff_path: Final = f"{path}[{out_idx}]" if isinstance(out_idx, int) else path

    if is_str_keyed_dict(value):
        return _restore_buffered_dict(value, ctx, eff_path)
    items: Final = as_object_list(value)
    if items is not None:
        return _restore_buffered_list(value, items, ctx, eff_path, inherited_field)
    if hasattr(value, "__dict__"):
        return _restore_buffered_attrs(value, ctx, eff_path)
    return 0, False


def _collect_responses_events(
    value: object,
    events: list[object],  # mutable-ok: collects embedded Responses API events
    seen: set[int],  # mutable-ok: cycle detection set
) -> None:
    val_id: Final = id(value)
    if val_id in seen:
        return
    if _is_trackable_container(value):
        seen.add(val_id)
    ev_type: Final = get_container_field(value, "type")
    if isinstance(ev_type, str) and ev_type.startswith("response."):
        events.append(value)
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        for item in mapping.values():
            if not isinstance(item, str):
                _collect_responses_events(item, events, seen)
        return
    items: Final = as_object_list(value)
    if items is not None:
        for item in items:
            if not isinstance(item, str):
                _collect_responses_events(item, events, seen)
        return
    if hasattr(value, "__dict__"):
        for field_name in _stream_object_field_names(value):
            item = _read_object_attr(value, field_name)
            if item is not _MISSING_ATTR and not isinstance(item, str):
                _collect_responses_events(item, events, seen)


class _AppendableObjectSeq(Protocol):
    def __iter__(self) -> Iterator[object]: ...

    def append(self, value: object, /) -> None: ...


def _get_or_init_delta(choice: object) -> object | None:
    existing: Final = get_container_field(choice, "delta")
    if existing is not None:
        return existing
    created: Final[dict[str, object]] = {}  # mutable-ok: synthesized delta dict attached to choice
    return created if set_container_field(choice, "delta", created) else None


def _get_or_init_tool_calls(delta: object) -> _AppendableObjectSeq | None:
    raw_tc: Final = get_container_field(delta, "tool_calls")
    if raw_tc is None:
        created: Final[list[object]] = []  # mutable-ok: synthesized tool_calls list attached to delta
        return created if set_container_field(delta, "tool_calls", created) else None
    if has_attributes(raw_tc, _AppendableObjectSeq, "append") and not isinstance(raw_tc, (str, bytes, Mapping)):
        return raw_tc
    if not isinstance(raw_tc, (str, bytes, Mapping)):
        seq_items: Final = object_items(raw_tc)
        if seq_items:
            converted: Final[list[object]] = list(seq_items)  # mutable-ok: converts sequence to writable list on delta
            return converted if set_container_field(delta, "tool_calls", converted) else None
    return None


def _find_matching_tool_call(tool_calls: Iterable[object], tool_index: int) -> object | None:
    for pos, tc in enumerate(tool_calls):
        cur_idx = get_container_field(tc, "index")
        if (pos if cur_idx is None else cur_idx) == tool_index:
            return tc
    return None


def _get_or_init_tool_function(target: object) -> object | None:
    existing_fn: Final = get_container_field(target, "function")
    if existing_fn is not None:
        return existing_fn
    new_fn: Final[dict[str, object]] = {}  # mutable-ok: synthesized function dict attached to tool_call
    return new_fn if set_container_field(target, "function", new_fn) else None


def _ensure_standard_tool_delta(
    response: object,
    tool_index: int,
    arguments: str,
    call_id: str = "",
    function_name: str = "",
) -> str:
    choices: Final = object_items(get_container_field(response, "choices"))
    if not choices:
        return "failed"
    delta: Final = _get_or_init_delta(choices[0])
    if delta is None:
        return "failed"
    tool_calls: Final = _get_or_init_tool_calls(delta)
    if tool_calls is None:
        return "failed"

    target: Final = _find_matching_tool_call(tool_calls, tool_index)
    if target is not None:
        fn_obj: Final = _get_or_init_tool_function(target)
        if fn_obj is None:
            return "failed"
        cur_args: Final = get_container_field(fn_obj, "arguments")
        if isinstance(cur_args, str) and cur_args and not (cur_args.strip() == "{}" and arguments.strip() != "{}"):
            return "existing"
        return "synthesized" if set_container_field(fn_obj, "arguments", arguments) else "failed"

    fn_dict: Final[dict[str, object]] = (  # mutable-ok: OpenAI tool_call function payload
        {"arguments": arguments, "name": function_name} if function_name else {"arguments": arguments}
    )
    tc_dict: Final[dict[str, object]] = (  # mutable-ok: OpenAI tool_call chunk payload
        {"index": tool_index, "type": "function", "function": fn_dict, "id": call_id}
        if call_id
        else {"index": tool_index, "type": "function", "function": fn_dict}
    )
    tool_calls.append(tc_dict)
    return "synthesized"


def _bridge_responses_tool_events(
    response: object,
    allow_tool_restore: bool,
    tool_indexes: dict[str, int],  # mutable-ok: tracks output_key -> tool_index per stream
    argument_streamed: set[str],  # mutable-ok: tracks output_keys that emitted arguments
) -> int:
    if not allow_tool_restore:
        return 0
    events: Final[list[object]] = []  # mutable-ok: collected Responses events
    _collect_responses_events(response, events, set())
    synthesized = 0  # rebind-ok: counts synthesized tool call deltas
    for event in events:
        ev_type = get_container_field(event, "type")
        if ev_type not in {
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
        }:
            continue
        item = get_container_field(event, "item")
        out_idx = get_container_field(event, "output_index")
        identity = (
            out_idx
            if out_idx is not None
            else (get_container_field(item, "call_id") or get_container_field(item, "id") or "default")
        )
        out_key = str(identity)
        if out_key not in tool_indexes:
            tool_indexes[out_key] = len(tool_indexes)  # rebind-ok: assigns next tool index for new output_key
        tool_idx = tool_indexes[out_key]

        if ev_type == "response.function_call_arguments.delta":
            args_val = get_container_field(event, "delta") or ""
            call_id = ""
            fn_name = ""
        elif ev_type == "response.function_call_arguments.done":
            if out_key in argument_streamed:
                continue
            args_val = get_container_field(event, "arguments") or ""
            call_id = ""
            fn_name = ""
        else:
            if get_container_field(item, "type") != "function_call" or out_key in argument_streamed:
                continue
            args_val = get_container_field(item, "arguments") or ""
            call_id = str(get_container_field(item, "call_id") or "")
            fn_name = str(get_container_field(item, "name") or "")

        if not isinstance(args_val, str) or not args_val:
            continue
        action = _ensure_standard_tool_delta(response, tool_idx, args_val, call_id=call_id, function_name=fn_name)
        if action in {"existing", "synthesized"}:
            argument_streamed.add(out_key)
            choices = object_items(get_container_field(response, "choices"))
            if choices and get_container_field(choices[0], "finish_reason") == "stop":
                set_container_field(choices[0], "finish_reason", "tool_calls")
        if action == "synthesized":
            synthesized += 1
    return synthesized


def _restore_json_value(value: object, restore_map: Mapping[str, str]) -> tuple[object, int, bool, bool]:
    if isinstance(value, str):
        hits: Final = count_restore_hits(value, restore_map)
        restored: Final = restore_sensitive_text(value, restore_map)
        return restored, hits, restored != value, False
    items: Final = as_object_list(value)
    if items is not None:
        out_list: Final[list[object]] = []  # mutable-ok: builds restored JSON array
        t_hits = 0  # rebind-ok: sums hits across JSON array
        changed = False  # rebind-ok: tracks change across JSON array
        fin = False  # rebind-ok: tracks finish signal across JSON array
        for item in items:
            r_item, h, c, f = _restore_json_value(item, restore_map)
            out_list.append(r_item)
            t_hits += h
            changed = changed or c
            fin = fin or f
        return out_list, t_hits, changed, fin
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        out_dict: Final[dict[str, object]] = {}  # mutable-ok: builds restored JSON object
        d_hits = 0  # rebind-ok: sums hits across JSON object
        d_changed = False  # rebind-ok: tracks change across JSON object
        d_fin = bool(mapping.get("done") is True or mapping.get("finish_reason") is not None)  # rebind-ok: finish flag
        for k, item in mapping.items():
            r_item, h, c, f = _restore_json_value(item, restore_map)
            out_dict[k] = r_item
            d_hits += h
            d_changed = d_changed or c
            d_fin = d_fin or f
        return out_dict, d_hits, d_changed, d_fin
    return value, 0, False, False


def _sse_stream_path(parsed: object) -> str:
    if not is_str_keyed_dict(parsed):
        return "sse"
    idx: Final = parsed.get("index")
    out_idx: Final = parsed.get("output_index")
    if isinstance(out_idx, int):
        return f"sse[{out_idx}]"
    if isinstance(idx, int):
        return f"sse[{idx}]"
    return "sse"


def _restore_sse_lines(
    raw: str,
    restore_map: Mapping[str, str],
    buffers: dict[str, str],  # mutable-ok: cross-chunk SSE holdback buffers
    *,
    tail_contexts: dict[str, str] | None = None,  # mutable-ok: per-field emitted tail context window
    flush: bool,
    state: StreamRestoreState | None = None,
) -> tuple[str, int, bool, bool]:
    active_tail_ctx: Final[dict[str, str]] = (  # mutable-ok: ensures shared tail context map across SSE lines
        tail_contexts if tail_contexts is not None else {}
    )
    out_lines: Final[list[str]] = []  # mutable-ok: rebuilds SSE frame lines
    total_hits = 0  # rebind-ok: accumulates restore hits across SSE data lines
    any_changed = False  # rebind-ok: tracks any data line change
    any_finished = False  # rebind-ok: tracks finish event in SSE frame
    for line in raw.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        line_ending = line[len(stripped) :]
        if not stripped.startswith("data:"):
            out_lines.append(line)
            continue
        payload_part = stripped[5:].lstrip()
        if not payload_part or payload_part == "[DONE]":
            if payload_part == "[DONE]":
                any_finished = True
                # Some providers omit finish_reason or put [DONE] in the same chunk as the last delta.
                for path in tuple(buffers):
                    if not _CHAT_TAIL.fullmatch(path):
                        continue
                    tail, tail_hits, _ = _restore_streaming_segment(
                        "", restore_map, path, buffers, tail_contexts=active_tail_ctx, flush=True
                    )
                    tail_frame = _chat_tail_chunk(path, tail, "str")
                    if isinstance(tail_frame, str):
                        out_lines.append(tail_frame)
                        total_hits += tail_hits
                        any_changed = True
            out_lines.append(line)
            continue
        try:
            parsed = json_loaded(payload_part)
        except ValueError:
            r_seg, seg_hits, seg_changed = _restore_streaming_segment(
                payload_part,
                restore_map,
                "sse_raw",
                buffers,
                tail_contexts=active_tail_ctx,
                flush=flush,
            )
            total_hits += seg_hits
            any_changed = any_changed or seg_changed
            out_lines.append(f"data: {r_seg}{line_ending}")
            continue
        fin = stream_has_finish_signal(parsed)
        any_finished = any_finished or fin
        walk_ctx = _StreamWalkContext(
            restore_map=restore_map,
            buffers=buffers,
            tail_contexts=active_tail_ctx,
            seen=set(),
            flush=flush or fin,
        )
        hits, changed = _restore_buffered_fields(parsed, walk_ctx, path=_sse_stream_path(parsed))
        total_hits += hits
        attached = state is not None and state.attach_notice(parsed)
        any_changed = any_changed or changed or attached
        serialized = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        out_lines.append(f"data: {serialized}{line_ending}")
    return "".join(out_lines), total_hits, any_changed, any_finished


def _restore_raw_sse_or_json_str(
    raw: str,
    restore_map: Mapping[str, str],
    *,
    buffers: dict[str, str] | None = None,  # mutable-ok: optional per-stream holdback buffers
    tail_contexts: dict[str, str] | None = None,  # mutable-ok: optional per-stream tail context window
    flush: bool = False,
    state: StreamRestoreState | None = None,
) -> tuple[str, int, bool, bool]:
    active_buffers: Final[dict[str, str]] = buffers if buffers is not None else {}  # mutable-ok: holdback buffer map
    active_tail_ctx: Final[dict[str, str]] = (  # mutable-ok: tail context window map
        tail_contexts if tail_contexts is not None else {}
    )
    if "data:" in raw and ("\n" in raw or raw.lstrip().startswith("data:")):
        return _restore_sse_lines(
            raw, restore_map, active_buffers, tail_contexts=active_tail_ctx, flush=flush, state=state
        )
    try:
        parsed: Final = json_loaded(raw)
    except ValueError:
        restored, hits = _restore_text_with_hits(raw, restore_map)
        return restored, hits, restored != raw, False
    if active_buffers is buffers and is_str_keyed_dict(parsed):
        fin: Final = stream_has_finish_signal(parsed)
        walk_ctx: Final = _StreamWalkContext(
            restore_map=restore_map,
            buffers=active_buffers,
            tail_contexts=active_tail_ctx,
            seen=set(),
            flush=flush or fin,
        )
        hits_buf, changed_buf = _restore_buffered_fields(parsed, walk_ctx, path=_sse_stream_path(parsed))
        attached: Final = state is not None and state.attach_notice(parsed)
        if not changed_buf and not hits_buf and not attached:
            return raw, 0, False, fin
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":")), hits_buf, changed_buf, fin
    restored_json, j_hits, changed, finished = _restore_json_value(parsed, restore_map)
    if not changed:
        return raw, j_hits, False, finished
    return json.dumps(restored_json, ensure_ascii=False, separators=(",", ":")), j_hits, True, finished

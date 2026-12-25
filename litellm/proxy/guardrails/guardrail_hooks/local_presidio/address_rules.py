from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from functools import cache
from itertools import chain
from types import MappingProxyType
from typing import Final

from litellm.rust_bridge import _rust

from .lexicons import BASE_ZH_ADDRESS_EXCLUDED_WORDS
from .models import DetectedEntity, PatternSpec

USA_CODE: Final = "US"
SG_CODE: Final = "SG"

FAKE_ADDRESS_TEMPLATES: Final[Mapping[str, tuple[str, int]]] = MappingProxyType(
    {
        USA_CODE: ("{n} Oakwood Avenue", 742),
        SG_CODE: ("Mandalay Road {n}, #01-01", 35),
        "JP": ("{n}-1-2 Aobadai", 3),
        "CN": ("光华路{n}号", 101),
        "GB": ("{n} Maple Road", 12),
        "CA": ("{n} Birch Street", 100),
        "AU": ("{n} Cedar Avenue", 50),
        "DE": ("Lindenstraße {n}", 10),
        "FR": ("{n} Rue des Lilas", 8),
        "IN": ("{n} Nehru Street", 20),
    }
)

ADDRESS_COUNTRY_HINTS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    (SG_CODE, ("singapore", "新加坡")),
    ("JP", ("japan", "日本", "tokyo", "东京", "osaka", "大阪")),
    ("GB", ("united kingdom", "英国", "london", "伦敦", " england", " wales")),
    ("CA", ("canada", "加拿大", "toronto", "多伦多", "vancouver", "温哥华")),
    ("AU", ("australia", "澳大利亚", "澳洲", "sydney", "悉尼", "melbourne", "墨尔本")),
    ("DE", ("germany", "德国", "berlin", "柏林", "munich", "慕尼黑")),
    ("FR", ("france", "法国", "paris", "巴黎")),
    ("IN", ("india", "印度", "new delhi", "新德里", "mumbai", "孟买")),
    ("CN", ("中国", "北京市", "上海市", "广东省", "浙江省", "江苏省")),
)

CN_CITY_ALIASES: Final[tuple[str, ...]] = (
    "北京",
    "上海",
    "天津",
    "重庆",
    "武汉",
    "广州",
    "深圳",
    "南京",
    "杭州",
    "成都",
    "西安",
    "苏州",
    "青岛",
    "长沙",
    "郑州",
    "厦门",
    "宁波",
    "合肥",
)
CN_DISTRICT_ALIASES: Final[tuple[str, ...]] = (
    "武昌",
    "汉口",
    "汉阳",
    "硚口",
    "洪山",
    "江岸",
    "江汉",
    "青山",
    "浦东",
    "海淀",
    "朝阳",
    "东城",
    "西城",
    "天河",
    "南山",
    "福田",
)
_ALL_CN_ALIASES: Final[tuple[str, ...]] = CN_CITY_ALIASES + CN_DISTRICT_ALIASES

_ZH: Final = r"[一-龥]"
_ZH_HSPACE: Final = r"[ \t\u00a0\u3000]"
_ZH_GAP: Final = rf"(?:{_ZH_HSPACE}{{0,2}})"
_ZH_ADMIN: Final = rf"(?:{_ZH}{{1,6}}(?:自治区|特别行政区|自治州|新区|地区|省|市|(?<!社)区|县|旗|街道|镇|乡))"
_ZH_LONG_ROAD_SUFFIX: Final = r"(?:大道|街道|胡同)"
_ZH_SHORT_ROAD_SUFFIX: Final = r"[路街巷弄]"
_ZH_ROAD_SUFFIX: Final = rf"(?:{_ZH_LONG_ROAD_SUFFIX}|{_ZH_SHORT_ROAD_SUFFIX})"
_ZH_ROAD: Final = rf"(?:{_ZH}{{1,8}}{_ZH_ROAD_SUFFIX})"
_ZH_SPACED_ADMIN: Final = (
    rf"(?:{_ZH}{{1,6}}{_ZH_GAP}(?:自治区|特别行政区|自治州|新区|地区|街道)"
    rf"|{_ZH}{{2,3}}{_ZH_GAP}(?:省|市|(?<!社)区|县|旗|镇|乡)"
    rf"|{_ZH}{{1,6}}(?:省|市|(?<!社)区|县|旗|镇|乡))"
)
_ZH_SPACED_ROAD: Final = (
    rf"(?:{_ZH}{{1,8}}{_ZH_GAP}{_ZH_LONG_ROAD_SUFFIX}|{_ZH}{{2,6}}{_ZH_GAP}{_ZH_SHORT_ROAD_SUFFIX}"
    rf"|{_ZH}{{1,8}}{_ZH_SHORT_ROAD_SUFFIX})"
)
_ZH_NUMBER: Final = rf"(?:{_ZH_GAP}\d{{1,5}}(?:[-－]\d{{1,5}})?{_ZH_GAP}号(?:院|楼)?)"
_ZH_TWO_CHAR_PLACE: Final = r"(?:小区|大厦|大楼|广场|中心|花园|公寓|家园|园区|商场)"
_ZH_LONG_PLACE_SUFFIX: Final = rf"(?:中心城|{_ZH_TWO_CHAR_PLACE})"
_ZH_SHORT_PLACE_SUFFIX: Final = r"[苑村城]"
_ZH_PLACE_SUFFIX: Final = rf"(?:{_ZH_LONG_PLACE_SUFFIX}|{_ZH_SHORT_PLACE_SUFFIX})"
_ZH_ADMIN_SUFFIX: Final = r"(?:[省市县]|(?<![小社园])区)"
_ZH_ADDRESS_SEPARATOR: Final = (
    rf"{_ZH_HSPACE}*(?:以及|或者|还有|[和与及或、，,；;|&/]|and|or){_ZH_HSPACE}*"
    r"(?:地址[ \t]*[：:][ \t]*)?"
)
_ZH_NEXT_ADDRESS: Final = rf"{_ZH_ADDRESS_SEPARATOR}(?={_ZH}{{1,32}}(?:{_ZH_ROAD_SUFFIX}|{_ZH_PLACE_SUFFIX}))"
_ZH_ADDRESS_JOIN: Final = re.compile(
    rf"(?:(?<=[号室栋幢座层])|(?<=\d{{3}})|(?<=号院)|(?<=中心城)|(?<={_ZH_TWO_CHAR_PLACE})"
    rf"|(?<={_ZH_SHORT_ROAD_SUFFIX})|(?<={_ZH_LONG_ROAD_SUFFIX}))"
    rf"{_ZH_NEXT_ADDRESS}"
    rf"|(?<=[省市区县]){_ZH_ADDRESS_SEPARATOR}(?=(?:(?![省市区县]){_ZH}){{2,8}}(?P<admin>{_ZH_ADMIN_SUFFIX}))"
)
_ZH_STREET_END: Final = re.compile(rf"{_ZH_ROAD_SUFFIX}(?:{_ZH_NUMBER})?$")
_ZH_ATTACHED_PLACE: Final = re.compile(rf"(?:(?!{_ZH_ROAD_SUFFIX}|{_ZH_ADMIN_SUFFIX}){_ZH}){{2,10}}{_ZH_PLACE_SUFFIX}")
_ZH_PLACE: Final = rf"(?:{_ZH}{{2,10}}{_ZH_PLACE_SUFFIX})"
_ZH_SPACED_PLACE: Final = rf"(?:{_ZH}{{2,10}}{_ZH_GAP}{_ZH_LONG_PLACE_SUFFIX}|{_ZH}{{2,10}}{_ZH_SHORT_PLACE_SUFFIX})"
_ZH_BUILDING: Final = (
    rf"(?:{_ZH_GAP}\d{{1,3}}{_ZH_GAP}(?:栋|幢|座|号楼|楼)"
    rf"(?:{_ZH_GAP}\d{{1,2}}{_ZH_GAP}单元)?(?:{_ZH_GAP}\d{{1,2}}{_ZH_GAP}层)?"
    rf"(?:{_ZH_GAP}\d{{1,5}}{_ZH_GAP}(?:室|号房))?"
    rf"|{_ZH_GAP}\d{{1,2}}{_ZH_GAP}单元(?:{_ZH_GAP}\d{{1,5}}{_ZH_GAP}(?:室|号房))?)"
)
_ZH_UNIT_ROOM_RE: Final = re.compile(
    rf"(?<=单元){_ZH_GAP}\d{{3,4}}(?=$|[\s，。！？；、,;!?）)\"”’]|[.](?!\d)|即可|请|收件|{_ZH_NEXT_ADDRESS})"
)

_EN_STREET_WORD: Final = r"(?:Street|Avenue|Road|Boulevard|Lane|Drive|Court|Way|Place|Terrace|Highway|Parkway)"
_EN_STREET_ABBR: Final = r"(?:St|Ave|Rd|Blvd|Ln|Dr|Ct|Pl|Hwy|Pkwy)"
_EN_STREET_SUFFIX: Final = rf"(?:{_EN_STREET_WORD}|{_EN_STREET_ABBR}(?=[ \t]*[,.]|[ \t]*$))"
_EN_ADDRESS_LEAD: Final = (
    r"(?:(?:\d{1,3}(?:st|nd|rd|th)?\s+)?(?:Floor|Fl|Suite|Ste|Apt)\.?,?\s+"
    r"(?:[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)*\s*,\s*)?)?"
)
_EN_ADDRESS_STREET: Final = rf"(?:Blk\.?\s+)?\d{{1,6}}[A-Z]?\s+(?:[A-Z][a-z]+\.?\s+){{1,3}}{_EN_STREET_SUFFIX}\b\.?"
_EN_ADDRESS_UNIT: Final = r"(?:,?\s+(?:Apt|Apartment|Suite|Ste|Unit|Floor|Fl|#)\.?\s*#?\w+(?:-\w+)?)?"
_EN_ADDRESS_CITY: Final = r"(?:,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)*){0,2}"
_EN_ADDRESS_POSTAL: Final = (
    r"(?:,?\s*(?:[A-Z]{2}\s+)?\d{4,6}(?:-\d{2,4})?"
    r"|,?\s+[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2})?"
)

_DE_ADDRESS_TOKEN: Final = r"[A-ZÄÖÜ][A-Za-zäöüßÄÖÜ'.-]*"
DE_STREET_SUFFIX: Final = r"(?i:Straße|Strasse|Str\.?|Weg|Platz|Allee|Gasse|Damm|Ring|Park|Ufer|Promenade)"
_DE_STREET_NAME: Final = rf"(?:{_DE_ADDRESS_TOKEN}[ \t]+){{0,2}}(?:{_DE_ADDRESS_TOKEN})?{DE_STREET_SUFFIX}"
_DE_PLZ: Final = r"(?<!\d)[1-9]\d{4}(?!\d)"
_DE_CITY_WORD: Final = r"[A-ZÄÖÜ][a-zäöüß]{2,}(?:-[A-ZÄÖÜ][a-zäöüß]{1,})?(?![a-zäöüß/-])"
_DE_CITY_PART: Final = rf"(?:(?:am|an|im|bei|von)[ \t]+)?{_DE_CITY_WORD}"
_DE_CITY_TAIL: Final = rf"{_DE_CITY_PART}(?:[ \t]+{_DE_CITY_PART}){{0,2}}"
DE_POSTAL_CITY: Final = rf"{_DE_PLZ}[ \t]+{_DE_CITY_TAIL}"
_DE_GLUED_HOUSE_PLZ_CITY: Final = rf"\d{{1,4}}(?=\d{{5}}[ \t]+{_DE_CITY_PART})\d{{5}}[ \t]+{_DE_CITY_TAIL}"
_DE_ADDRESS: Final = (
    rf"{_DE_STREET_NAME}[ \t]*(?:{_DE_GLUED_HOUSE_PLZ_CITY}|\d{{1,4}}[a-zA-Z]?(?:[ \t]+{DE_POSTAL_CITY})?)"
)

DE_ADDRESS_TRAILING_LABELS: Final[frozenset[str]] = frozenset(
    {
        "Krankenkasse",
        "Steuerklasse",
        "Kinder",
        "Kirche",
        "Beginn",
        "Eintritt",
        "Angaben",
        "Beschäftigung",
        "Anschrift",
        "Personal",
        "Mitarbeiter",
        "Arbeitnehmer",
        "Arbeitgeber",
        "Geburtsdatum",
        "Versicherungsnummer",
        "Steuer",
        "Freibetrag",
        "Bank",
        "Konto",
        "Informationen",
        "Gehalt",
        "Summe",
        "Netto",
        "Brutto",
        "Urlaub",
        "Resturlaub",
        "Steuertage",
        "Lohnsteuer",
        "Kirchensteuer",
    }
)

_ZH_ROAD_PATTERNS: Final = (
    PatternSpec(
        name="zh_address_with_road",
        regex=rf"(?:{_ZH_ADMIN}){{0,4}}{_ZH_ROAD}(?:{_ZH_NUMBER})?(?:{_ZH_PLACE})?(?:{_ZH_BUILDING})?",
        score=0.85,
    ),
    PatternSpec(
        name="zh_spaced_address_with_road",
        regex=(
            rf"(?:(?:{_ZH_SPACED_ADMIN}{_ZH_GAP}){{1,4}}{_ZH_SPACED_ROAD}(?:{_ZH_NUMBER})?"
            rf"|{_ZH_SPACED_ROAD}(?:{_ZH_NUMBER}|{_ZH_GAP}{_ZH_SPACED_PLACE}))"
            rf"(?:{_ZH_GAP}{_ZH_SPACED_PLACE})?(?:{_ZH_BUILDING})?"
        ),
        score=0.85,
    ),
)
_ZH_PLACE_PATTERNS: Final = (
    PatternSpec(
        name="zh_address_with_place",
        regex=rf"(?:{_ZH_ADMIN}){{0,4}}{_ZH_PLACE}(?:{_ZH_BUILDING})?",
        score=0.8,
    ),
    PatternSpec(
        name="zh_spaced_address_with_place",
        regex=(
            rf"(?:(?:{_ZH_SPACED_ADMIN}{_ZH_GAP}){{1,4}}{_ZH_SPACED_PLACE}(?:{_ZH_BUILDING})?"
            rf"|{_ZH_SPACED_PLACE}{_ZH_BUILDING})"
        ),
        score=0.8,
    ),
)
_ADDRESS_GROUPS: Final = (
    (_ZH_ROAD_SUFFIX, _ZH_ROAD_PATTERNS),
    (_ZH_PLACE_SUFFIX, _ZH_PLACE_PATTERNS),
    (
        r"\d{1,6}[A-Z]?[\s\x1c-\x1f]+[A-Z][a-z]",
        (
            PatternSpec(
                name="en_street_address",
                regex=_EN_ADDRESS_LEAD + _EN_ADDRESS_STREET + _EN_ADDRESS_UNIT + _EN_ADDRESS_CITY + _EN_ADDRESS_POSTAL,
                score=0.85,
            ),
        ),
    ),
    (
        r"Box[\s\x1c-\x1f]+\d",
        (PatternSpec(name="en_po_box", regex=r"\b(?:P\.?\s?O\.?\s+Box)\s+\d{1,6}\b", score=0.85),),
    ),
    (rf"{DE_STREET_SUFFIX}[ \t]*\d", (PatternSpec(name="de_street_address", regex=_DE_ADDRESS, score=0.85),)),
    (r"[1-9]\d{4}[ \t]+", (PatternSpec(name="de_postal_city", regex=DE_POSTAL_CITY, score=0.8),)),
)
ADDRESS_PATTERNS: Final = tuple(chain.from_iterable(patterns for _, patterns in _ADDRESS_GROUPS))


@cache
def address_index() -> _rust.PresidioAddressIndex:
    return _rust.PresidioAddressIndex(tuple(required for required, _ in _ADDRESS_GROUPS))


_ZH_ADDRESS_LEADING_NOISE: Final = "在于到去从往住的是或位我你他她它这那哪条讨论研究分析"
_ZH_ADDRESS_LABEL: Final = re.compile(r"地址[为是]")
_ZH_ADDRESS_HARD_SIGNAL: Final = re.compile(
    r"\d|号院|号楼|单元|室|小区|大厦|大楼|广场|花园|公寓|家园|园区|商场|苑|村|城"
)
DOCUMENT_X_PLACEHOLDER_RE: Final = re.compile(r"(?i)(?<![A-Za-z])X+(?![A-Za-z])")
ADDRESS_PLACEHOLDER_MARKER_RE: Final = re.compile(
    r"(?i)(?:\b(?:sample|example|beispiel|exemple)\b|示例|某(?:路|街|区|号))"
)
_CN_ADMIN_TOKEN_RE: Final = re.compile(rf"[\u4e00-\u9fff]{{1,8}}?(?:特别行政区|自治区|自治州|{_ZH_ADMIN_SUFFIX})")
_DE_SPAN_HINT_RE: Final = re.compile(
    r"(?i:straße|strasse|\bstr\.|\bweg\b|\bplatz\b|\bgasse\b|\ballee\b)|(?<!\d)\d{5}(?!\d)"
)
_ZH_HSPACE_RUN_RE: Final = re.compile(rf"{_ZH_HSPACE}+")
_ZH_COMPACT_SPACE_RE: Final = re.compile(
    r"(?<=[\u4e00-\u9fff]) (?![A-Z][a-z]+ [A-Z][a-z]+\b)"
    r"(?!(?:[1-9]\d{5})(?!\d| ?(?:号|栋|幢|座|层|室|单元)))| (?=[\u4e00-\u9fff])"
)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def normalize_zh_address(value: str) -> str:
    if not _has_cjk(value):
        return value
    collapsed: Final = _ZH_HSPACE_RUN_RE.sub(" ", value).strip()
    return _ZH_COMPACT_SPACE_RE.sub("", collapsed)


def zh_address_replay_regex(canonical: str) -> str:
    if not canonical or not _has_cjk(canonical):
        return re.escape(canonical)
    pieces: Final[list[str]] = [re.escape(canonical[0])]  # mutable-ok: builds CJK space-tolerant replay pattern
    for idx in range(1, len(canonical)):
        prev_ch = canonical[idx - 1]
        cur_ch = canonical[idx]
        if prev_ch == " " or cur_ch == " ":
            pieces.append(rf"{_ZH_HSPACE}+" if cur_ch == " " else re.escape(cur_ch))
            continue
        if _has_cjk(prev_ch) or _has_cjk(cur_ch):
            pieces.append(rf"{_ZH_HSPACE}*{re.escape(cur_ch)}")
        else:
            pieces.append(re.escape(cur_ch))
    return "".join(pieces)


def is_non_address_word(
    text: str,
    start: int,
    end: int,
    extra_excluded: AbstractSet[str] = frozenset(),
) -> bool:
    span: Final = text[start:end]
    if span.strip().casefold() == "address":
        return True
    if _ZH_ADDRESS_HARD_SIGNAL.search(span):
        return False
    compact_span: Final = _ZH_HSPACE_RUN_RE.sub("", span)
    excluded: Final = BASE_ZH_ADDRESS_EXCLUDED_WORDS | extra_excluded
    if any(span.endswith(word) or compact_span.endswith(word) for word in excluded):
        return True
    extended_compact: Final = _ZH_HSPACE_RUN_RE.sub("", text[start : end + 1]) if end < len(text) else ""
    return end < len(text) and any(
        text[start : end + 1].endswith(word) or extended_compact.endswith(word) for word in excluded
    )


def _trim_de_trailing_labels(text: str, start: int, end: int) -> int:
    current_end = end  # rebind-ok: loop shrinks span end past trailing payroll labels
    while True:
        tail = re.search(r"[ \t]+([A-ZÄÖÜ][a-zäöüß]{2,})$", text[start:current_end])
        if not tail or tail.group(1) not in DE_ADDRESS_TRAILING_LABELS:
            return current_end
        current_end = start + tail.start()


def _unit_room_end(text: str, end: int) -> int:
    match: Final = _ZH_UNIT_ROOM_RE.match(text, end)
    return match.end() if match else end


def trim_address_span(
    text: str,
    start: int,
    end: int,
    extra_excluded: AbstractSet[str] = frozenset(),
) -> tuple[int, int]:
    label: Final = _ZH_ADDRESS_LABEL.search(text, max(0, start - 2), min(end, start + 8))
    lead: Final = label.end() if label else start
    head: Final = text[lead : min(end, start + 8)]
    cut: Final = max((head.rfind(ch) for ch in _ZH_ADDRESS_LEADING_NOISE), default=-1)
    raw_after_noise: Final = lead + cut + 1
    after_noise = raw_after_noise  # rebind-ok: advances past leading horizontal whitespace
    while after_noise < end and text[after_noise] in " \t\u00a0\u3000":
        after_noise += 1

    chinese_span: Final = text[after_noise:end]
    alias_positions: Final = tuple(pos for alias in _ALL_CN_ALIASES if (pos := chinese_span.find(alias)) >= 0)
    first_alias: Final = min(alias_positions) if alias_positions else -1
    has_outer_admin: Final = first_alias > 0 and chinese_span[:first_alias].rstrip(" \t\u00a0\u3000").endswith(
        ("省", "自治区", "特别行政区", "自治州", "市", "中国")
    )
    cur_start: Final = (
        after_noise + first_alias if _has_cjk(chinese_span) and first_alias > 0 and not has_outer_admin else after_noise
    )

    cur_end = end  # rebind-ok: trims trailing sentence periods
    while cur_end > cur_start and text[cur_end - 1] == ".":
        cur_end -= 1

    mid_span: Final = text[cur_start:cur_end]
    trimmed_end: Final = (
        _trim_de_trailing_labels(text, cur_start, cur_end)
        if not _has_cjk(mid_span) and _DE_SPAN_HINT_RE.search(mid_span)
        else cur_end
    )

    final_span: Final = text[cur_start:trimmed_end]
    if _has_cjk(final_span) and len(final_span.strip()) < 3:
        return cur_start, cur_start
    if is_non_address_word(text, cur_start, trimmed_end, extra_excluded):
        return cur_start, cur_start
    return cur_start, _unit_room_end(text, trimmed_end)


def iter_address_matches(text: str, candidates: Sequence[int]) -> Iterator[DetectedEntity]:
    flags: Final = re.DOTALL | re.MULTILINE
    for index in candidates:
        for pattern in _ADDRESS_GROUPS[index][1]:
            for match in re.finditer(pattern.regex, text, flags):
                if match.end() > match.start():
                    yield DetectedEntity(
                        match.start(), _unit_room_end(text, match.end()), "STREET_ADDRESS", pattern.score
                    )


def _continues_address(text: str, start: int, end: int, join: re.Match[str]) -> bool:
    boundary: Final = join.start()
    if text[boundary - 1].isdigit():
        return not _ZH_UNIT_ROOM_RE.search(text, max(0, boundary - 6), boundary)
    if join[0] not in ("和", "与", "及") or text[join.end()] in "和与及":
        return False
    if admin := join["admin"]:
        if text[join.end() : join.start("admin")] in _ALL_CN_ALIASES:
            return False
        if text.endswith(("省", "自治区", "特别行政区"), start, boundary):
            return admin in "市区县"
        return text.endswith("市", start, boundary) and admin in "区县"
    return bool(_ZH_STREET_END.search(text, start, boundary) and _ZH_ATTACHED_PLACE.match(text, boundary, end))


_ZH_INDEPENDENT_DETAIL: Final = re.compile(rf"{_ZH_ROAD}|{_ZH_PLACE}")
_ZH_EXPLICIT_REGION: Final = re.compile(rf"{_ZH}{{2,8}}?{_ZH_ADMIN_SUFFIX}")
_ZH_NAMED_PLACE: Final = re.compile(_ZH_PLACE)


def _confirmed_list(text: str, start: int, end: int, join: re.Match[str]) -> bool:
    if join.start() == start or join[0] not in ("和", "与", "及", "或"):
        return True
    if _ZH_EXPLICIT_REGION.match(text, join.end(), end):
        return True
    if _ZH_NAMED_PLACE.fullmatch(text, join.end(), end) and _ZH_NAMED_PLACE.search(text, start, join.start()):
        return True
    return bool(
        _ZH_INDEPENDENT_DETAIL.match(text, join.end(), end)
        and (
            text[join.start() - 1] in "号室栋幢座层"
            or text[join.start() - 1].isdigit()
            or _ZH_STREET_END.search(text, start, join.start())
        )
    )


def split_address_list(
    text: str,
    start: int,
    end: int,
    *,
    remote: bool = False,
    protected: tuple[tuple[int, int], ...] = (),
) -> Iterator[tuple[int, int]]:
    cursor = start  # rebind-ok: advance over the separators without changing source offsets
    for join in _ZH_ADDRESS_JOIN.finditer(text, start, end):
        index = bisect_right(protected, (join.start(), len(text))) - 1
        if index >= 0 and protected[index][1] >= join.end():
            continue
        if _continues_address(text, cursor, end, join):
            continue
        if remote and not _confirmed_list(text, cursor, end, join):
            continue
        if cursor < join.start():
            yield cursor, join.start()
        cursor = join.end()
    if cursor < end:
        yield cursor, end


def remote_address_end(text: str, end: int, starts: frozenset[int]) -> int:
    if end in starts:
        for pos in range(max(0, end - 2), end):
            separator = _ZH_ADDRESS_JOIN.match(text, pos)
            if separator and separator.end() == end:
                return pos
    return end


def find_addresses(text: str, *, enabled: bool = True) -> tuple[DetectedEntity, ...]:
    if not enabled:
        return ()
    return tuple(iter_address_matches(text, address_index().matches(text)))


def detect_address_country(address: str) -> str:
    lowered: Final = address.lower()
    for code, hints in ADDRESS_COUNTRY_HINTS:
        if any(hint in lowered for hint in hints):
            return code
    if re.search(r"(?:straße|strasse|weg|platz|allee|gasse|damm)\b|str\.", lowered) or re.search(
        r"(?<!\d)\d{5}(?!\d)[ \t]+[A-ZÄÖÜ]", address
    ):
        return "DE"
    if re.search(r"[\u4e00-\u9fff]", address):
        return "CN"
    return USA_CODE


def address_kind(address: str) -> str:
    has_street: Final = bool(
        re.search(
            r"(?:straße|strasse|weg|platz|allee|gasse|damm|ring|park|ufer|promenade)\b|"
            r"(?:str|st|rd|ave|ln|blvd)\.|[路街道巷]\d*号?",
            address,
            flags=re.IGNORECASE,
        )
    )
    has_locality: Final = bool(
        re.search(r"(?<!\d)\d{4,6}(?!\d)[ \t,]+[A-ZÄÖÜ]", address)
        or re.search(r"[\u4e00-\u9fff]{2,8}(?:省|市|自治区|特别行政区)", address)
    )
    has_building: Final = bool(
        re.search(
            r"(?:小区|花园|公寓|家园|园区|大厦|广场|苑|村|城|\d+(?:栋|幢|座|号楼|单元|层|室|号房|号院))",
            address,
        )
    )
    if has_street and not has_locality:
        return "street_fragment"
    if has_locality and not has_street and not has_building:
        return "locality_fragment"
    return "full"


def de_locality_name(address: str) -> str:
    match: Final = re.search(DE_POSTAL_CITY, address)
    raw: Final = (match.group(0) if match else address).strip().strip(",")
    without_plz: Final = re.sub(r"^[1-9]\d{4}[ \t,]+", "", raw)
    return re.sub(r"[ \t]+", " ", without_plz).strip().casefold()


def valid_de_street_fragment(value: str) -> bool:
    return bool(
        re.fullmatch(
            r"[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'.-]*(?:[ \t]+[A-ZÄÖÜ]?[A-Za-zÄÖÜäöüß'.-]+){0,3}[ \t]+\d{1,4}[A-Za-z]?",
            value.strip(),
        )
    )


def _iter_cn_admin_tokens(value: str) -> Iterator[str]:
    cursor = 0  # rebind-ok: sequential regex scan cursor
    while match := _CN_ADMIN_TOKEN_RE.match(value, cursor):
        yield match.group(0)
        cursor = match.end()


def cn_explicit_admin_parts(address: str) -> tuple[str, ...]:
    compact: Final = _ZH_HSPACE_RUN_RE.sub("", address)
    value: Final = re.sub(r"^\s*(?:中国|中华人民共和国)", "", compact)
    parts: Final = tuple(_iter_cn_admin_tokens(value))
    if parts:
        return parts
    found: Final = tuple((pos, alias) for alias in _ALL_CN_ALIASES if (pos := value.find(alias)) >= 0)
    if found:
        _, earliest_alias = min(found, key=lambda item: item[0])
        return (earliest_alias,)
    return ()


def cn_explicit_admin_prefix(address: str) -> str:
    return "".join(cn_explicit_admin_parts(address))


def explicit_address_locality(country: str, original: str) -> str:
    cleaned: Final = original.strip().strip(",，")
    if not cleaned:
        return ""
    if country == "CN":
        admin: Final = cn_explicit_admin_prefix(cleaned)
        postal: Final = re.search(r"(?<!\d)[1-9]\d{5}(?!\d)", cleaned)
        return admin + (f" {postal.group(0)}" if postal else "")
    if country == "DE":
        de_match: Final = re.search(DE_POSTAL_CITY, cleaned)
        return de_match.group(0).strip(" ,") if de_match else ""
    if country == SG_CODE:
        sg_postal: Final = re.search(r"(?<!\d)\d{6}(?!\d)", cleaned)
        if re.search(r"(?i)\bSingapore\b", cleaned):
            return "Singapore" + (f" {sg_postal.group(0)}" if sg_postal else "")
        return sg_postal.group(0) if sg_postal else ""
    if country in {USA_CODE, "CA", "AU"}:
        us_match: Final = re.search(
            r",\s*([^,]{2,40}),\s*([A-Z]{2,3})(?:\s+([A-Z0-9][A-Z0-9 -]{2,9}))?\s*$",
            cleaned,
        )
        if us_match:
            state_postal: Final = " ".join(filter(None, (us_match.group(2), us_match.group(3))))
            return ", ".join(filter(None, (us_match.group(1).strip(), state_postal)))
    return ""


def is_locality_only_address(country: str, original: str) -> bool:
    cleaned: Final = original.strip().strip(",，")
    if country == "CN":
        compact: Final = _ZH_HSPACE_RUN_RE.sub("", cleaned)
        without_country: Final = re.sub(r"^\s*(?:中国|中华人民共和国)", "", compact)
        without_postal: Final = re.sub(r"(?<!\d)[1-9]\d{5}(?!\d)", "", without_country)
        cursor = 0  # rebind-ok: sequential regex scan cursor
        found = False  # rebind-ok: tracks whether at least one admin token matched
        while match := _CN_ADMIN_TOKEN_RE.match(without_postal, cursor):
            found = True
            cursor = match.end()
        return found and not without_postal[cursor:].strip(" \t,，。")
    if country == "DE":
        return bool(re.fullmatch(rf"\s*(?:{DE_POSTAL_CITY})\s*", cleaned))
    return False


def _safe_address_locality(locality: str, n: int) -> str:
    return re.sub(r"(?i)\b[A-Z0-9-]*X+[A-Z0-9-]*\b", f"postal-code reference {n + 1:06d}", locality)


def address_comparison_key(value: str) -> str:
    return "".join(char.casefold() for char in value if char.isalnum())


def address_sensitive_detail(country: str, value: str) -> str:
    whole: Final = address_comparison_key(value)
    locality: Final = address_comparison_key(explicit_address_locality(country, value))
    without_loc: Final = whole[: -len(locality)] if locality and whole.endswith(locality) else whole
    if country != "CN":
        return without_loc
    admin: Final = address_comparison_key(cn_explicit_admin_prefix(value))
    without_admin: Final = without_loc[len(admin) :] if admin and without_loc.startswith(admin) else without_loc
    return re.sub(r"[1-9]\d{5}", "", without_admin)


def address_named_detail(country: str, value: str) -> str:
    return "".join(char for char in address_sensitive_detail(country, value) if not char.isdigit())


def same_explicit_address_locality(country: str, original: str, value: str) -> bool:
    if country == "CN":
        if cn_explicit_admin_parts(original) != cn_explicit_admin_parts(value):
            return False
        orig_postal: Final = re.findall(r"(?<!\d)[1-9]\d{5}(?!\d)", original)
        repl_postal: Final = re.findall(r"(?<!\d)[1-9]\d{5}(?!\d)", value)
        return orig_postal == repl_postal
    return address_comparison_key(explicit_address_locality(country, original)) == address_comparison_key(
        explicit_address_locality(country, value)
    )


def fake_address(country: str, n: int, original: str = "") -> str:
    template, base_no = FAKE_ADDRESS_TEMPLATES.get(country, FAKE_ADDRESS_TEMPLATES[USA_CODE])
    street: Final = template.format(n=base_no + n)
    locality: Final = _safe_address_locality(explicit_address_locality(country, original), n)
    if not locality:
        return street
    if country == "CN":
        admin, _, postal = locality.partition(" ")
        return f"{admin}{street}" + (f" {postal}" if postal else "")
    return f"{street}, {locality}"

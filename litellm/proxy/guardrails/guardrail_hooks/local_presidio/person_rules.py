from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from typing import Final

from .address_rules import DE_STREET_SUFFIX
from .lexicons import (
    BASE_EXCLUDED_WORDS,
    BASE_ZH_PERSON_EXCLUDED_WORDS,
    CHINESE_COMPOUND_SURNAMES,
    CHINESE_SINGLE_SURNAMES,
    COMMON_LATIN_SURNAMES,
    DE_COMMON_FIRST_NAMES,
    DE_COMMON_SURNAMES,
    DE_NAME_STOPWORDS,
    DE_NON_NAME_WORDS,
    EN_NON_NAME_WORDS,
    get_default_gender_detector,
    name_lexicon_key,
)
from .models import DetectedEntity, GenderDetectorProtocol, PatternSpec, RecognizerResultProtocol

CJK_CHAR_RE: Final = re.compile(r"[\u4e00-\u9fff]")
LATIN_NAME_PART_PATTERN: Final = r"(?:[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]{1,}|[A-ZÀ-ÖØ-Þ]{2,})"
LATIN_NAME_TOKEN_PATTERN: Final = rf"{LATIN_NAME_PART_PATTERN}(?:-{LATIN_NAME_PART_PATTERN})*"
LATIN_NAMEISH_RE: Final = re.compile(
    rf"\b{LATIN_NAME_TOKEN_PATTERN}(?:[ \t]+{LATIN_NAME_TOKEN_PATTERN})+\b"
    rf"|\b(?:Mr|Mrs|Ms|Dr|Prof)\.?[ \t]+{LATIN_NAME_TOKEN_PATTERN}\b"
    rf"|\b(?:call|contact|email|ask|tell|meet|cc)[ \t]+{LATIN_NAME_TOKEN_PATTERN}\b"
)
DE_ADDRESS_VERBS: Final = (
    r"senden|schicken|weiterleiten|geben|fragen|kontaktieren|informieren|"
    r"benachrichtigen|verständigen|verstaendigen|sprechen|verbinden"
)
ORG_DESIGNATOR_RE: Final = re.compile(
    r"\w[ \t]+(?:gmbh|mbh|ug|ag|kg|ohg|gbr|inc|ltd|llc|corporation|foundation|company|university|bank)\b"
    r"|\w[ \t]+e\.\s*v\.",
    re.IGNORECASE,
)

CHINESE_SURNAMES_PATTERN: Final = "|".join(
    [re.escape(name) for name in CHINESE_COMPOUND_SURNAMES]
    + sorted(re.escape(name) for name in CHINESE_SINGLE_SURNAMES)
)

CHINESE_NAME_PATTERNS: Final[tuple[PatternSpec, ...]] = (
    PatternSpec(
        name="chinese_name_after_wo_shi",
        regex=rf"(?<=我是)(?:{CHINESE_SURNAMES_PATTERN})[\u4e00-\u9fff]{{1,3}}(?=$|[，。！？；：,.;!?\s])",
        score=0.95,
    ),
    PatternSpec(
        name="chinese_name_after_wo_jiao",
        regex=rf"(?<=我叫)(?:{CHINESE_SURNAMES_PATTERN})[\u4e00-\u9fff]{{1,3}}(?=$|[，。！？；：,.;!?\s])",
        score=0.95,
    ),
    PatternSpec(
        name="chinese_name_after_xing_ming",
        regex=(
            r"(?:(?<=姓名是)|(?<=姓名为)|(?<=本人叫)|(?<=联系人是)|(?<=用户叫)|(?<=用户是)|"
            r"(?<=同事是)|(?<=朋友是)|(?<=同事叫)|(?<=朋友叫)|(?<=联系)|(?<=通知))"
            rf"(?:{CHINESE_SURNAMES_PATTERN})[\u4e00-\u9fff]{{1,3}}(?=$|[，。！？；：,.;!?\s])"
        ),
        score=0.95,
    ),
    PatternSpec(
        name="chinese_name_after_label",
        regex=(
            r"(?:(?<=姓名：)|(?<=姓名:)|(?<=联系人：)|(?<=联系人:)|(?<=收件人：)|(?<=收件人:)|"
            r"(?<=负责人：)|(?<=负责人:)|(?<=客户：)|(?<=客户:)|(?<=患者：)|(?<=患者:)|(?<=员工：)|(?<=员工:))"
            rf"(?:{CHINESE_SURNAMES_PATTERN})[\u4e00-\u9fff]{{1,3}}(?=$|[，。！？；：,.;!?\s])"
        ),
        score=0.95,
    ),
    PatternSpec(
        name="chinese_name_before_title",
        regex=(
            rf"(?:{CHINESE_SURNAMES_PATTERN})[\u4e00-\u9fff]{{1,3}}"
            r"(?=(?:先生|女士|老师|博士|教授|主任|经理)(?:$|[，。！？；：,.;!?\s]))"
        ),
        score=0.9,
    ),
)

_DE_NAME_TOKEN: Final = (
    r"(?!(?:Dr|Prof|Dipl|Ing|Mag|Herr|Frau)\b)"
    r"[A-ZÄÖÜ](?![a-zäöüß]*(?:str|strasse|straße|weg|platz|allee|gasse|damm|ring)\b)"
    r"[a-zäöüß]{1,20}"
)
_DE_NAME_NOT_STREET: Final = r"(?!\s*(?:str|strasse|straße|weg|platz|allee|gasse|damm|ring)\b)"
_DE_TITLE_PREFIX: Final = r"(?:(?:Dr|Prof|Dipl|Ing|Mag)\.?[ \t]+)?"

DE_PERSON_PATTERNS: Final[tuple[PatternSpec, ...]] = (
    PatternSpec(
        name="de_person_after_title",
        regex=(
            rf"(?:(?<=Herrn[ \t])|(?<=Herr[ \t])|(?<=Frau[ \t]))"
            rf"{_DE_TITLE_PREFIX}(?:{_DE_NAME_TOKEN}[ \t]+){{0,2}}{_DE_NAME_TOKEN}{_DE_NAME_NOT_STREET}"
        ),
        score=0.9,
    ),
    PatternSpec(
        name="de_person_after_label",
        regex=(
            rf"(?:(?<=Name:[ \t])|(?<=Mitarbeiter:[ \t])|(?<=Angestellter:[ \t]))"
            rf"{_DE_TITLE_PREFIX}(?:{_DE_NAME_TOKEN}[ \t]+){{0,2}}{_DE_NAME_TOKEN}{_DE_NAME_NOT_STREET}"
        ),
        score=0.85,
    ),
)

_LATIN_WORD: Final = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿ]+)*")
_ZH_EXPLICIT_NAME_RE: Final = re.compile(
    r"(?:我叫|我是|本人叫|寄给|(?:姓名|联系人|收件人|负责人|客户|患者|员工)[ \t]*[：:是为])[ \t]*"
    r"([\u4e00-\u9fff]{2,4}?)(?=(?:先生|女士|老师|博士|教授|主任|经理|同学)?(?:$|[\s，。！？；：、,.;!?:）)\"”’<]))"
)
PAREN_CONTACT_RE: Final = re.compile(r"[(（][ \t]*(?:联系人|收件人|负责人)[ \t]*([\u4e00-\u9fff]{2,4})[ \t]*[)）]")
_ZH_TITLED_NAME_RE: Final = re.compile(
    r"(?<!\w)([\u4e00-\u9fff]{2,4}?)(?=(?:先生|女士)"
    r"(?:$|[\s，。！？；：,.;!?:]|(?:今天|今日|明天|昨天|已|将)?(?:来访|到访|来电|出席|参加|签收|确认|出差)))"
)
_ZH_CONTACT_ACTION_RE: Final = re.compile(r"(?:联系|通知)[ \t]*([\u4e00-\u9fff]{2,4}?)(?=确认|核实|处理|跟进)")
_ZH_NAME_LIST_LABEL: Final = re.compile(r"(?:姓名|联系人|收件人|负责人)[ \t]*[：:是为][ \t]*")
_ZH_NAME_LIST_JOIN: Final = (
    r"(?:[，、,；;][ \t]*)?(?:以及|或者|还有|and|or)"
    r"|[，、,；;](?:[ \t]*\r?\n)?|和(?!和)|[与及或/|&]"
)
_ZH_NAME_LIST_ITEM: Final = re.compile(
    r"(?P<name>[\u4e00-\u9fff]{2,4}?)(?:先生|女士|老师|博士|教授|主任|经理|同学)?"
    rf"(?:(?P<join>[ \t\u3000]*(?:{_ZH_NAME_LIST_JOIN})[ \t\u3000]*|[ \t\u3000]+)"
    r"(?=[\u4e00-\u9fff]{2})|(?=确认|核实|处理|跟进|$|[\s，、。！？；,.;!?）)\"”’]))"
)
_JSON_CONTACT_RE: Final = re.compile(
    r'[{,]\s*"(?:contact|contact_name|full_name|联系人|姓名|收件人|负责人)"\s*:\s*"[ \t]*'
    r'([\u4e00-\u9fff]{2,4})[ \t]*"(?=\s*[,}])',
    re.IGNORECASE,
)
_OCR_SPACE: Final = r"[ \t\u00a0\u3000]"
_OCR_GAP: Final = rf"{_OCR_SPACE}{{0,3}}"
_OCR_LABEL: Final = (
    rf"(?:姓{_OCR_GAP}名|联{_OCR_GAP}系{_OCR_GAP}人|收{_OCR_GAP}件{_OCR_GAP}人|负{_OCR_GAP}责{_OCR_GAP}人)"
    rf"(?:{_OCR_GAP}[：:]{_OCR_GAP}|{_OCR_SPACE}{{1,8}})"
)
_OCR_LABEL_END_RE: Final = re.compile(rf"{_OCR_LABEL}\Z")
_OCR_VALUE: Final = rf"[\u4e00-\u9fff](?:{_OCR_SPACE}{{1,3}}[\u4e00-\u9fff]){{1,3}}"
_OCR_NAME_RE: Final = re.compile(rf"{_OCR_LABEL}({_OCR_VALUE})(?={_OCR_SPACE}{{0,8}}(?:$|[\r\n，。；;、,]))")
_CSV_NAME_FIELDS: Final = frozenset({"user", "name", "contact", "full_name", "姓名", "联系人", "收件人", "负责人"})
_CSV_FIELD_RE: Final = re.compile(r'(?:^|,)(?:[ \t]*"((?:[^"]|"")*)"[ \t]*|([^",]*))(?=,|$)')
_ZH_PERSON_PREFIX_RE: Final = re.compile(
    r"(?:我是|我叫|姓名是|姓名为|本人叫|联系人是|联系人：|联系人:|"
    r"用户叫|用户是|同事是|同事叫|朋友是|朋友叫|"
    r"收件人：|收件人:|负责人：|负责人:|客户：|客户:|"
    r"患者：|患者:|员工：|员工:|联系|通知|找)\s*$"
)
_ZH_PERSON_SUFFIX_RE: Final = re.compile(r"^\s*(?:先生|女士|老师|博士|教授|主任|经理|同学|[:：])")
_LATIN_PERSON_PREFIX_RE: Final = re.compile(
    r"(?:\bname\s+is|\bcalled|\bcolleague(?:\s+is|\s+called)?|"
    r"\bfriend(?:\s+is|\s+called)?|\bcontact(?:\s+is)?|"
    r"\bmr\.?|\bmrs\.?|\bms\.?|\bdr\.?|\bprof\.?|"
    r"\bherrn?\.?|\bfrau\.?|\bname\s*:?|\bmitarbeiter(?:in)?\s*:?)\s*$",
    re.IGNORECASE,
)
_EN_SINGLE_PERSON_INTRO_RE: Final = re.compile(
    r"(?:\b(?:contact|owner|call|ask|tell|notify|invite|cc|email|mail)[ \t]+|"
    r"\b(?:send|forward|email|mail|give|show|write)\b[^.!?\n]{0,48}\bto[ \t]+)$",
    re.IGNORECASE,
)
_ZH_PERSON_INTRO_RE: Final = re.compile(
    r"(?:我是|我叫|名字是|联系人(?:是|为)?|用户是|同事是|朋友是|负责人(?:是|为)?|"
    r"申请人(?:是|为)?|经办人(?:是|为)?|收款人(?:是|为)?|付款人(?:是|为)?|"
    r"收件人(?:是|为)?|签约人(?:是|为)?|对接人(?:是|为)?|"
    r"跟|和|与|同|给|让|请|找|联系|通知|邀请|安排|告诉|转告|抄送|转给|发给|对接)\s*$"
)
_PLACE_SUFFIXES: Final[tuple[str, ...]] = (
    "自治区",
    "自治县",
    "特别行政区",
    "街道",
    "大道",
    "小区",
    "新区",
    "区",
    "县",
    "市",
    "省",
    "路",
    "街",
    "镇",
    "乡",
    "村",
    "巷",
    "弄",
    "旗",
    "盟",
)
_PLACE_SUFFIX_EXCEPTIONS: Final[tuple[str, ...]] = (
    "路过",
    "路上",
    "路口",
    "市场",
    "市民",
    "市长",
    "县长",
    "区别",
    "区分",
    "省略",
    "省钱",
    "村民",
    "镇定",
    "乡亲",
    "街头",
)
_LATIN_NAME_TAIL_RE: Final = re.compile(rf"[ \t]+({LATIN_NAME_TOKEN_PATTERN})(?![A-Za-zÀ-ÖØ-öø-ÿ])")
_NAME_CLAUSE_END_RE: Final = re.compile(r"\s*(?:[^\x00-\x7f]|[,.!?;:，。！？；：、）)\"'”’]|$)")
_DE_NAME_TOKEN_RE: Final = re.compile(LATIN_NAME_TOKEN_PATTERN)
_DE_NAME_SEPARATOR_RE: Final = re.compile(r"[ \t]+")
_DE_FIELD_START_RE: Final = re.compile(r"(?m)(?:^|\*)[ \t]*")
_DE_SALUTATION_RE: Final = re.compile(r"(?:Herrn|Herr|Frau)[ \t]+")
_DE_TITLE_RE: Final = re.compile(r"(?:Dr|Prof|Dipl|Ing|Mag)\.?[ \t]+")
_DE_COMPANY_SUFFIX_RE: Final = re.compile(r"(?:GmbH|mbH|KGaA|AG|KG|OHG|UG|GbR|SE|Co\b|e\.\s?V\.)")
_DE_GLUED_CAPS_PREFIX_RE: Final = re.compile(r"[A-ZÄÖÜ]{2,}")
_DE_PERSON_LABEL_RE: Final = re.compile(
    r"(?:Herrn|Herr|Frau|Name|Mitarbeiter|Angestellter|Arbeitnehmer)[ \t]*:?[ \t]*$"
)
_DE_MIXED_PERSON_PREFIX_RE: Final = re.compile(
    r"(?i:(?:\ban|\bmit|\bvon|\bfür)|"
    rf"(?:\b(?:{DE_ADDRESS_VERBS}))[ \t]+Sie|"
    r"(?:\bAnsprechpartner(?:in)?|\bKontakt|\bEmpfänger(?:in)?|"
    r"\bAbsender(?:in)?|\bKollege|\bKollegin)[ \t]*(?:ist|heißt|:)?)[ \t]*$"
)
_MIXED_SINGLE_LATIN_NAME_RE: Final = re.compile(rf"\b{LATIN_NAME_TOKEN_PATTERN}\b")
_JSON_PERSON_FIELD_PREFIX_RE: Final = re.compile(
    r'(?i)"(?:recipient|name|person|contact|assignee|owner|sender|from|to|cc|bcc)"\s*:\s*(?:\[\s*)?\"$'
)
_DE_STREET_TAIL_RE: Final = re.compile(r"(?i).*(?:str|strasse|straße|weg|allee|gasse|damm|platz)$")
_DE_NAME_RUN_RE: Final = re.compile(r"[A-Za-zÄÖÜäöüß]+")
_DE_CAMEL_BOUNDARY_RE: Final = re.compile(r"(?<=[a-zäöüß])(?=[A-ZÄÖÜ][a-zäöüß]+$)")
_DE_GLUED_STREET_AFTER_RE: Final = re.compile(rf"[ \t]+{DE_STREET_SUFFIX}")
_DE_PERSON_HEAD_RE: Final = re.compile(r"(?:(?:Herrn|Herr|Frau)|(?:Dr|Prof|Dipl|Ing|Mag)\.?)[ \t]+")
_DE_NAME_PARTICLES: Final[frozenset[str]] = frozenset(
    {"von", "van", "zu", "de", "del", "della", "di", "da", "dos", "la", "ten", "ter"}
)


def infer_gender_from_context(
    text: str,
    start: int,
    end: int,
    original_name: str,
    detector: GenderDetectorProtocol | None = None,
) -> str:
    gender_engine: Final = detector or get_default_gender_detector()
    parts: Final = original_name.split()
    first_name: Final = parts[0] if parts else original_name
    guessed: Final = gender_engine.get_gender(first_name)
    if guessed in {"male", "mostly_male"}:
        return "male"
    if guessed in {"female", "mostly_female"}:
        return "female"
    snippet: Final = text[max(0, start - 30) : min(len(text), end + 50)].lower()
    if re.search(r"\b(she|her|hers|sie|ihr|ihre|ihren|ihrer)\b|她", snippet):
        return "female"
    if re.search(r"\b(he|him|his|er|ihn|ihm|sein|seine|seinen|seinem)\b|他", snippet):
        return "male"
    return "neutral"


def person_name_lang(
    original: str,
    text_lang: str,
    detector: GenderDetectorProtocol | None = None,
) -> str:
    if re.search(r"[一-鿿]", original):
        return "zh"
    if re.search(r"[äöüßÄÖÜ]", original):
        return "de"
    parts: Final = original.split()
    lexicon_parts: Final = tuple(name_lexicon_key(part) for part in parts)
    first: Final = lexicon_parts[0] if lexicon_parts else name_lexicon_key(original)
    if text_lang == "de":
        if first in DE_COMMON_FIRST_NAMES or any(part in DE_COMMON_SURNAMES for part in lexicon_parts):
            return "de"
        gender_engine: Final = detector or get_default_gender_detector()
        return "de" if gender_engine.get_gender(first) == "unknown" else "en"
    if lexicon_parts and lexicon_parts[-1] in DE_COMMON_SURNAMES:
        return "de"
    return "en"


def is_name_word(word: str, excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS) -> bool:
    return len(word) >= 2 and word[0].isupper() and word.lower() not in excluded_words


def _chinese_surname_length(name: str) -> int:
    for surname in CHINESE_COMPOUND_SURNAMES:
        if name.startswith(surname):
            return len(surname)
    return 1 if name and name[0] in CHINESE_SINGLE_SURNAMES else 0


_ZH_NON_NAMES: Final = frozenset(("公司", "管理员", "经理", "程序员", "全员", "全部", "家里", "家人", "家中", "家属"))
_ZH_NAME_SHAPE: Final = re.compile(r"[\u4e00-\u9fff]{2,4}?|[\u4e00-\u9fff]{1,8}(?:·[\u4e00-\u9fff]{1,8}?){1,3}")
_ZH_INTRODUCED_NAME: Final = re.compile(rf"(?:我叫|本人叫)[ \t]*({_ZH_NAME_SHAPE.pattern})(?=$|[，。,；;！!？?])")
_ZH_SCHEDULED_CONTACT: Final = re.compile(rf"(?:请通知|请联系)[ \t]*({_ZH_NAME_SHAPE.pattern})(?=今天|明天|后天)")
_ZH_LIST_LAST_NAME: Final = re.compile(rf"(?<=[和与及])({_ZH_NAME_SHAPE.pattern})(?=$|[，。,；;！!？?])")
_ZH_LIST_GAP: Final = re.compile(rf"(?:{_ZH_NAME_LIST_JOIN}|[ \t\u3000])[ \t\u3000]*$")


def chinese_contact_intro(text: str, start: int) -> int:
    before: Final = text[max(0, start - 20) : start]
    intro: Final = _ZH_PERSON_INTRO_RE.search(before) or _ZH_PERSON_PREFIX_RE.search(before)
    if not intro:
        return start
    left: Final = start - len(intro.group())
    return left - 1 if left and text[left - 1] == "请" else left


def supplemental_chinese_names(text: str, rows: Sequence[DetectedEntity]) -> Iterator[DetectedEntity]:
    people: Final = {r.start: r.end for r in rows if r.entity_type == "PERSON"}
    ends: Final = frozenset(people.values())
    for pattern in (_ZH_INTRODUCED_NAME, _ZH_SCHEDULED_CONTACT, _ZH_TITLED_NAME_RE, _ZH_LIST_LAST_NAME):
        for match in pattern.finditer(text):
            left, right = match.span(1)
            if pattern is _ZH_LIST_LAST_NAME and left - 1 not in ends:
                continue
            name = match[1]
            if name in _ZH_NON_NAMES or name.endswith(("先生", "女士", "老师", "经理", "公司", "部门", "开会")):
                continue
            parts = tuple((i, people[i]) for i in range(left, right) if i in people)
            if (left, right) in parts or any(b > right for _, b in parts):
                continue
            if sum(b - a >= 2 for a, b in parts) > 1:
                continue
            if pattern is _ZH_LIST_LAST_NAME and (
                not parts or not _ZH_NAME_LIST_LABEL.search(text[max(0, left - 20) : left])
            ):
                continue
            if not parts and "·" not in name and not is_plausible_chinese_name(name):
                continue
            yield DetectedEntity(left, right, "PERSON", 0.95, context_validated=True)


_ROOM_FIELD: Final = re.compile(r"(?:^|\n)[ \t]*(?:会议室|会议地点|会场|会议场地)[ \t:：]*(?:\r?\n[ \t]*)?\Z")
_ROOM_NAME: Final = re.compile(r"[\u4e00-\u9fff]{2,3}[厅室]")
_ROOM_ADDRESS: Final = re.compile(
    r"[省市县区镇乡村路街巷道弄号院楼栋幢座层的家宅]|大厦|单元|私人|办公室|工作室|客厅|卧室|[零〇一二三四五六七八九十]+室"
)
_LINE_END: Final = re.compile(r"[ \t]*(?:\r?\n|\Z)")


def is_ocr_layout_label(text: str, start: int, end: int, *, address: bool = False) -> bool:
    """Disambiguate standalone directory headings and explicitly labelled meeting rooms."""
    if not _LINE_END.match(text, end):
        return False
    value: Final = text[start:end]
    if not address and start == 0 and value in ("通讯录", "通讯簿", "地址簿"):
        return True
    return (
        _ROOM_NAME.fullmatch(value) is not None
        and not _ROOM_ADDRESS.search(value)
        and _ROOM_FIELD.search(text, max(0, start - 32), start) is not None
    )


def has_explicit_chinese_name_context(text: str, start: int, end: int) -> bool:
    name: Final = text[start:end]
    if name in _ZH_NON_NAMES or not _ZH_NAME_SHAPE.fullmatch(name):
        return False
    if start == 0 and end == len(text):
        return True
    before: Final = text[max(0, start - 20) : start]
    after: Final = text[end : end + 10]
    return bool(
        _ZH_PERSON_SUFFIX_RE.match(after)
        or _OCR_LABEL_END_RE.search(before)
        or (
            not re.match(r"\s*\d", after)
            and (
                chinese_contact_intro(text, start) < start
                or (_ZH_NAME_LIST_LABEL.search(before) and _ZH_LIST_GAP.search(before))
            )
        )
    )


def is_plausible_chinese_name(name: str) -> bool:
    if not name or name in _ZH_NON_NAMES:
        return False
    if not all("\u4e00" <= ch <= "\u9fff" for ch in name):
        return False
    surname_len: Final = _chinese_surname_length(name)
    if surname_len == 1:
        return len(name) in (2, 3)
    if surname_len == 2:
        return len(name) in (3, 4)
    return False


def _csv_cells(row: str) -> tuple[tuple[int, int], ...]:
    """Keep source offsets for a single CSV record, rejecting malformed quoting."""
    matches: Final = tuple(_CSV_FIELD_RE.finditer(row))
    if sum(match.end() - match.start() for match in matches) != len(row):
        return ()
    return tuple(match.span(1 if match[1] is not None else 2) for match in matches)


def _csv_name_ranges(text: str) -> Iterator[tuple[int, int]]:
    if "," not in text or "\n" not in text or not CJK_CHAR_RE.search(text):
        return
    columns: tuple[int, ...] = ()  # rebind-ok: track header columns until the next table
    width = 0  # rebind-ok: reject rows with a different number of fields
    for line in re.finditer(r"(?m)^[^\r\n]*", text):
        row = line[0]
        cells = _csv_cells(row) if "," in row else ()
        if not columns or len(cells) != width:
            columns = tuple(
                i
                for i, (start, end) in enumerate(cells)
                if row[start:end].strip(" \t\ufeff").lower() in _CSV_NAME_FIELDS
            )
            width = len(cells)
            continue
        for col in columns:
            start, end = cells[col]
            field = row[start:end]
            if is_plausible_chinese_name(field.strip()):
                offset = line.start() + start
                yield offset + len(field) - len(field.lstrip()), offset + len(field.rstrip())


def _is_ocr_name(value: str) -> bool:
    compact: Final = "".join(value.split())
    return compact not in BASE_ZH_PERSON_EXCLUDED_WORDS and is_plausible_chinese_name(compact)


def _chinese_name_list_item(text: str, start: int, end: int) -> re.Match[str] | None:
    item: Final = _ZH_NAME_LIST_ITEM.match(text, start, end)
    if item is None:
        return None
    name: Final = item["name"]
    if not is_plausible_chinese_name(name) or name in BASE_ZH_PERSON_EXCLUDED_WORDS:
        return None
    if name.startswith(("明天", "明日", "后天")) or name.endswith(("团队", "公司", "部门", "项目组")):
        return None
    return None if looks_like_place(text, *item.span("name")) else item


def chinese_name_end(text: str, start: int, end: int, limit: int) -> int:
    # Single-name detectors can consume a conjunction immediately before a space.
    if end - start < 3 or not CJK_CHAR_RE.match(text, start, end):
        return end
    item: Final = _chinese_name_list_item(text, start, limit)
    if item is None or item.start("join") < 0 or not item.start("join") < end <= item.end():
        return end
    return item.start("join") if _chinese_name_list_item(text, item.end(), limit) else end


def find_labeled_chinese_name_ranges(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    for label in _ZH_NAME_LIST_LABEL.finditer(text, start, end):
        cursor = label.end()
        while item := _chinese_name_list_item(text, cursor, end):
            if cursor != label.end() or item.start("join") >= 0:
                yield item.span("name")
            if item.start("join") < 0:
                break
            cursor = item.end()


def find_contextual_chinese_names(text: str) -> Iterator[DetectedEntity]:
    for pattern in (_ZH_EXPLICIT_NAME_RE, _JSON_CONTACT_RE, _ZH_CONTACT_ACTION_RE, PAREN_CONTACT_RE):
        for match in pattern.finditer(text):
            if is_plausible_chinese_name(match[1]):
                yield DetectedEntity(*match.span(1), "PERSON", 0.95, context_validated=True)
    for match in _ZH_TITLED_NAME_RE.finditer(text):
        if is_plausible_chinese_name(match[1]) and match[1] not in BASE_ZH_PERSON_EXCLUDED_WORDS:
            yield DetectedEntity(*match.span(1), "PERSON", 0.9, context_validated=True)
    for match in _OCR_NAME_RE.finditer(text):
        if _is_ocr_name(match[1]):
            yield DetectedEntity(*match.span(1), "PERSON", 0.95, context_validated=True)
    for start, end in _csv_name_ranges(text):
        yield DetectedEntity(start, end, "PERSON", 0.95, context_validated=True)


def has_chinese_person_evidence(text: str, start: int, end: int) -> bool:
    name: Final = text[start:end].strip()
    before: Final = text[max(0, start - 20) : start]
    if not is_plausible_chinese_name(name):
        return bool(_OCR_LABEL_END_RE.search(before) and re.fullmatch(_OCR_VALUE, name)) and _is_ocr_name(name)
    after: Final = text[end : min(len(text), end + 10)]
    if _ZH_PERSON_PREFIX_RE.search(before) or _ZH_PERSON_SUFFIX_RE.search(after):
        return True
    if text.count(name) >= 2:
        return True
    return len(name) >= 3


def has_latin_person_context(text: str, start: int, end: int) -> bool:
    before: Final = text[max(0, start - 40) : start]
    after: Final = text[end : min(len(text), end + 4)]
    has_prefix: Final = bool(
        _LATIN_PERSON_PREFIX_RE.search(before)
        or _EN_SINGLE_PERSON_INTRO_RE.search(before)
        or _ZH_PERSON_INTRO_RE.search(before)
    )
    return has_prefix or bool(re.match(r"\s*[:：]", after))


def is_english_non_name_word(word: str, excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS) -> bool:
    if not word:
        return False
    in_non_names: Final = word in EN_NON_NAME_WORDS or name_lexicon_key(word) in EN_NON_NAME_WORDS
    return in_non_names or word.lower() in excluded_words


def is_non_name_token(word: str, excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS) -> bool:
    if is_english_non_name_word(word, excluded_words):
        return True
    return bool(word) and (word in DE_NAME_STOPWORDS or name_lexicon_key(word) in DE_NAME_STOPWORDS)


def _is_embedded_in_identifier(text: str, start: int, end: int) -> bool:
    left_glued: Final = start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_@")
    right_glued: Final = end < len(text) and (text[end].isalnum() or text[end] in "_@")
    return left_glued or right_glued


def clean_latin_person_span(
    text: str,
    start: int,
    end: int,
    excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
    detector: GenderDetectorProtocol | None = None,
) -> tuple[int, int] | None:
    raw_span: Final = text[start:end]
    if CJK_CHAR_RE.search(raw_span):
        return start, end
    if _is_embedded_in_identifier(text, start, end):
        return None
    cut: Final = re.search(r"[,;:/()\d\n]", raw_span)
    if cut and cut.start() == 0:
        return None
    span_text: Final = raw_span[: cut.start()] if cut else raw_span

    words: Final = tuple(_LATIN_WORD.finditer(span_text))
    valid_indices: Final[list[int]] = [  # mutable-ok: local stack trimmed in CJK trailing-word loop
        idx for idx, match in enumerate(words) if is_name_word(match.group(0), excluded_words)
    ]
    if not valid_indices:
        return None

    if CJK_CHAR_RE.search(text[max(0, start - 24) : start]):
        while len(valid_indices) > 1 and is_english_non_name_word(words[valid_indices[-1]].group(0), excluded_words):
            valid_indices.pop()

    first: Final = words[valid_indices[0]]
    last: Final = words[valid_indices[-1]]
    cleaned_start: Final = start + first.start()
    cleaned_end: Final = start + last.end()
    first_word: Final = first.group(0)

    if first_word.isupper() and len(first_word) <= 4:
        before: Final = text[max(0, cleaned_start - 40) : cleaned_start]
        if not (_LATIN_PERSON_PREFIX_RE.search(before) or _ZH_PERSON_INTRO_RE.search(before)):
            return None
    if cleaned_end < len(text) and re.match(r"\.[A-Za-z0-9]{1,8}(?:\b|$)", text[cleaned_end:]):
        return None

    gender_engine: Final = detector or get_default_gender_detector()
    known_first: Final = gender_engine.get_gender(first_word) != "unknown"
    if not known_first and not has_latin_person_context(text, cleaned_start, cleaned_end):
        return None
    return cleaned_start, cleaned_end


def looks_like_place(text: str, start: int, end: int) -> bool:
    span: Final = text[start:end].strip()
    if not span or not any("\u4e00" <= ch <= "\u9fff" for ch in span):
        return False
    following: Final = text[end : end + 2]
    has_cjk_following: Final = bool(following) and "\u4e00" <= following[0] <= "\u9fff"
    if (
        has_cjk_following
        and not following.startswith(_PLACE_SUFFIX_EXCEPTIONS)
        and following.startswith(_PLACE_SUFFIXES)
    ):
        return True
    return len(span) >= 3 and span.endswith(_PLACE_SUFFIXES)


def extend_cjk_name_left(text: str, start: int, end: int) -> tuple[int, int]:
    if is_plausible_chinese_name(text[start:end]):
        return start, end
    for prefix_len in (2, 1):
        candidate_start = start - prefix_len
        if candidate_start >= 0 and is_plausible_chinese_name(text[candidate_start:end]):
            return candidate_start, end
    return start, end


def extend_latin_name_right(
    text: str,
    start: int,
    end: int,
    excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
) -> tuple[int, int]:
    surrounding: Final = text[max(0, start - 3) : min(len(text), end + 3)]
    if CJK_CHAR_RE.search(text[start:end]) or not CJK_CHAR_RE.search(surrounding):
        return start, end
    cur_end = end  # rebind-ok: extends Latin surname rightwards inside mixed CJK clause
    while len(text[start:cur_end].split()) < 3:
        match = _LATIN_NAME_TAIL_RE.match(text, cur_end)
        if not match:
            break
        word = match.group(1)
        if is_non_name_token(word, excluded_words):
            break
        if name_lexicon_key(word) not in COMMON_LATIN_SURNAMES and not _NAME_CLAUSE_END_RE.match(text, match.end()):
            break
        cur_end = match.end()
    return start, cur_end


def has_german_person_label(text: str, start: int) -> bool:
    return bool(_DE_PERSON_LABEL_RE.search(text[max(0, start - 32) : start]))


def has_german_mixed_person_context(text: str, start: int) -> bool:
    return bool(_DE_MIXED_PERSON_PREFIX_RE.search(text[max(0, start - 64) : start]))


def is_known_contextual_single_name(
    name: str,
    *,
    german_context: bool,
    excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
    detector: GenderDetectorProtocol | None = None,
) -> bool:
    if not name or " " in name:
        return False
    key: Final = name_lexicon_key(name)
    if key in EN_NON_NAME_WORDS or name.lower() in excluded_words:
        return False
    if german_context and name.lower() in DE_NON_NAME_WORDS:
        return False
    if (german_context and key in DE_COMMON_FIRST_NAMES) or key in COMMON_LATIN_SURNAMES:
        return True
    if len(name) <= 2:
        return False
    gender_engine: Final = detector or get_default_gender_detector()
    return gender_engine.get_gender(key.split("-", 1)[0]) != "unknown"


def _contact_name_end(text: str, end: int, excluded_words: AbstractSet[str]) -> int:
    tail: Final = _LATIN_NAME_TAIL_RE.match(text, end)
    if not tail or tail[1].isupper() or is_non_name_token(tail[1], excluded_words):
        return end
    if _is_embedded_in_identifier(text, *tail.span(1)) or re.match(r"\.[\w-]", text[tail.end() : tail.end() + 2]):
        return end
    return tail.end()


def _latin_trigger(prefix: re.Pattern[str]) -> str:
    """Relax word boundaries and allow the final newline accepted by Python's $ anchor."""
    body: Final = prefix.pattern.removesuffix("$").replace(r"\b", "").replace(r"\s", r"[\s\x1c-\x1f]")
    flags: Final = "i" if prefix.flags & re.IGNORECASE else ""
    return rf"(?{flags}:{body.removeprefix('(?i)')})\n?[A-ZÀ-ÖØ-Þ][a-zA-ZÀ-ÖØ-öø-ÿ]"


LATIN_CONTEXT_TRIGGER: Final = "|".join(
    _latin_trigger(pattern) for pattern in (_EN_SINGLE_PERSON_INTRO_RE, _JSON_PERSON_FIELD_PREFIX_RE)
)
ZH_LATIN_CONTEXT_TRIGGER: Final = _latin_trigger(_ZH_PERSON_INTRO_RE)
DE_LATIN_CONTEXT_TRIGGER: Final = _latin_trigger(_DE_MIXED_PERSON_PREFIX_RE)


def _iter_contextual_latin_names(
    text: str,
    *,
    allow_zh: bool,
    allow_de: bool,
    excluded_words: AbstractSet[str],
    detector: GenderDetectorProtocol | None,
) -> Iterator[DetectedEntity]:
    for match in _MIXED_SINGLE_LATIN_NAME_RE.finditer(text):
        name = match.group(0)
        before = text[max(0, match.start() - 64) : match.start()]
        german_ctx = allow_de and bool(_DE_MIXED_PERSON_PREFIX_RE.search(before))
        zh_ctx = allow_zh and bool(_ZH_PERSON_INTRO_RE.search(before))
        english_ctx = bool(_EN_SINGLE_PERSON_INTRO_RE.search(before))
        other_ctx = english_ctx or zh_ctx or bool(_JSON_PERSON_FIELD_PREFIX_RE.search(before))
        if not german_ctx and not other_ctx:
            continue
        if is_known_contextual_single_name(
            name, german_context=german_ctx, excluded_words=excluded_words, detector=detector
        ):
            end = _contact_name_end(text, match.end(), excluded_words) if english_ctx else match.end()
            yield DetectedEntity(match.start(), end, "PERSON", 0.8, lexicon_validated=True, context_validated=True)


def find_contextual_single_latin_names(
    text: str,
    *,
    allow_zh: bool,
    allow_de: bool,
    excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
    detector: GenderDetectorProtocol | None = None,
) -> tuple[DetectedEntity, ...]:
    return tuple(
        _iter_contextual_latin_names(
            text, allow_zh=allow_zh, allow_de=allow_de, excluded_words=excluded_words, detector=detector
        )
    )


def _skip_glued_caps_prefix(text: str, cursor: int) -> int:
    match: Final = _DE_GLUED_CAPS_PREFIX_RE.match(text, cursor)
    if not match or match.end() >= len(text) or not text[match.end()].islower():
        return cursor
    for cut in range(match.end() - 1, cursor, -1):
        if _DE_NAME_TOKEN_RE.match(text, cut):
            return cut
    return cursor


def _scan_de_field_tokens(text: str, start_cursor: int) -> tuple[tuple[tuple[str, int, int], ...], bool]:
    salutation: Final = _DE_SALUTATION_RE.match(text, start_cursor)
    cursor = salutation.end() if salutation else start_cursor  # rebind-ok: advances cursor past titles and name tokens
    while title := _DE_TITLE_RE.match(text, cursor):
        cursor = title.end()

    tokens: Final[list[tuple[str, int, int]]] = []  # mutable-ok: collects up to 3 name tokens
    while len(tokens) < 3:
        if _DE_COMPANY_SUFFIX_RE.match(text, cursor):
            return (), True
        cursor = _skip_glued_caps_prefix(text, cursor)
        match = _DE_NAME_TOKEN_RE.match(text, cursor)
        if not match:
            break
        word = match.group(0)
        if text[match.end() : match.end() + 1] in {".", ",", ";"} or name_lexicon_key(word) in DE_NAME_STOPWORDS:
            break
        tokens.append((word, match.start(), match.end()))
        separator = _DE_NAME_SEPARATOR_RE.match(text, match.end())
        if not separator:
            break
        cursor = separator.end()
    return tuple(tokens), False


def _iter_de_names(text: str) -> Iterator[DetectedEntity]:
    for field_start in _DE_FIELD_START_RE.finditer(text):
        tokens, is_company = _scan_de_field_tokens(text, field_start.end())
        if is_company or not tokens:
            continue
        words = tuple(name_lexicon_key(tok[0]) for tok in tokens)
        if len(tokens) == 1:
            raw_word, _, token_end = tokens[0]
            after = text[token_end : token_end + 1]
            is_valid_single = raw_word.isupper() and words[0] in DE_COMMON_SURNAMES and (not after or after in "\n*")
            if not is_valid_single:
                continue
        if words[0] not in DE_COMMON_FIRST_NAMES and not any(word in DE_COMMON_SURNAMES for word in words):
            continue
        yield DetectedEntity(tokens[0][1], tokens[-1][2], "PERSON", 0.8, lexicon_validated=True)


def find_de_names(text: str, *, enabled: bool = True) -> tuple[DetectedEntity, ...]:
    if not enabled:
        return ()
    return tuple(_iter_de_names(text))


def _de_glued_street_cut(text: str, start: int) -> int | None:
    run: Final = _DE_NAME_RUN_RE.match(text, start)
    if not run or not _DE_GLUED_STREET_AFTER_RE.match(text, run.end()):
        return None
    boundaries: Final = tuple(_DE_CAMEL_BOUNDARY_RE.finditer(run.group(0)))
    return start + boundaries[-1].start() if boundaries else None


def _trim_de_person_head(text: str, start: int, end: int) -> tuple[int, int]:
    cur_start = start  # rebind-ok: strips German salutations and academic titles
    while match := _DE_PERSON_HEAD_RE.match(text, cur_start, end):
        if match.end() >= end:
            break
        cur_start = match.end()
    return cur_start, end


def _trim_de_person_tail(text: str, start: int, end: int) -> tuple[int, int]:
    cur_end = end  # rebind-ok: strips glued German payroll labels and street suffixes
    while match := re.search(r"[ \t]*(\S+)$", text[start:cur_end]):
        if match.start() == 0:
            break
        word_start = start + match.start(1)
        word = match.group(1).rstrip(".,;:")
        is_street_tail = len(word) > 6 and bool(_DE_STREET_TAIL_RE.match(word))
        if word not in DE_NAME_STOPWORDS and not is_street_tail:
            glued = _de_glued_street_cut(text, word_start)
            if glued is None or glued <= start or glued >= cur_end:
                break
            cur_end = glued
            continue
        cur_end = start + match.start()
    return start, cur_end


def german_person_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    head_start, head_end = _trim_de_person_head(text, start, end)
    return _trim_de_person_tail(text, head_start, head_end)


def is_german_name_span(text: str, start: int, end: int) -> bool:
    parts: Final = tuple(name_lexicon_key(part) for part in text[start:end].split())
    if not 1 <= len(parts) <= 3:
        return False
    return parts[0] in DE_COMMON_FIRST_NAMES or any(part in DE_COMMON_SURNAMES for part in parts)


def _is_valid_german_name_word(word: str) -> bool:
    if word.lower() in DE_NON_NAME_WORDS or word in DE_NAME_STOPWORDS:
        return False
    if word[:1].islower() and word.lower() not in _DE_NAME_PARTICLES:
        return False
    if word.isupper() and len(word) > 1:
        return False
    return not bool(_DE_STREET_TAIL_RE.match(word))


def _german_name_shape_ok(text: str, start: int, end: int) -> bool:
    words: Final = text[start:end].split()
    if not 2 <= len(words) <= 3:
        return False
    return all(_is_valid_german_name_word(word) for word in words)


def german_person_span(
    text: str,
    start: int,
    end: int,
    excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
    detector: GenderDetectorProtocol | None = None,
) -> tuple[int, int] | None:
    adj_start, adj_end = german_person_bounds(text, start, end)
    if adj_start >= adj_end:
        return None
    has_mixed_ctx: Final = has_german_mixed_person_context(text, adj_start) and is_known_contextual_single_name(
        text[adj_start:adj_end],
        german_context=True,
        excluded_words=excluded_words,
        detector=detector,
    )
    if has_german_person_label(text, adj_start) or has_mixed_ctx or is_german_name_span(text, adj_start, adj_end):
        return adj_start, adj_end
    if _german_name_shape_ok(text, adj_start, adj_end):
        return adj_start, adj_end
    return None


def _reclassify_one_entity(
    res: RecognizerResultProtocol,
    text: str,
    gender_engine: GenderDetectorProtocol,
) -> DetectedEntity:
    lex_valid: Final = bool(getattr(res, "lexicon_validated", False))
    ctx_valid: Final = bool(getattr(res, "context_validated", False))
    base: Final = DetectedEntity(
        res.start, res.end, res.entity_type, float(res.score), lexicon_validated=lex_valid, context_validated=ctx_valid
    )
    if res.entity_type != "ORGANIZATION":
        return base
    matched_text: Final = text[res.start : res.end].strip()
    words: Final = matched_text.split()
    if not words:
        return base
    if len(words) > 1 and (
        ORG_DESIGNATOR_RE.search(matched_text) or not has_latin_person_context(text, res.start, res.end)
    ):
        return base
    guessed: Final = gender_engine.get_gender(words[0])
    is_person_gender: Final = guessed in {"male", "mostly_male", "female", "mostly_female"}
    has_colleague_ctx: Final = bool(
        re.search(r"\bcolleague\b|\bfriend\b|\bcalled\b", text[max(0, res.start - 30) : res.start].lower())
    )
    if is_person_gender or has_colleague_ctx:
        return DetectedEntity(res.start, res.end, "PERSON", float(res.score))
    return base


def fix_misclassified_entities(
    results: Sequence[RecognizerResultProtocol],
    text: str,
    detector: GenderDetectorProtocol | None = None,
) -> tuple[DetectedEntity, ...]:
    gender_engine: Final = detector or get_default_gender_detector()
    return tuple(_reclassify_one_entity(res, text, gender_engine) for res in results)

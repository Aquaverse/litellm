from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import date, timedelta
from typing import Final

from fastapi import HTTPException

from litellm.caching.dual_cache import DualCache
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.rust_bridge import _rust

from .address_rules import (
    USA_CODE,
    detect_address_country,
    fake_address,
    is_locality_only_address,
    normalize_zh_address,
    zh_address_replay_regex,
)
from .alias_claims import alias_conflicts
from .config import LocalPresidioConfig
from .contact_checks import UNAVAILABLE
from .input_sources import without_ranges
from .lexicons import (
    BASE_EXCLUDED_WORDS,
    CHINESE_SINGLE_SURNAMES,
    COMMON_LATIN_SURNAMES,
    DE_FAKE_LAST_NAMES,
    EMAIL_FAKE_WORDS,
    FAKE_LAST_NAMES,
    FREEFORM_PII_TYPES,
    GENDER_FAKE_POOL,
    IRREVERSIBLE_ENTITY_TYPES,
    OTHER_FAKE_POOL,
    name_lexicon_key,
)
from .models import GenderDetectorProtocol, RecognizerResultProtocol, ReplacementEdit, SpanTuple
from .person_rules import (
    CJK_CHAR_RE,
    fix_misclassified_entities,
    infer_gender_from_context,
    is_name_word,
    person_name_lang,
)
from .recognizers import (
    HORIZONTAL_WHITESPACE,
    HORIZONTAL_WHITESPACE_RE,
    ORG_EDUCATION_RE,
    ORG_LEGAL_SUFFIX_RE,
    canonical_email,
    catalog_metadata_ranges,
    freeform_span_in_field,
    is_non_entity_label,
    json_value_ranges,
    normalize_spans,
    overlaps_ranges,
    redaction_ranges,
    resolve_overlaps,
)

_DOC_IP_BLOCKS: Final[tuple[str, ...]] = ("192.0.2", "198.51.100", "203.0.113")
_LEGACY_GMAIL_TOKEN: Final = re.compile(r"\[GMAIL_[0-9a-f]{20}_\d+\]")
_LEGACY_EMAIL_DOMAIN: Final = re.compile(r"(?:mail[0-9]+|gmail)\.example\.com")
_EN_ONES: Final[tuple[str, ...]] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS: Final[tuple[str, ...]] = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_DE_ONES: Final[tuple[str, ...]] = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_DE_TENS: Final[tuple[str, ...]] = (
    "",
    "",
    "zwanzig",
    "dreißig",
    "vierzig",
    "fünfzig",
    "sechzig",
    "siebzig",
    "achtzig",
    "neunzig",
)
_ZH_DIGITS: Final = "零一二三四五六七八九"

LATIN_TOKEN_CHAR_CLASS: Final = r"A-Za-zÀ-ÖØ-öø-ÿ0-9_"
LATIN_LOWER_TOKEN_CHAR_CLASS: Final = r"a-zà-öø-ÿ0-9_"
_LATIN_TOKEN_CHAR_RE: Final = re.compile(rf"[{LATIN_TOKEN_CHAR_CLASS}]")
_LATIN_LETTER_RE: Final = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

_INTERNATIONAL_CALLING_CODES: Final[tuple[str, ...]] = tuple(
    sorted(
        {
            "1",
            "7",
            "20",
            "27",
            "30",
            "31",
            "32",
            "33",
            "34",
            "36",
            "39",
            "40",
            "41",
            "43",
            "44",
            "45",
            "46",
            "47",
            "48",
            "49",
            "51",
            "52",
            "53",
            "54",
            "55",
            "56",
            "57",
            "58",
            "60",
            "61",
            "62",
            "63",
            "64",
            "65",
            "66",
            "81",
            "82",
            "84",
            "86",
            "90",
            "91",
            "92",
            "93",
            "94",
            "95",
            "98",
            "211",
            "212",
            "213",
            "216",
            "218",
            "220",
            "221",
            "222",
            "223",
            "224",
            "225",
            "226",
            "227",
            "228",
            "229",
            "230",
            "231",
            "232",
            "233",
            "234",
            "235",
            "236",
            "237",
            "238",
            "239",
            "240",
            "241",
            "242",
            "243",
            "244",
            "245",
            "246",
            "248",
            "249",
            "250",
            "251",
            "252",
            "253",
            "254",
            "255",
            "256",
            "257",
            "258",
            "260",
            "261",
            "262",
            "263",
            "264",
            "265",
            "266",
            "267",
            "268",
            "269",
            "290",
            "291",
            "297",
            "298",
            "299",
            "350",
            "351",
            "352",
            "353",
            "354",
            "355",
            "356",
            "357",
            "358",
            "359",
            "370",
            "371",
            "372",
            "373",
            "374",
            "375",
            "376",
            "377",
            "378",
            "380",
            "381",
            "382",
            "383",
            "385",
            "386",
            "387",
            "389",
            "420",
            "421",
            "423",
            "500",
            "501",
            "502",
            "503",
            "504",
            "505",
            "506",
            "507",
            "508",
            "509",
            "590",
            "591",
            "592",
            "593",
            "594",
            "595",
            "596",
            "597",
            "598",
            "599",
            "670",
            "672",
            "673",
            "674",
            "675",
            "676",
            "677",
            "678",
            "679",
            "680",
            "681",
            "682",
            "683",
            "685",
            "686",
            "687",
            "688",
            "689",
            "690",
            "691",
            "692",
            "850",
            "852",
            "853",
            "855",
            "856",
            "880",
            "886",
            "960",
            "961",
            "962",
            "963",
            "964",
            "965",
            "966",
            "967",
            "968",
            "970",
            "971",
            "972",
            "973",
            "974",
            "975",
            "976",
            "977",
            "992",
            "993",
            "994",
            "995",
            "996",
            "998",
        },
        key=len,
        reverse=True,
    )
)

_DEFAULT_HMAC_KEY: Final = b"local-presidio-default-surrogate-key"


def is_cjk_side(ch: str) -> bool:
    return bool(ch) and not ch.isascii() and not ch.isspace()


def is_latin_token_char(ch: str) -> bool:
    return bool(ch) and bool(_LATIN_TOKEN_CHAR_RE.fullmatch(ch))


def restore_key_needs_right_boundary(core: str) -> bool:
    if not core or not _LATIN_LETTER_RE.fullmatch(core[-1]):
        return False
    return not re.search(r"[@\d<>/\\]", core)


def restore_key_allows_bare_possessive_s(core: str) -> bool:
    if not restore_key_needs_right_boundary(core):
        return False
    return re.split(r"[ \t]+", core)[-1] in DE_FAKE_LAST_NAMES


def needs_pad(text: str, index: int, step: int) -> bool:
    if not 0 <= index < len(text):
        return False
    if is_cjk_side(text[index]):
        return True
    outer: Final = index + step
    return text[index].isspace() and 0 <= outer < len(text) and is_cjk_side(text[outer])


def en_number_word(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _EN_TENS[tens] + (f"-{_EN_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        tail: Final = f" {en_number_word(rest)}" if rest else ""
        return f"{_EN_ONES[hundreds]} hundred{tail}"
    return " ".join(_EN_ONES[int(d)] for d in str(n))


def zh_number_word(n: int) -> str:
    if n < 10:
        return _ZH_DIGITS[n]
    if n < 20:
        return "十" + (_ZH_DIGITS[n - 10] if n > 10 else "")
    if n < 100:
        tens, ones = divmod(n, 10)
        return _ZH_DIGITS[tens] + "十" + (_ZH_DIGITS[ones] if ones else "")
    return "".join(_ZH_DIGITS[int(d)] for d in str(n))


def de_number_word(n: int) -> str:
    if n < 20:
        return _DE_ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _DE_TENS[tens] + (_DE_ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head: Final = "ein" if hundreds == 1 else _DE_ONES[hundreds]
        return f"{head}hundert" + (de_number_word(rest) if rest else "")
    return " ".join(_DE_ONES[int(d)] for d in str(n))


def suffix_name(base: str, round_no: int, lang: str = "en") -> str:
    if round_no == 0:
        return base
    if lang == "zh":
        return f"{base}{zh_number_word(round_no)}"
    if lang == "de":
        return f"{base} {de_number_word(round_no).title()}"
    return f"{base} {en_number_word(round_no).title()}"


def organization_education_suffix(original: str) -> str:
    matches: Final = tuple(ORG_EDUCATION_RE.finditer(original))
    return matches[-1].group(0).title() if matches else ""


def fake_organization(original: str, lang: str, n: int) -> str:
    education: Final = organization_education_suffix(original)
    legal: Final = ORG_LEGAL_SUFFIX_RE.search(original)
    combined_suffix: Final = " ".join(filter(None, (education, legal.group(0).strip() if legal else "")))
    is_cjk: Final = bool(CJK_CHAR_RE.search(original)) or (not original and lang == "zh")
    first, second, final_suffix, separator, disambig = (
        (
            ("澄", "岚", "晖", "栖", "青", "霁", "松", "景"),
            ("舟", "川", "原", "岳", "桥", "屿", "禾", "泉"),
            combined_suffix or "科技",
            "",
            zh_number_word,
        )
        if is_cjk
        else (
            ("Alder", "Briar", "Cedar", "Fern", "Lark", "Rowan", "Silver", "Willow"),
            ("Bridge", "Crest", "Grove", "Harbor", "Haven", "Peak", "Vale", "Wood"),
            combined_suffix or ("GmbH" if lang == "de" else "Group"),
            " ",
            en_number_word,
        )
    )

    cycle, slot = divmod(n, len(first) * len(second))
    head, tail = divmod(slot, len(second))
    core_word: Final = first[head] + (second[tail].lower() if separator else second[tail])
    parts: Final = (core_word, disambig(cycle).title(), final_suffix) if cycle else (core_word, final_suffix)
    return separator.join(parts)


def _increment_trailing_number(value: str, increment: int) -> str:
    match: Final = re.search(r"(\d+)(\D*)$", value)
    if not match:
        return f"{value}{increment + 1}"
    digits, suffix = match.groups()
    number: Final = str(int(digits) + increment).zfill(len(digits))
    return f"{value[: match.start(1)]}{number}{suffix}"


def _value_from_numeric_pool(pool: Sequence[str], n: int) -> str:
    if n < len(pool):
        return pool[n]
    return _increment_trailing_number(pool[-1], n - len(pool) + 1)


def _luhn_check_digit(payload: str) -> str:
    total = 0  # rebind-ok: Luhn checksum accumulator
    parity: Final = (len(payload) + 1) % 2
    for index, char in enumerate(payload):
        digit = int(char)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10)


def _group4(value: str) -> str:
    return " ".join(value[idx : idx + 4] for idx in range(0, len(value), 4))


def fake_credit_card(n: int) -> str:
    payload: Final = f"400000{n:09d}"
    return _group4(payload + _luhn_check_digit(payload))


def _iban_check_digits(country: str, bban: str) -> str:
    rearranged: Final = f"{bban}{country}00"
    digits: Final = "".join(str(int(ch, 36)) for ch in rearranged)
    return f"{98 - int(digits) % 97:02d}"


def fake_iban(n: int, lang: str = "en", original: str = "") -> str:
    compact: Final = re.sub(r"\s", "", original).upper()
    country: Final = (
        compact[:2] if re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", compact) else ("DE" if lang == "de" else "GB")
    )
    if country == "DE":
        bban: Final = f"50050201{n:010d}"
        return _group4(f"DE{_iban_check_digits('DE', bban)}{bban}")
    if country == "GB":
        gb_bban: Final = f"WEST{n:014d}"
        return _group4(f"GB{_iban_check_digits('GB', gb_bban)}{gb_bban}")
    target_len: Final = len(compact) if compact else 22
    suffix_width: Final = max(1, target_len - len(country) - len("00SAFE"))
    simulated: Final = f"{country}00SAFE{n + 1:0{suffix_width}d}"
    return _group4(simulated[-target_len:].rjust(target_len, "0"))


def fake_cn_id(n: int) -> str:
    areas: Final = ("110105", "310101", "440106")
    area: Final = areas[n % len(areas)]
    day_index, sequence = divmod(n // len(areas), 1000)
    birthday: Final = date(1950, 1, 1) + timedelta(days=day_index % 36525)
    body: Final = f"{area}{birthday:%Y%m%d}{sequence:03d}"
    weights: Final = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
    check_codes: Final = "10X98765432"
    return body + check_codes[sum(int(d) * w for d, w in zip(body, weights)) % 11]


def fake_ip(n: int, original: str = "") -> str:
    address, _, prefix = original.partition("/")
    suffix: Final = f"/{prefix}" if prefix.isdigit() else ""
    if ":" in address:
        return f"2001:db8::{n + 1:x}{suffix}"
    block, host = divmod(n, 254)
    if block < len(_DOC_IP_BLOCKS):
        return f"{_DOC_IP_BLOCKS[block]}.{host + 1}{suffix}"
    network, subnet = divmod(block - len(_DOC_IP_BLOCKS), 256)
    return f"198.{18 + network % 2}.{subnet}.{host + 1}{suffix}"


def fake_mac(n: int, original: str) -> str:
    compact: Final = f"02{n + 1:010x}"
    if "." in original:
        return ".".join(compact[index : index + 4] for index in range(0, 12, 4))
    separator: Final = "-" if "-" in original else ":"
    return separator.join(compact[index : index + 2] for index in range(0, 12, 2))


def fake_url(n: int, original: str) -> str:
    scheme, separator, _ = original.partition("://")
    prefix: Final = f"{scheme.lower()}://" if separator and scheme.lower() in {"http", "https"} else ""
    return f"{prefix}pii-{n + 1:06d}.invalid/"


def stable_changed_digits(seed: str, original: str, hmac_key: bytes = _DEFAULT_HMAC_KEY) -> str:
    result: Final[list[str]] = []  # mutable-ok: builds deterministic per-digit replacement string
    block = 0  # rebind-ok: HMAC counter block index
    while len(result) < len(original):
        digest = hmac.new(hmac_key, f"{seed}:{block}".encode(), hashlib.sha256).digest()
        for val in digest:
            if len(result) >= len(original):
                break
            old = int(original[len(result)])
            result.append(str((old + 1 + val % 9) % 10))
        block += 1
    return "".join(result)


def _valid_email_alias_local(local: str, original: str) -> bool:
    username: Final = original.partition("@")[0].partition("+")[0]
    return (
        len(local) <= 64
        and local.partition("+")[0].casefold() != username.casefold()
        and re.fullmatch(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*(?:\+[a-z0-9_-]+)?", local, re.I) is not None
    )


def _legacy_email_alias(alias: str, original: str) -> bool:
    if _LEGACY_GMAIL_TOKEN.fullmatch(alias):
        return original.lower().endswith("@gmail.com")
    local, _, domain = alias.partition("@")
    return bool(_LEGACY_EMAIL_DOMAIN.fullmatch(domain)) and _valid_email_alias_local(local, original)


def _fake_email_local(n: int, original: str, hmac_key: bytes = _DEFAULT_HMAC_KEY) -> str:
    local: Final = original.rsplit("@", 1)[0] if "@" in original else original
    main, plus, original_tag = local.partition("+")
    word_index: Final = n * 3

    def next_word(offset: int = 0) -> str:
        return EMAIL_FAKE_WORDS[(word_index + offset) % len(EMAIL_FAKE_WORDS)]

    pieces: Final = re.split(r"([._-])", main)
    component_index = 0  # rebind-ok: tracks fake word slot per email token
    rendered: Final[list[str]] = []  # mutable-ok: builds structured fake email local part
    for piece in pieces:
        if piece in {".", "_", "-"}:
            rendered.append(piece)
            continue
        if not piece:
            continue
        word = next_word(component_index)
        component_index += 1
        match = re.fullmatch(r"([A-Za-z]*)(\d+)", piece)
        if match:
            prefix, digits = match.groups()
            fake_prefix = word if len(prefix) != 1 else word[0]
            rendered.append(
                fake_prefix + stable_changed_digits(f"email:{original}:{n}:{component_index}", digits, hmac_key)
            )
        elif len(piece) == 1 and piece.isalpha():
            rendered.append(word[0])
        elif piece.isalpha() and len(piece) > 3 and name_lexicon_key(piece[1:]) in COMMON_LATIN_SURNAMES:
            rendered.append(word[0] + next_word(component_index))
            component_index += 1
        else:
            rendered.append(word)
    core: Final = "".join(rendered) or next_word()
    tag_word: Final = next_word(component_index) if plus else ""
    tag: Final = (
        f"+{next_word(component_index + 1)}" if plus and tag_word == original_tag.casefold() else plus + tag_word
    )
    # Put the disambiguator before '+' because mail providers may ignore the tag for delivery.
    suffix: Final = hmac.new(hmac_key, f"mailbox:{original}:{n}".encode(), hashlib.sha256).hexdigest()[:12]
    candidate: Final = core + suffix + tag
    if _valid_email_alias_local(candidate, original) and core.casefold() != main.casefold():
        return candidate
    return next_word(1) + suffix + tag


def fake_email(n: int, original: str = "", domain: str = "", hmac_key: bytes = _DEFAULT_HMAC_KEY) -> str:
    target_domain: Final = original.rpartition("@")[2] if "@" in original else domain or "example.com"
    if not original:
        base_word: Final = EMAIL_FAKE_WORDS[n % len(EMAIL_FAKE_WORDS)]
        round_no: Final = n // len(EMAIL_FAKE_WORDS)
        local: Final = f"{base_word}-{en_number_word(round_no).replace(' ', '-')}" if round_no else base_word
        return f"{local}@{target_domain}"
    return f"{_fake_email_local(n, original, hmac_key)}@{target_domain}"


def _international_calling_code(digits: str) -> str:
    return next((code for code in _INTERNATIONAL_CALLING_CODES if digits.startswith(code)), digits[:2])


def phone_profile(original: str, lang: str) -> tuple[str, str]:
    compact: Final = re.sub(r"[\s()./-]", "", original)
    cn_nat: Final = compact.removeprefix("+86").removeprefix("0086")
    if re.fullmatch(r"14[0-4]\d{10}", cn_nat):
        return "CN", "iot"
    if compact.startswith(("+49", "0049")):
        de_nat: Final = compact[3:] if compact.startswith("+49") else compact[4:]
        return "DE", "mobile" if de_nat.startswith(("15", "16", "17")) else "landline"
    is_de_national: Final = (
        "/" in original or compact.startswith(("015", "016", "017", "030", "040", "069", "089"))
    ) and bool(re.fullmatch(r"0\d{6,12}", compact))
    if is_de_national:
        return "DE", "mobile" if compact.startswith(("015", "016", "017")) else "landline"
    if compact.startswith(("+86", "0086")):
        return "CN", "mobile" if re.fullmatch(r"1[3-9]\d{9}", cn_nat) else "landline"
    if re.fullmatch(r"1[3-9]\d{9}", compact):
        return "CN", "mobile"
    if lang == "zh" and re.fullmatch(r"0(?:10|2\d)\d{7,9}", compact):
        return "CN", "landline"
    if re.fullmatch(r"0\d{6,12}", compact):
        return ("DE", "landline") if lang != "zh" else ("CN", "landline")
    if compact.startswith(("+1", "001")) or re.fullmatch(r"[2-9]\d{9}", compact):
        return "US", "unknown"
    if compact.startswith("+") and len(compact) > 1:
        return f"INTL:{_international_calling_code(compact[1:])}", "unknown"
    return ("CN", "unknown") if lang == "zh" else ("US", "unknown")


def fake_phone(original: str, lang: str, n: int, hmac_key: bytes = _DEFAULT_HMAC_KEY, *, scoped: bool = False) -> str:
    compact: Final = re.sub(r"[\s()./-]", "", original)
    country, kind = phone_profile(original, lang)

    def changed(digits: str, label: str) -> str:
        return stable_changed_digits(f"phone:{original}:{n}:{label}", digits, hmac_key)

    def cn_prefix() -> str:
        stripped: Final = original.lstrip()
        if stripped.startswith("+86"):
            return "+86 "
        if stripped.startswith("0086"):
            return "0086 "
        return ""

    def format_cn(national: str, first_group: int, second_group: int) -> str:
        source: Final = re.sub(r"^(?:\+?86|0086)[ \t.-]?", "", original.strip())
        sep_match: Final = re.fullmatch(rf"\d{{{first_group}}}([ \t.-])\d{{{second_group}}}\1\d+", source)
        if sep_match:
            sep: Final = sep_match.group(1)
            return cn_prefix() + sep.join(
                (
                    national[:first_group],
                    national[first_group : first_group + second_group],
                    national[first_group + second_group :],
                )
            )
        return cn_prefix() + national

    if country == "DE":
        intl: Final = compact.startswith(("+49", "0049"))
        de_nat: Final = compact.removeprefix("+49").removeprefix("0049")
        pref_len: Final = (
            (3 if intl else 4)
            if kind == "mobile"
            else (
                2
                if intl and de_nat.startswith(("30", "40", "69", "89"))
                else (
                    3
                    if not intl and de_nat.startswith(("030", "040", "069", "089"))
                    else min(4 if de_nat.startswith("0") else 3, len(de_nat) - 4)
                )
            )
        )
        sub: Final = changed(de_nat[pref_len:], "de-subscriber")
        return f"+49-{de_nat[:pref_len]}-{sub}" if intl else f"{de_nat[:pref_len]}-{sub}"

    cn_nat: Final = compact.removeprefix("+86").removeprefix("0086")
    if scoped and country == "CN" and kind in {"iot", "mobile"}:
        return format_cn(cn_nat[:3] + changed(cn_nat[3:], "cn-" + kind), 3, 5 if kind == "iot" else 4)
    if country == "CN" and kind == "iot":
        mid_iot: Final = "".join(str((int(d) + 1) % 10) for d in cn_nat[3:8])
        return format_cn(cn_nat[:3] + mid_iot + changed(cn_nat[8:], "cn-iot-tail"), 3, 5)
    if country == "CN" and kind == "mobile":
        mid_mob: Final = "".join(str((int(d) + 1) % 10) for d in cn_nat[3:7])
        return format_cn(cn_nat[:3] + mid_mob + changed(cn_nat[7:], "cn-mobile-tail"), 3, 4)
    if country == "CN" and kind == "landline":
        area: Final = cn_nat[:3] if cn_nat.startswith(("010", "02")) else cn_nat[:4]
        return f"{cn_prefix()}{area}-{changed(cn_nat[len(area) :], 'cn-landline')}"
    if country == "US":
        raw_digits: Final = re.sub(r"\D", "", original)
        us_digits: Final = raw_digits[1:] if len(raw_digits) == 11 and raw_digits.startswith("1") else raw_digits
        us_area: Final = (
            us_digits[:3] if len(us_digits) == 10 and us_digits[0] not in "01" and us_digits[:3] != "555" else "212"
        )
        us_sub: Final = us_digits[3:] if len(us_digits) == 10 else us_digits[-7:]
        raw_fake_sub: Final = changed(us_sub, "nanp-subscriber")
        fake_sub: Final = str(2 + int(raw_fake_sub[0])) + raw_fake_sub[1:] if raw_fake_sub[0] in "01" else raw_fake_sub
        return f"+1-{us_area}-{fake_sub[:3]}-{fake_sub[3:]}"
    if country.startswith("INTL:"):
        code: Final = country.split(":", 1)[1]
        intl_nat: Final = compact[1 + len(code) :]
        keep: Final = min(2, max(1, len(intl_nat) - 4))
        return f"+{code}-{intl_nat[:keep]}-{changed(intl_nat[keep:], 'intl-subscriber')}"
    if lang == "zh":
        return format_cn("1860001" + changed("0001", "cn-fallback"), 3, 4)
    fb: Final = changed("5550100", "nanp-fallback")
    safe_fb: Final = str(2 + int(fb[0])) + fb[1:] if fb[0] in "01" else fb
    return f"+1-212-{safe_fb[:3]}-{safe_fb[3:]}"


def _split_phone_country_prefix(value: str, country: str) -> tuple[str, str]:
    prefix_patterns: Final[Mapping[str, str]] = {
        "CN": r"^\s*((?:\+86|0086)[ \t.-]*)(.+)$",
        "DE": r"^\s*((?:\+49|0049)[ \t.-]*)(.+)$",
        "US": r"^\s*((?:\+1|001)[ \t.-]*)(.+)$",
    }
    pattern: Final = (
        rf"^\s*(\+{re.escape(country.split(':', 1)[1])}[ \t.-]*)(.+)$"
        if country.startswith("INTL:")
        else prefix_patterns.get(country, "")
    )
    if not pattern:
        return "", value.strip()
    match: Final = re.match(pattern, value)
    return (match.group(1), match.group(2).strip()) if match else ("", value.strip())


def _derived_phone_restore_pairs(original: str, fake: str, lang: str) -> tuple[tuple[str, str], ...]:
    country, _ = phone_profile(fake, lang)
    orig_prefix, orig_nat_raw = _split_phone_country_prefix(original, country)
    _, fake_nat_raw = _split_phone_country_prefix(fake, country)
    orig_nat_digits: Final = re.sub(r"\D", "", orig_nat_raw)
    fake_nat_digits: Final = re.sub(r"\D", "", fake_nat_raw)
    if len(fake_nat_digits) < 7 or len(orig_nat_digits) < 7:
        return ()
    orig_nat_target: Final = orig_nat_raw or original
    pairs: Final[list[tuple[str, str]]] = [  # mutable-ok: collects derived phone format pairs
        (fake_nat_raw, orig_nat_target),
        (fake_nat_digits, orig_nat_target),
    ]
    if country == "CN" and len(fake_nat_digits) == 11 and len(orig_nat_digits) == 11:
        f_head, f_mid, f_tail = fake_nat_digits[:3], fake_nat_digits[3:7], fake_nat_digits[7:]
        o_head, o_tail = orig_nat_digits[:3], orig_nat_digits[7:]
        pairs.extend(
            (
                (f"{f_head} {f_mid} {f_tail}", orig_nat_target),
                (f"{f_head}-{f_mid}-{f_tail}", orig_nat_target),
                (f"{f_head}****{f_tail}", f"{o_head}****{o_tail}"),
                (f"{f_head} **** {f_tail}", f"{o_head} **** {o_tail}"),
            )
        )
        if orig_prefix:
            pairs.extend(
                (
                    (f"+86{fake_nat_digits}", original),
                    (f"+86 {fake_nat_digits}", original),
                    (f"+86 {f_head} {f_mid} {f_tail}", original),
                    (f"+86-{f_head}-{f_mid}-{f_tail}", original),
                )
            )
    elif country == "US" and len(fake_nat_digits) == 10 and len(orig_nat_digits) == 10:
        f_area, f_ex, f_line = fake_nat_digits[:3], fake_nat_digits[3:6], fake_nat_digits[6:]
        pairs.extend(
            (
                (f"{f_area}-{f_ex}-{f_line}", orig_nat_target),
                (f"({f_area}) {f_ex}-{f_line}", orig_nat_target),
                (f"{f_area} {f_ex} {f_line}", orig_nat_target),
            )
        )
    return tuple(pairs)


def _fallback_other_entity_value(entity_type: str, n: int, original: str, lang: str) -> str:
    if entity_type == "STREET_ADDRESS":
        return fake_address(USA_CODE, n)
    if entity_type == "CREDIT_CARD":
        return fake_credit_card(n)
    if entity_type == "CN_ID_CARD":
        return fake_cn_id(n)
    formatted: Final[Mapping[str, str]] = {
        "US_BANK_NUMBER": f"{900000000 + n:09d}",
        "US_SSN": f"900-{n // 10000 + 1:02d}-{n % 10000:04d}",
        "US_DRIVER_LICENSE": f"D{1000000 + n:07d}",
        "DE_TAX_ID": f"{70000000000 + n:011d}",
        "DE_SV_NUMBER": f"{70000000 + n:08d}A{100 + n:03d}",
    }
    if entity_type in formatted:
        return formatted[entity_type]
    chinese: Final = bool(CJK_CHAR_RE.search(original))
    names: Final = ("青岚", "云杉", "松泉", "晨曦") if chinese else ("Silverbrook", "Pinecrest", "Everglen", "Oakvale")
    cycle, index = divmod(n, len(names))
    return suffix_name(names[index], cycle, "zh" if chinese else ("de" if lang == "de" else "en"))


def fake_other_value(
    entity_type: str,
    lang: str,
    n: int,
    original: str = "",
    hmac_key: bytes = _DEFAULT_HMAC_KEY,
) -> str:
    if entity_type == "PHONE_NUMBER":
        return fake_phone(original, lang, n, hmac_key)
    if entity_type == "IBAN_CODE":
        return fake_iban(n, lang, original)
    if entity_type == "EMAIL_ADDRESS":
        return fake_email(n, original, hmac_key=hmac_key)
    if entity_type == "IP_ADDRESS":
        return fake_ip(n, original)
    if entity_type == "MAC_ADDRESS":
        return fake_mac(n, original)
    if entity_type == "URL":
        return fake_url(n, original)
    if entity_type == "US_PASSPORT":
        return f"900{n + 1:06d}" if original.isdigit() else f"X{n + 1:08d}"
    if entity_type == "WECHAT_ID":
        return f"wx_contact_{n + 1:06d}"
    if entity_type == "ORGANIZATION":
        return fake_organization(original, lang, n)
    if entity_type in {"DATE_OF_BIRTH", "DE_BIRTHDATE"}:
        seed: Final = hmac.digest(hmac_key, f"birthdate:{original}".encode(), "sha256")
        fake: Final = date(1950, 1, 1) + timedelta(days=(int.from_bytes(seed[:4], "big") + n) % 21915)
        if "年" in original:
            return f"{fake.year}年{fake.month}月{fake.day}日"
        if "." in original:
            return fake.strftime("%d.%m.%Y")
        return fake.strftime("%Y/%m/%d") if "/" in original else fake.isoformat()
    pool: Final = OTHER_FAKE_POOL.get(lang, OTHER_FAKE_POOL["en"]).get(entity_type)
    if pool:
        return _value_from_numeric_pool(pool, n)
    return _fallback_other_entity_value(entity_type, n, original, lang)


class FakeValueAllocator:
    MAX_ATTEMPTS: Final = 10000

    def __init__(self, blocked_values: Iterable[str] = ()) -> None:
        self.blocked: Final[set[str]] = {str(v).lower() for v in blocked_values}  # mutable-ok: stateful allocator set
        self.used: Final[set[str]] = set()  # mutable-ok: tracks handed-out fake values
        self.counters: Final[dict[str, int]] = {}  # mutable-ok: per-entity counter state

    def block(self, values: Iterable[str]) -> None:
        for val in values:
            text = str(val)
            self.blocked.add(text.lower())
            compact = re.sub(r"[ -]", "", text)
            if compact.isdigit() and 13 <= len(compact) <= 19:
                self.blocked.add(_group4(compact))
            self.blocked.update(part.lower() for part in text.split() if part)

    def allocate(self, key: str, make: Callable[[int], str], *, reserve: bool = True, exclude_name: str = "") -> str:
        n = self.counters.get(key, 0)  # rebind-ok: advances allocation counter until non-colliding fake found
        for _ in range(max(1, self.MAX_ATTEMPTS)):
            candidate = make(n)
            n += 1
            low = candidate.lower()
            if low in self.used or low in self.blocked:
                continue
            if exclude_name and exclude_name in candidate.casefold():
                continue
            self.counters[key] = n
            if reserve:
                self.used.add(low)
            return candidate
        raise RuntimeError(f"unable to allocate a unique fake value for {key!r} after {self.MAX_ATTEMPTS} attempts")


_SURNAMES: Final = tuple(sorted(CHINESE_SINGLE_SURNAMES))
_GIVEN_CHARS: Final = (
    "安博成辰春丹德东芳飞峰光海涵浩华辉嘉杰锦静俊凯兰乐磊林明宁平琪清秋然瑞珊思涛婷文欣星轩阳瑶一颖宇雨远悦云泽志子"
)


def _visual_email(original: str, key: bytes) -> Callable[[int], str]:
    # A short reserved domain keeps the whole alias legible inside a small table cell.
    digest: Final = hmac.digest(key, original.encode("utf-8", "surrogatepass"), "sha256")
    slot: Final = int.from_bytes(digest[:8], "big")
    return lambda n: f"{(slot + n) % 900000 + 100000}@x.test"


def _managed_candidate(
    original: str, kind: str, lang: str, key: bytes, detector: GenderDetectorProtocol | None
) -> Callable[[int], str] | None:
    seed: Final = hmac.digest(key, f"{kind}:{original}".encode("utf-8", "surrogatepass"), "sha256")
    slot: Final = int.from_bytes(seed[:8], "big")
    if kind == "PERSON":
        language: Final = person_name_lang(original, lang, detector)
        gender: Final = infer_gender_from_context(original, 0, len(original), original, detector)
        names: Final = GENDER_FAKE_POOL[language][gender]
        if language == "zh":
            return lambda n: (
                _SURNAMES[(slot + n) % len(_SURNAMES)]
                + _GIVEN_CHARS[(slot // len(_SURNAMES) + n) % len(_GIVEN_CHARS)]
                + names[(slot // (len(_SURNAMES) * len(_GIVEN_CHARS)) + n) % len(names)][-1]
            )
        surnames: Final = DE_FAKE_LAST_NAMES if language == "de" else FAKE_LAST_NAMES
        return lambda n: f"{names[(slot + n) % len(names)]} {surnames[(slot // len(names) + n) % len(surnames)]}"
    if kind == "STREET_ADDRESS":
        country: Final = detect_address_country(original)
        if is_locality_only_address(country, original):
            return None
        return lambda n: fake_address(country, (slot + n * (1 + slot // 99000 % 98999)) % 99000, original)
    if kind == "PHONE_NUMBER":
        return lambda n: fake_phone(original, lang, n, key, scoped=True)
    if kind == "US_SSN":
        return lambda n: _fallback_other_entity_value(kind, (slot + n) % 980000, original, lang)
    limit: Final = {
        "IP_ADDRESS": 65534,
        "DE_SV_NUMBER": 900,
        "ORGANIZATION": 64000,
        "ENTERPRISE_TERM": 4000,
        "CREDIT_CARD": 1000000000,
        "CN_ID_CARD": 109575000,
    }.get(kind, 999999)
    return lambda n: fake_other_value(kind, lang, (slot + n) % limit, original, key)


def request_anonymizer(
    config: LocalPresidioConfig,
    blocked_values: Iterable[str],
    segments: Iterable[tuple[str, Sequence[SpanTuple], str]],
    *,
    gender_detector: GenderDetectorProtocol | None = None,
    alias_scope: str | None = None,
    alias_cache: DualCache | None = None,
    visual: bool = False,
) -> ConversationAnonymizer:
    """Reserve all originals before allocating a single alias space for the request."""
    engine: Final = ConversationAnonymizer(
        blocked_values,
        hmac_key=config.scope_hash_key,
        excluded_words=BASE_EXCLUDED_WORDS | config.extra_excluded_words,
        gender_detector=gender_detector,
        visual=visual,
    )
    if alias_scope is not None:
        ttl: Final = config.session_map_ttl_seconds if alias_scope and not config.default_no_retention else 0
        scope: Final = f"managed-alias:v1:{config.policy_version}:{alias_scope}".encode()
        key: Final = hmac.digest(config.scope_hash_key, scope, "sha256") if ttl > 0 else os.urandom(32)
        engine.register_managed(segments, key, ttl, None if config.local_only else alias_cache)
        return engine
    for text, spans, lang in segments:
        engine.register(text, spans, lang)
    return engine


class ConversationAnonymizer:
    def __init__(
        self,
        blocked_values: Iterable[str] = (),
        *,
        hmac_key: bytes = _DEFAULT_HMAC_KEY,
        excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
        gender_detector: GenderDetectorProtocol | None = None,
        visual: bool = False,
        hidden_entities: frozenset[str] = frozenset(),
    ) -> None:
        self._visual: Final = visual
        self._hidden_entities: Final = hidden_entities
        self._hmac_key: Final = hmac_key
        self._excluded_words: Final = excluded_words
        self._gender_detector: Final = gender_detector
        self.allocator: Final = FakeValueAllocator()
        self.allocator.block(blocked_values)
        self.entity_map: Final[dict[str, str]] = {}  # mutable-ok: session original->fake map
        self.entity_types: Final[dict[str, str]] = {}  # mutable-ok: session original->type map
        self.entity_languages: Final[dict[str, str]] = {}  # mutable-ok: session original->lang map
        self.model_retry_pending: Final[set[str]] = set()  # mutable-ok: pending LLM retry originals
        self.model_attempts: Final[dict[str, int]] = {}  # mutable-ok: per-original LLM attempt counter
        self.suffixed: Final[set[str]] = set()  # mutable-ok: tracks number-word suffixed names
        self.first_name_map: Final[dict[str, str]] = {}  # mutable-ok: first-name consistency map
        self.last_name_map: Final[dict[str, str]] = {}  # mutable-ok: surname consistency map
        self.legacy_email_tokens: Final[dict[str, str]] = {}  # mutable-ok: restore pre-migration replies
        self._literal_regex: re.Pattern[str] | None = None
        self._literal_regex_size: int = -1
        self._literal_index: _rust.PresidioTextIndex | None = None
        self._literal_index_size: int = -1

    def register_managed(
        self,
        segments: Iterable[tuple[str, Sequence[SpanTuple], str]],
        key: bytes,
        ttl: int,
        cache: DualCache | None,
    ) -> None:
        factories: Final[dict[str, Callable[[int], str]]] = {}  # mutable-ok: keep factories only for this request
        for text, spans, lang in segments:
            for start, end, kind, _ in spans:
                value = canonical_email(text[start:end]) if kind == "EMAIL_ADDRESS" else text[start:end]
                if value in factories or kind in IRREVERSIBLE_ENTITY_TYPES:
                    continue
                factory = (
                    _visual_email(value, key)
                    if self._visual and kind == "EMAIL_ADDRESS"
                    else _managed_candidate(value, kind, lang, key, self._gender_detector)
                )
                if factory is not None:
                    factories[value] = factory
                    self.entity_types[value] = kind
                    self.entity_languages[value] = lang

        pending = tuple(sorted(factories))  # rebind-ok: retry only aliases already owned by another source
        slots: Final = {value: str(i) for i, value in enumerate(pending)}
        for _ in range(16):
            # Previously issued aliases take priority over the order of the current request.
            # Let the atomic claim choose the owner when several candidates coincide.
            batch = {
                value: self.allocator.allocate(
                    slots[value],
                    factories[value],
                    reserve=ttl <= 0,
                    exclude_name=value.casefold() if self.entity_types[value] == "PERSON" else "",
                )
                for value in pending
            }
            conflicts = alias_conflicts(batch, key, ttl, cache) if ttl > 0 else frozenset[str]()
            self.entity_map.update((src, alias) for src, alias in batch.items() if src not in conflicts)
            if not conflicts:
                return
            pending = tuple(sorted(conflicts))
        raise HTTPException(503, "privacy_alias_unavailable")

    def _name_candidate(self, pool: Sequence[str], n: int, lang: str) -> str:
        round_no: Final = n // len(pool)
        candidate: Final = suffix_name(pool[n % len(pool)], round_no, lang)
        if round_no > 0:
            self.suffixed.add(candidate)
        return candidate

    def _allocate_person_first(self, gender: str, name_lang: str) -> str:
        pool: Final = GENDER_FAKE_POOL.get(name_lang, GENDER_FAKE_POOL["en"]).get(
            gender, GENDER_FAKE_POOL["en"]["neutral"]
        )
        return self.allocator.allocate(
            f"PERSON_{gender}_{name_lang}",
            lambda n: self._name_candidate(pool, n, name_lang),
        )

    def _allocate_person_last(self, name_lang: str = "en") -> str:
        pool: Final = DE_FAKE_LAST_NAMES if name_lang == "de" else FAKE_LAST_NAMES
        return self.allocator.allocate(
            f"PERSON_LAST_NAME:{name_lang}",
            lambda n: self._name_candidate(pool, n, name_lang),
        )

    def _register_person(self, text: str, start: int, end: int, lang: str) -> None:
        original: Final = text[start:end]
        if original in self.entity_map:
            return
        name_lang: Final = person_name_lang(original, lang, self._gender_detector)
        inferred: Final = infer_gender_from_context(text, start, end, original, self._gender_detector)
        before: Final = text[max(0, start - 24) : start]
        gender: Final = (
            "male"
            if re.search(r"\bHerrn?[ \t]*$", before)
            else ("female" if re.search(r"\bFrau[ \t]*$", before) else inferred)
        )
        parts: Final = original.split()
        self.allocator.block(parts)

        if len(parts) >= 2:
            orig_first, orig_last = parts[0], parts[-1]
            fake_first: Final = self.first_name_map.get(orig_first) or self._allocate_person_first(gender, name_lang)
            if name_lang in {"en", "de"}:
                fake_last: Final = self.last_name_map.get(orig_last) or self._allocate_person_last(name_lang)
                en_de_fake: Final = f"{fake_first} {fake_last}"
                if fake_first in self.suffixed or fake_last in self.suffixed:
                    self.suffixed.add(en_de_fake)
                self.last_name_map.setdefault(orig_last, fake_last)
                if orig_last not in self.entity_map and is_name_word(orig_last, self._excluded_words):
                    self.entity_map[orig_last] = fake_last
                self.entity_map[original] = en_de_fake
            else:
                self.entity_map[original] = fake_first
            self.first_name_map.setdefault(orig_first, fake_first)
            if (
                name_lang in {"en", "de"}
                and orig_first not in self.entity_map
                and is_name_word(orig_first, self._excluded_words)
            ):
                self.entity_map[orig_first] = fake_first
            return

        if name_lexicon_key(original) in COMMON_LATIN_SURNAMES:
            pool_lang: Final = name_lang if name_lang in {"de", "en"} else "en"
            lone_fake: Final = self.last_name_map.get(original) or self._allocate_person_last(pool_lang)
            self.last_name_map.setdefault(original, lone_fake)
            self.entity_map[original] = lone_fake
            return

        single_fake: Final = self.first_name_map.get(original) or self._allocate_person_first(gender, name_lang)
        self.first_name_map.setdefault(original, single_fake)
        self.entity_map[original] = single_fake

    def _register_other(self, original: str, entity_type: str, lang: str) -> None:
        if original in self.entity_map:
            return
        if entity_type in IRREVERSIBLE_ENTITY_TYPES:
            self.entity_map[original] = f"[REDACTED:{entity_type}]"
            return
        if entity_type == "CREDIT_CARD":
            self.allocator.block((original,))
        if entity_type == "STREET_ADDRESS":
            country: Final = detect_address_country(original)
            if is_locality_only_address(country, original):
                return
            self.entity_map[original] = self.allocator.allocate(
                f"STREET_ADDRESS:{country}",
                lambda n: fake_address(country, n, original),
            )
            return
        self.entity_map[original] = self.allocator.allocate(
            entity_type,
            _visual_email(original, self._hmac_key)
            if self._visual and entity_type == "EMAIL_ADDRESS"
            else lambda n: fake_other_value(entity_type, lang, n, original, self._hmac_key),
        )

    def register(self, text: str, spans: Sequence[SpanTuple], lang: str) -> None:
        resolved: Final = resolve_overlaps(spans)
        persons: Final = sorted(
            (s for s in resolved if s[2] == "PERSON"),
            key=lambda s: (-1 if " " in text[s[0] : s[1]] else 0, s[0]),
        )
        for start, end, _, _ in persons:
            previous = set(self.entity_map)
            self._register_person(text, start, end, lang)
            for orig in set(self.entity_map) - previous:
                self.entity_types[orig] = "PERSON"
                self.entity_languages[orig] = lang

        for start, end, entity_type, _ in resolved:
            if entity_type != "PERSON":
                raw_orig = canonical_email(text[start:end]) if entity_type == "EMAIL_ADDRESS" else text[start:end]
                orig = (
                    normalize_zh_address(raw_orig)
                    if entity_type == "STREET_ADDRESS"
                    else (HORIZONTAL_WHITESPACE_RE.sub(" ", raw_orig) if entity_type == "ORGANIZATION" else raw_orig)
                )
                self._register_other(orig, entity_type, lang)
                self.entity_types.setdefault(orig, entity_type)
                self.entity_languages.setdefault(orig, lang)

    def apply_model_replacements(
        self,
        replacements: Mapping[str, str],
        expected_fallbacks: Mapping[str, str],
    ) -> int:
        changed = 0  # rebind-ok: counts accepted overrides
        for original, replacement in replacements.items():
            fallback = expected_fallbacks.get(original)
            if not fallback or self.entity_map.get(original) != fallback:
                continue
            self.entity_map[original] = replacement
            if self.first_name_map.get(original) == fallback:
                self.first_name_map[original] = replacement
            if self.last_name_map.get(original) == fallback:
                self.last_name_map[original] = replacement
            self.suffixed.discard(fallback)
            self.allocator.used.add(replacement.lower())
            changed += 1
        if changed:
            self._literal_regex = None
            self._literal_regex_size = -1
        return changed

    def record_model_attempt(
        self,
        expected_fallbacks: Mapping[str, str],
        accepted: Mapping[str, str],
        max_attempts: int = 2,
    ) -> None:
        for original in expected_fallbacks:
            if original in accepted:
                self.model_retry_pending.discard(original)
                self.model_attempts.pop(original, None)
                continue
            attempts = self.model_attempts.get(original, 0) + 1
            self.model_attempts[original] = attempts
            if attempts < max_attempts:
                self.model_retry_pending.add(original)
            else:
                self.model_retry_pending.discard(original)

    def _fixed_literals(self) -> _rust.PresidioTextIndex | None:
        if self._literal_index_size == len(self.entity_map):
            return self._literal_index
        self._literal_index_size = len(self.entity_map)
        self._literal_index = None
        for key in self.entity_map:
            kind = self.entity_types.get(key)
            if kind == "ORGANIZATION" and " " in key:
                return None
            if kind == "STREET_ADDRESS" and CJK_CHAR_RE.search(key):
                return None
        keys: Final = tuple(
            key for key in self.entity_map if self.entity_types.get(key) != "PASSWORD" or any(c.isalnum() for c in key)
        )
        if keys:
            try:
                self._literal_index = _rust.PresidioTextIndex(keys)
            except ValueError:
                return None
        return self._literal_index

    def _literal_spans(self, text: str) -> Iterator[tuple[int, int]]:
        if len(self.entity_map) >= 8 and not redaction_ranges(text):
            index: Final = self._fixed_literals()
            if index is not None:
                try:
                    matches: Final = index.literals(text)
                except UnicodeEncodeError:
                    pass
                else:
                    yield from matches
                    return
        regex: Final = self._get_literal_regex()
        if regex is not None:
            yield from (match.span() for match in self._literal_matches(text, regex))

    def _get_literal_regex(self) -> re.Pattern[str] | None:
        if self._literal_regex_size == len(self.entity_map):
            return self._literal_regex
        parts: Final[list[str]] = []  # mutable-ok: builds regex union pieces
        for key in sorted(self.entity_map, key=lambda k: (-len(k), k)):
            ent_kind = self.entity_types.get(key)
            if ent_kind == "PASSWORD" and not any(c.isalnum() for c in key):
                continue
            base_piece = (
                HORIZONTAL_WHITESPACE.join(re.escape(part) for part in key.split(" "))
                if ent_kind == "ORGANIZATION"
                else (zh_address_replay_regex(key) if ent_kind == "STREET_ADDRESS" else re.escape(key))
            )
            with_left = rf"(?<![{LATIN_TOKEN_CHAR_CLASS}]){base_piece}" if is_latin_token_char(key[0]) else base_piece
            with_right = rf"{with_left}(?![{LATIN_TOKEN_CHAR_CLASS}])" if is_latin_token_char(key[-1]) else with_left
            parts.append(with_right)
        self._literal_regex = re.compile("|".join(parts)) if parts else None
        self._literal_regex_size = len(self.entity_map)
        return self._literal_regex

    def replacement_key(self, value: str) -> str:
        if value in self.entity_map:
            return value
        if "\n" in value and "@" in value:
            email: Final = canonical_email(value)
            if self.entity_types.get(email) == "EMAIL_ADDRESS":
                return email
        normalized: Final = HORIZONTAL_WHITESPACE_RE.sub(" ", value)
        if self.entity_types.get(normalized) == "ORGANIZATION":
            return normalized
        compact_addr: Final = normalize_zh_address(value)
        if self.entity_types.get(compact_addr) == "STREET_ADDRESS":
            return compact_addr
        return value

    def _literal_matches(self, text: str, regex: re.Pattern[str]) -> Iterator[re.Match[str]]:
        markers: Final = redaction_ranges(text)
        for match in regex.finditer(text):
            if markers and overlaps_ranges(match.start(), match.end(), markers):
                kind = self.entity_types.get(self.replacement_key(match[0]))
                if kind not in IRREVERSIBLE_ENTITY_TYPES:
                    # An older alias may start with the marker's closing bracket and hide a shorter valid match.
                    for left, right in without_ranges((match.span(),), markers):
                        yield from regex.finditer(text, left, right)
                    continue
            yield match

    def find_replacements(
        self,
        text: str,
        spans: Sequence[SpanTuple] = (),
    ) -> tuple[ReplacementEdit, ...]:
        candidates: Final[list[SpanTuple]] = [  # mutable-ok: combines NER spans with literal replay matches
            sp
            for sp in spans
            if self.replacement_key(text[sp[0] : sp[1]]) in self.entity_map
            and not (
                sp[2] in FREEFORM_PII_TYPES and is_non_entity_label(text, sp[0], sp[1], text[sp[0] : sp[1]].lower())
            )
        ]
        if self.entity_map:
            ranges: Final = json_value_ranges(text)
            metadata_ranges: Final = catalog_metadata_ranges(text)
            for left, right in self._literal_spans(text):
                key = self.replacement_key(text[left:right])
                entity_type = self.entity_types.get(key)
                if entity_type not in IRREVERSIBLE_ENTITY_TYPES and overlaps_ranges(left, right, metadata_ranges):
                    continue
                if entity_type in FREEFORM_PII_TYPES and not freeform_span_in_field(text, left, right, ranges):
                    continue
                if entity_type in FREEFORM_PII_TYPES and is_non_entity_label(text, left, right, key.lower()):
                    continue
                candidates.append((left, right, "LITERAL", 0.0))

        if not candidates:
            return ()
        found: Final[list[ReplacementEdit]] = []  # mutable-ok: local accumulator
        for start, end, _, _ in resolve_overlaps(candidates):
            key = self.replacement_key(text[start:end])
            fake_val = UNAVAILABLE if self.entity_types.get(key) in self._hidden_entities else self.entity_map.get(key)
            if fake_val:
                found.append((start, end, fake_val))
        found.sort()
        return tuple(found)

    def replace(self, text: str, spans: Sequence[SpanTuple] = ()) -> str:
        result = text  # rebind-ok: applies span replacements from right to left
        for start, end, fake_val in reversed(self.find_replacements(text, spans)):
            padded = fake_val
            if fake_val in self.suffixed:
                left_pad = " " if needs_pad(text, start - 1, -1) else ""
                right_pad = " " if needs_pad(text, end, 1) else ""
                padded = f"{left_pad}{fake_val}{right_pad}"
            result = result[:start] + padded + result[end:]
        return result

    def restore_map(self) -> dict[str, str]:  # mutable-ok: feeds RestoreMap dict constructor
        primary: Final[dict[str, str]] = {  # mutable-ok: builds primary fake->original map
            (f" {fake} " if fake in self.suffixed else fake): original
            for original, fake in self.entity_map.items()
            if self.entity_types.get(original) not in IRREVERSIBLE_ENTITY_TYPES
            and self.entity_types.get(original) not in self._hidden_entities
        }
        if "EMAIL_ADDRESS" not in self._hidden_entities:
            primary.update(self.legacy_email_tokens)
        if "PHONE_NUMBER" in self._hidden_entities:
            return primary
        derived_candidates: Final[dict[str, set[str]]] = {}  # mutable-ok: tracks unambiguous derived phone forms
        for original, fake in self.entity_map.items():
            if self.entity_types.get(original) != "PHONE_NUMBER":
                continue
            lang = self.entity_languages.get(original, "en")
            for fake_variant, orig_variant in _derived_phone_restore_pairs(original, fake, lang):
                if fake_variant and fake_variant not in primary and fake_variant != orig_variant:
                    derived_candidates.setdefault(fake_variant, set()).add(orig_variant)
        for fake_variant, orig_variants in derived_candidates.items():
            if len(orig_variants) == 1:
                primary[fake_variant] = next(iter(orig_variants))
        return primary

    def reversible_entity_count(self) -> int:
        return sum(1 for orig in self.entity_map if self.entity_types.get(orig) not in IRREVERSIBLE_ENTITY_TYPES)

    def snapshot(
        self, *, visual: bool = False, hidden_entities: frozenset[str] = frozenset()
    ) -> ConversationAnonymizer:
        clone: Final = ConversationAnonymizer(
            visual=visual,
            hidden_entities=hidden_entities,
            hmac_key=self._hmac_key,
            excluded_words=self._excluded_words,
            gender_detector=self._gender_detector,
        )
        clone.allocator.blocked.update(self.allocator.blocked)
        clone.allocator.used.update(self.allocator.used)
        clone.allocator.counters.update(self.allocator.counters)
        clone.entity_map.update(self.entity_map)
        clone.entity_types.update(self.entity_types)
        clone.entity_languages.update(self.entity_languages)
        clone.model_retry_pending.update(self.model_retry_pending)
        clone.model_attempts.update(self.model_attempts)
        clone.suffixed.update(self.suffixed)
        clone.first_name_map.update(self.first_name_map)
        clone.last_name_map.update(self.last_name_map)
        clone.legacy_email_tokens.update(self.legacy_email_tokens)
        return clone

    def to_state_dict(self) -> dict[str, object]:  # mutable-ok: JSON-serializable state for DualCache/Redis
        return {
            "blocked": sorted(self.allocator.blocked),
            "used": sorted(self.allocator.used),
            "counters": dict(self.allocator.counters),
            "entity_map": dict(self.entity_map),
            "entity_types": dict(self.entity_types),
            "entity_languages": dict(self.entity_languages),
            "model_retry_pending": sorted(self.model_retry_pending),
            "model_attempts": dict(self.model_attempts),
            "suffixed": sorted(self.suffixed),
            "first_name_map": dict(self.first_name_map),
            "last_name_map": dict(self.last_name_map),
            "legacy_email_tokens": dict(self.legacy_email_tokens),
        }

    @classmethod
    def from_state_dict(
        cls,
        payload: Mapping[str, object],
        *,
        hmac_key: bytes = _DEFAULT_HMAC_KEY,
        excluded_words: AbstractSet[str] = BASE_EXCLUDED_WORDS,
        gender_detector: GenderDetectorProtocol | None = None,
    ) -> ConversationAnonymizer:
        inst: Final = cls(hmac_key=hmac_key, excluded_words=excluded_words, gender_detector=gender_detector)

        def str_set(field: str) -> set[str]:  # mutable-ok: populates internal state set
            items: Final = as_object_list(payload.get(field))
            return {str(v) for v in items} if items is not None else set()

        def str_dict(field: str) -> dict[str, str]:  # mutable-ok: populates internal state dict
            mapping: Final = as_str_mapping(payload.get(field))
            return {k: str(v) for k, v in mapping.items()} if mapping is not None else {}

        def int_dict(field: str) -> dict[str, int]:  # mutable-ok: populates internal counter dict
            mapping: Final = as_str_mapping(payload.get(field))
            return {k: int(v) for k, v in mapping.items() if isinstance(v, int)} if mapping is not None else {}

        inst.allocator.blocked.update(str_set("blocked"))
        inst.allocator.used.update(str_set("used"))
        inst.allocator.counters.update(int_dict("counters"))
        inst.entity_map.update(str_dict("entity_map"))
        inst.entity_types.update(str_dict("entity_types"))
        inst.entity_languages.update(str_dict("entity_languages"))
        inst.model_retry_pending.update(str_set("model_retry_pending"))
        inst.model_attempts.update(int_dict("model_attempts"))
        inst.suffixed.update(str_set("suffixed"))
        inst.first_name_map.update(str_dict("first_name_map"))
        inst.last_name_map.update(str_dict("last_name_map"))
        for source, alias in tuple(inst.entity_map.items()):
            if inst.entity_types.get(source) == "CREDIT_CARD" and re.sub(r"\D", "", source) == re.sub(r"\D", "", alias):
                inst.entity_map.pop(source)
                inst._register_other(source, "CREDIT_CARD", inst.entity_languages.get(source, "en"))
        inst.legacy_email_tokens.update(
            (token, email)
            for token, email in str_dict("legacy_email_tokens").items()
            if inst.entity_types.get(email) == "EMAIL_ADDRESS" and _legacy_email_alias(token, email)
        )
        inst.allocator.used.update(token.lower() for token in inst.legacy_email_tokens)
        inst.allocator.used.update(alias.lower() for alias in inst.entity_map.values())
        for original, kind in inst.entity_types.items():
            if kind != "EMAIL_ADDRESS":
                continue
            alias = inst.entity_map.get(original, "")
            local, _, domain = alias.partition("@")
            if _valid_email_alias_local(local, original) and domain == original.rpartition("@")[2]:
                continue
            if _legacy_email_alias(alias, original):
                inst.legacy_email_tokens[alias] = original
            inst.entity_map.pop(original, None)
            inst._register_other(original, kind, inst.entity_languages.get(original, "en"))
        return inst


def dynamic_replace_with_gender(
    text: str,
    results: Sequence[RecognizerResultProtocol],
    lang: str,
    return_mapping: bool = False,
) -> str | tuple[str, dict[str, str]]:  # mutable-ok: legacy public helper return contract
    fixed: Final = fix_misclassified_entities(results, text)
    spans: Final = normalize_spans(text, fixed)
    blocked: Final = {text[s[0] : s[1]] for s in spans}
    anonymizer: Final = ConversationAnonymizer(blocked)
    anonymizer.register(text, spans, lang)
    sanitized: Final = anonymizer.replace(text, spans)
    if return_mapping:
        return sanitized, anonymizer.restore_map()
    return sanitized

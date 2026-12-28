"""Keep protected contact checks independent of the generated aliases."""

from __future__ import annotations

import re
from typing import Final

UNAVAILABLE: Final = "不可见"
_PHONE: Final = r"(?:电话|手机|联系号码)"
_MAIL: Final = r"(?:邮箱|邮件地址|电子邮件)"
_SUM: Final = re.compile(
    rf"{_PHONE}(?:号码?)?[^。，、；\n]{{0,24}}(?:校验和|(?:位|数字)[^。，、；\n]{{0,24}}(?:之和|求和|相加|加总))"
)
_CHARACTER: Final = re.compile(
    rf"{_MAIL}(?:的)?(?:用户名|前缀|本地部分|账号)?(?:的)?"
    r"(?:末|最后|倒数|首|第)[^。，、；\n]{0,16}(?:字母|字符|数字)"
)
_FIELD: Final = re.compile(
    rf"(?P<label>(?P<kind>{_PHONE}|{_MAIL})[^:：=，,、；;。\n]{{0,48}}?(?:[:：=]|为|是)[ \t]*)[^，,、；;。\n]*"
)
_COMPACT: Final = re.compile(
    r"(?P<quantity>(?:数量[：: ]*)?\d+(?:\.\d+)?[ \t]*[台套件个箱份]?)"
    r"(?P<sep>[，,、;；][ \t]*)(?P<sum>[\d \t+=＋＝]+|不可见)[，,、;；][ \t]*(?P<char>[a-zA-Z0-9]|不可见)[。.]?"
)


def requested_checks(question: str) -> frozenset[str]:
    return frozenset(kind for kind, pattern in (("PHONE", _SUM), ("EMAIL", _CHARACTER)) if pattern.search(question))


def hide_check_results(text: str, checks: frozenset[str]) -> str:
    """Suppress guesses in labeled fields and terse quantity, sum, character answers."""
    if not checks:
        return text

    def field(match: re.Match[str]) -> str:
        kind: Final = "PHONE" if re.fullmatch(_PHONE, match["kind"]) else "EMAIL"
        return match["label"] + UNAVAILABLE if kind in checks else match[0]

    def line(value: str) -> str:
        if match := _COMPACT.fullmatch(value.strip()):
            total: Final = UNAVAILABLE if "PHONE" in checks else match["sum"]
            char: Final = UNAVAILABLE if "EMAIL" in checks else match["char"]
            return match["sep"].join((match["quantity"], total, char))
        return _FIELD.sub(field, value)

    return "\n".join(line(value) for value in text.split("\n"))

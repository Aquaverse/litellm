"""Distinguish ordinary work roles in operational prose from named entities."""

from __future__ import annotations

import re
from typing import Final

_DEPARTMENT: Final = re.compile(
    r"(?:^|[。！？：:；;，,\r\n])[ \t]{0,8}"
    r"(?P<unit>(?:财务|行政|人事|采购|物流|质检|售后|维修|技术|客服|运营|生产|销售|培训|会务|调度|仓储)"
    r"(?:部|组|科|站|中心)|仓库|资料室)"
    r"(?=(?:已|正在)?(?:登记|核对|接收|复核|处理|签收|统计|清点|归档|分配)"
    r"(?!处|台|室|站|点|大厅|入口|窗口|中心|办公室)|的(?:早班|中班|夜班|值班组))"
)
_SUBJECT: Final = re.compile(
    r"\b[Tt]he[ \t]{1,4}"
    r"(?P<unit>(?:service|support|billing|procurement|conference|booking|training|shipping|returns|sales|"
    r"finance|dispatch|operations|maintenance|review|quality|logistics|customer service) (?:desk|team|department)"
    r"|warehouse|archive|test bench)"
    r"(?=[ \t]{1,4}(?:(?:has|had) )?(?:received|processed|logged|verified|recorded|checked|assigned|shipped|counted)\b)"
)
_ASSIGNMENT: Final = re.compile(
    r"(?:\b(?:for|with|by|to) the |(?:负责人|负责班组|值班人员)(?:是|为|[:：])[ \t]{0,4})"
    r"(?P<unit>(?:morning|afternoon|evening|night|day|early|late) shift"
    r"|(?:field|duty|checking|dispatch|review|records|acceptance|support|service|operations) (?:team|crew|desk))"
    r"(?=[ \t]{0,4}(?:[.,;。；，\r\n]|$))"
)


def is_generic_unit(text: str, start: int, end: int) -> bool:
    if not 0 < end - start <= 32:
        return False
    for pattern in (_DEPARTMENT, _SUBJECT, _ASSIGNMENT):
        for match in pattern.finditer(text, max(0, start - 48), min(len(text), end + 64)):
            left, right = match.span("unit")
            if left <= start and end <= right:
                return True
    return False

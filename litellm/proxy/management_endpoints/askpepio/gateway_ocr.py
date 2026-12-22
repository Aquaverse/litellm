"""Verify small numeric fields against local crops before managed attachment protection."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from .gateway_policy import has_builtin_match

if TYPE_CHECKING:
    from PIL.Image import Image

    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import OcrManager
    from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import BoundingBox, OcrLine

_TILE_WIDTH: Final = 512
_TILE_HEIGHT: Final = 256
_MAX_TILES: Final = 4
_UNCERTAIN: Final = "[OCR uncertain]"
_MIN_CONFIDENCE: Final = 0.85
_MARGIN: Final = 8
_NUMBER: Final = re.compile(r"[+−-]?\d+(?:[.,]\d+)*\s*(?:[a-zA-Z]+|[\u3400-\u9fff%‰])?")


def _same_region(box: BoundingBox, candidate: BoundingBox) -> bool:
    x, y, right, bottom = box
    left, top, end, base = candidate
    width: Final = max(0.0, min(right, end) - max(x, left))
    height: Final = max(0.0, min(bottom, base) - max(y, top))
    intersection: Final = width * height
    union: Final = (right - x) * (bottom - y) + (end - left) * (base - top) - intersection
    return union > 0 and intersection >= 0.45 * union


def _matching_line(lines: tuple[OcrLine, ...], region: BoundingBox) -> str | None:
    matches: Final = tuple(line for line in lines if len(line.words) == 1 and _same_region(region, line.words[0][2]))
    if len(matches) != 1:
        return None
    line: Final = matches[0]
    if line.confidence is None or line.confidence < _MIN_CONFIDENCE or not any(ch.isdecimal() for ch in line.text):
        return None
    return line.text


def _fields(text: str) -> tuple[str, ...]:
    return tuple("".join(match[0].split()) for match in _NUMBER.finditer(text))


def _agree(first: str, second: str) -> bool:
    return _fields(first) == _fields(second) and "".join(first.split()) == "".join(second.split())


def _needs_review(line: OcrLine, longest_side: int) -> bool:
    if len(line.words) != 1 or line.confidence is None or not any(ch.isdecimal() for ch in line.text):
        return False
    x, y, right, bottom = line.words[0][2]
    if not (0 < right - x <= _TILE_WIDTH - 2 * _MARGIN and 0 < bottom - y <= _TILE_HEIGHT - 2 * _MARGIN):
        return False
    at_risk: Final = (
        longest_side > 2000 or bottom - y <= 24 or line.confidence < 0.95 or line.text.rstrip()[-1:].isdecimal()
    )
    # Keep first-pass PII intact for the mandatory policy check even if a crop misses it.
    return at_risk and not has_builtin_match(line.text)


def verified_text(image: Image, lines: tuple[OcrLine, ...], engine: OcrManager) -> str:
    from PIL.Image import Resampling

    tiles: Final[dict[tuple[int, int, int], tuple[OcrLine, ...]]] = {}  # mutable-ok: image-local crop results

    def read_tile(left: int, top: int, scale: int, box: BoundingBox) -> str | None:
        key: Final = (left, top, scale)
        if key not in tiles:
            right: Final = min(image.width, left + _TILE_WIDTH)
            bottom: Final = min(image.height, top + _TILE_HEIGHT)
            crop: Final = image.crop((left, top, right, bottom))
            size: Final = (crop.width * scale, crop.height * scale)
            result: Final = engine.read_rgb(crop.resize(size, Resampling.LANCZOS))
            if result is None:
                raise HTTPException(503, "local_ocr_unavailable")
            tiles[key] = result
        x, y, end, base = box
        return _matching_line(
            tiles[key], ((x - left) * scale, (y - top) * scale, (end - left) * scale, (base - top) * scale)
        )

    def verify(line: OcrLine) -> str:
        if not _needs_review(line, max(image.size)):
            return line.text
        box: Final = line.words[0][2]
        x, y, right, bottom = box
        nearby: Final = next(
            (
                (u, v)
                for u, v, zoom in tiles
                if zoom == 2
                and u + _MARGIN <= x
                and right <= u + _TILE_WIDTH - _MARGIN
                and v + _MARGIN <= y
                and bottom <= v + _TILE_HEIGHT - _MARGIN
            ),
            None,
        )
        if nearby is None and sum(1 for _, _, zoom in tiles if zoom == 2) >= _MAX_TILES:
            return line.text
        left, top = nearby or (
            max(0, min(image.width - _TILE_WIDTH, int((x + right - _TILE_WIDTH) / 2))),
            max(0, min(image.height - _TILE_HEIGHT, int((y + bottom - _TILE_HEIGHT) / 2))),
        )
        second: Final = read_tile(left, top, 2, box)
        fields: Final = _fields(line.text)
        if second and _fields(second) == fields:
            return line.text
        third: Final = read_tile(left, top, 3, box)
        if third and _fields(third) == fields:
            return line.text
        if second and third and _agree(second, third):
            return second
        low_confidence: Final = line.confidence is not None and line.confidence < _MIN_CONFIDENCE
        if second or third or low_confidence:
            return _UNCERTAIN
        return line.text

    return "\n".join(verify(line) for line in lines)

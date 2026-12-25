"""Worker-local RapidOCR and verified raster edits. No image or recognition cache."""

from __future__ import annotations

import importlib
import io
import math
import statistics
import threading
import time
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm.litellm_core_utils.attribute_shapes import require_attributes

from .image_redactor import find_font_path
from .models import ReplacementEdit

if TYPE_CHECKING:
    from PIL import Image

Point: TypeAlias = tuple[float, float]
Quad: TypeAlias = tuple[Point, Point, Point, Point]
Row: TypeAlias = tuple[Quad, str, float, tuple[Quad, ...], tuple[str, ...], tuple[float, ...]]
Rect: TypeAlias = tuple[int, int, int, int]
_ROWS: Final = TypeAdapter(tuple[Row, ...])
_LOCK: Final = threading.Lock()
_QUEUE: Final = threading.BoundedSemaphore(8)


class Engine(Protocol):
    def __call__(self, img: object, *, return_word_box: bool) -> tuple[object, object]: ...


class _Runtime(Protocol):
    def RapidOCR(self, *, intra_op_num_threads: int, inter_op_num_threads: int) -> Engine: ...


@lru_cache(maxsize=1)
def _engine() -> Engine:
    runtime: Final = require_attributes(importlib.import_module("rapidocr_onnxruntime"), _Runtime, "RapidOCR")
    return runtime.RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def remaining(deadline: float) -> float:
    seconds: Final = deadline - time.monotonic()
    if seconds <= 0:
        raise HTTPException(504, "attachment_timeout")
    return seconds


def encode(image: Image.Image) -> bytes:
    buffer: Final = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def normalize(raw: bytes) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as source:
        if source.width * source.height > 12_000_000 or getattr(source, "n_frames", 1) != 1:
            raise HTTPException(422, "invalid_image_size")
        rgba: Final = ImageOps.exif_transpose(source).convert("RGBA")
        clean: Final = Image.new("RGB", rgba.size, "white")
        clean.paste(rgba, mask=rgba.getchannel("A"))
        return encode(clean)


@dataclass(frozen=True, slots=True)
class Glyph:
    offset: int
    line: int
    quad: Quad
    confidence: float


@dataclass(frozen=True, slots=True, repr=False)
class Scan:
    text: str
    glyphs: tuple[Glyph, ...]


def recognize(png: bytes, deadline: float) -> Scan:
    import numpy as np
    from PIL import Image

    if not _QUEUE.acquire(blocking=False):
        raise HTTPException(503, "attachment_busy")
    try:
        if not _LOCK.acquire(timeout=remaining(deadline)):
            raise HTTPException(504, "attachment_timeout")
        try:
            with Image.open(io.BytesIO(png)) as page:
                result, _ = _engine()(np.array(page.convert("RGB")), return_word_box=True)
        finally:
            _LOCK.release()
    finally:
        _QUEUE.release()
    remaining(deadline)
    rows: Final = _ROWS.validate_python(() if result is None else result)
    text: Final = "\n".join(row[1] for row in rows)
    if len(text) > 100000 or "\x00" in text:
        raise HTTPException(422, "invalid_image_text")
    if not text.strip():
        raise HTTPException(422, "no_image_text")

    def glyphs() -> Iterator[Glyph]:
        offset = 0  # rebind-ok: original offsets include line separators
        for index, (_, line, _, boxes, chars, scores) in enumerate(rows):
            if "".join(chars).replace(" ", "") != line.replace(" ", ""):
                raise HTTPException(422, "incomplete_character_boxes")
            for box, char, score in zip(boxes, chars, scores, strict=True):
                if char == " ":
                    continue
                while text[offset] == " ":
                    offset += 1
                if len(char) != 1 or text[offset] != char:
                    raise HTTPException(422, "unaligned_character_boxes")
                yield Glyph(offset, index, box, score)
                offset += 1
            offset += len(line) - len(line.rstrip(" ")) + 1

    return Scan(text, tuple(glyphs()))


def compact(text: str) -> str:
    return "".join(
        unicodedata.normalize("NFKC", ch) if "\uff01" <= ch <= "\uff5e" else ch for ch in text if not ch.isspace()
    )


def deskew(png: bytes, scan: Scan) -> bytes:
    from PIL import Image

    angles: Final = tuple(
        math.degrees(math.atan2(g.quad[1][1] - g.quad[0][1], g.quad[1][0] - g.quad[0][0])) for g in scan.glyphs
    )
    angle: Final = statistics.median(angles) if angles else 0.0
    if not 3 <= abs(angle) <= 35:
        return png
    with Image.open(io.BytesIO(png)) as im:
        if im.width**2 + im.height**2 > 12_000_000:
            return png
        return encode(im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"))


def _rect(group: tuple[Glyph, ...], size: tuple[int, int], extra: int) -> Rect:
    points: Final = tuple(chain.from_iterable(glyph.quad for glyph in group))
    xs: Final = tuple(x for x, _ in points)
    ys: Final = tuple(y for _, y in points)
    height: Final = max(abs(g.quad[3][1] - g.quad[0][1]) for g in group)
    pad: Final = max(2, round(height * 0.27)) + extra
    left, top = max(0, math.floor(min(xs)) - pad), max(0, math.floor(min(ys)) - pad)
    right, bottom = min(size[0] - 1, math.ceil(max(xs)) + pad), min(size[1] - 1, math.ceil(max(ys)) + pad)
    if right - left <= pad * 2 or bottom - top <= pad * 2:
        raise HTTPException(422, "invalid_character_boxes")
    return left, top, right, bottom


def _inside(glyph: Glyph, rect: Rect) -> bool:
    x, y = glyph.quad[0]
    u, v = glyph.quad[2]
    return rect[0] <= (x + u) / 2 <= rect[2] and rect[1] <= (y + v) / 2 <= rect[3]


def _write(image: Image.Image, box: Rect, alias: str, font_path: str, extra: int) -> None:
    from PIL import ImageDraw, ImageFont

    x, y, r, b = box
    path: Final = font_path or find_font_path(not alias.isascii())
    if not path:
        raise HTTPException(503, "attachment_font_unavailable")
    draw: Final = ImageDraw.Draw(image)
    for size in range(min(128, round((b - y) * (0.72 if extra == 0 else 0.84))), 10, -1):
        font = ImageFont.truetype(path, size)
        left, top, right, bottom = font.getbbox(alias)
        if right - left <= r - x - 4 and bottom - top <= b - y - 4:
            draw.text(((x + r - right - left) / 2, (y + b - bottom - top) / 2), alias, font=font, fill="black")
            return
    raise HTTPException(422, "attachment_alias_too_long")


def redraw(png: bytes, scan: Scan, edits: tuple[ReplacementEdit, ...], font: str, deadline: float) -> bytes:
    from PIL import Image, ImageDraw

    for extra in (0, 2):
        with Image.open(io.BytesIO(png)) as image:
            draw = ImageDraw.Draw(image)
            plans: list[tuple[Rect, str]] = []  # mutable-ok: erase every region before placing any alias
            for start, end, alias in edits:
                selected = tuple(g for g in scan.glyphs if start <= g.offset < end)
                if not selected or len(selected) != len(compact(scan.text[start:end])):
                    raise HTTPException(422, "incomplete_character_boxes")
                regions = tuple(
                    _rect(tuple(group), image.size, extra) for _, group in groupby(selected, key=lambda g: g.line)
                )
                for rect in regions:
                    if any(_inside(g, rect) for g in scan.glyphs if not start <= g.offset < end):
                        raise HTTPException(422, "attachment_region_conflict")
                    draw.rectangle(rect, fill="white")
                if alias and alias != "[REDACTED]":
                    plans.append((max(regions, key=lambda r: r[2] - r[0]), alias))
            for box, value in plans:
                _write(image, box, value, font, extra)
            output = encode(image)
        check = recognize(output, deadline)
        actual = compact(check.text)
        if any(compact(scan.text[a:b]) in actual for a, b, _ in edits):
            continue
        if all(
            compact(alias) in compact("".join(check.text[g.offset] for g in check.glyphs if _inside(g, region)))
            for region, alias in plans
        ):
            return output
    raise HTTPException(422, "attachment_verification_failed")

"""Bounded RapidOCR workers and verified raster edits. Never retain image bytes or OCR text."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import io
import json
import math
import statistics
import threading
import time
import unicodedata
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import chain, groupby, pairwise
from queue import Empty, LifoQueue
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm.litellm_core_utils.attribute_shapes import require_attributes

from .config import RAPIDOCR_WORKERS
from .image_redactor import find_font_path
from .models import ReplacementEdit
from .person_rules import CJK_CHAR_RE

if TYPE_CHECKING:
    from PIL import Image

Point: TypeAlias = tuple[float, float]
Quad: TypeAlias = tuple[Point, Point, Point, Point]
Row: TypeAlias = tuple[Quad, str, float, tuple[Quad, ...], tuple[str, ...], tuple[float, ...]]
Rect: TypeAlias = tuple[int, int, int, int]
_ROWS: Final = TypeAdapter(tuple[Row, ...])
_JPEG_NOISE_FLOOR: Final = tuple(0 if value <= 20 else 255 for value in range(256)) * 3
# Each engine has two intra-op threads and mutable detector state. Lease it to one caller at a time.
_QUEUE: Final = threading.BoundedSemaphore(8)
_SLOTS: Final = LifoQueue[int](maxsize=RAPIDOCR_WORKERS)
for _index in range(RAPIDOCR_WORKERS):
    _SLOTS.put_nowait(_index)

_Key = TypeVar("_Key")
_Result = TypeVar("_Result")


@contextmanager
def pixel_jobs(
    keys: tuple[_Key, ...], run: Callable[[_Key], _Result]
) -> Generator[Mapping[_Key, Callable[[], _Result]], None, None]:
    """Keep one admission per batch. Read results in source order before mutating policy or audit state."""
    if not _QUEUE.acquire(blocking=False):
        raise HTTPException(503, "attachment_busy")
    try:
        unique: Final = tuple(dict.fromkeys(keys))
        workers: Final = min(RAPIDOCR_WORKERS, len(unique))
        if workers < 2:
            yield {key: partial(run, key) for key in unique}
            return
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="presidio-pixels") as pool:
            tasks: Final = {key: pool.submit(copy_context().run, run, key) for key in unique}
            try:
                yield {key: task.result for key, task in tasks.items()}
            finally:
                for future in tasks.values():
                    future.cancel()
    finally:
        _QUEUE.release()


class Engine(Protocol):
    def __call__(self, img: object, *, return_word_box: bool, use_det: bool = True) -> tuple[object, object]: ...


class _Runtime(Protocol):
    def RapidOCR(self, *, intra_op_num_threads: int, inter_op_num_threads: int) -> Engine: ...


@lru_cache(maxsize=RAPIDOCR_WORKERS)
def _engine(_slot: int) -> Engine:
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
    regions: tuple[Rect, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class _Verified:
    expires: float
    transcript: bytes
    output: bytes | None
    regions: tuple[Rect, ...]
    glyphs: tuple[Glyph, ...]


_VERIFIED: Final[OrderedDict[str, _Verified]] = OrderedDict()  # mutable-ok: bounded geometry and digests only
_VERIFIED_LOCK: Final = threading.Lock()
_LINE: Final = TypeAdapter(tuple[tuple[str, float], ...])


def _regions(rows: tuple[Row, ...]) -> tuple[Rect, ...]:
    # Limit both retained geometry and the cost of recognition without text detection.
    if len(rows) > 16 or sum(len(row[1]) for row in rows) > 256:
        return ()
    boxes: Final[list[Rect]] = []  # mutable-ok: collect bounded horizontal crops
    for quad, *_ in rows:
        xs, ys = zip(*quad, strict=True)
        left, top, right, bottom = math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))
        if not (8 <= bottom - top <= 256 and 8 <= right - left <= 1920):
            return ()
        if right - left < bottom - top:
            return ()
        boxes.append((left, top, right, bottom))
    return tuple(boxes)


@dataclass(frozen=True, slots=True, repr=False)
class PixelScope:
    # Keyed by authenticated session, policy, detector and exact normalized input pixels.
    key: str
    ttl: int

    def _tag(self, text: str) -> bytes:
        return hmac.digest(self.key.encode(), text.encode(), "sha256")

    def _previous(self) -> _Verified | None:
        with _VERIFIED_LOCK:
            entry: Final = _VERIFIED.get(self.key)
            if entry and entry.expires <= time.monotonic():
                del _VERIFIED[self.key]
                return None
            return entry

    def reread(self, page: Image.Image, engine: Engine, deadline: float) -> Scan | None:
        import numpy as np

        old: Final = self._previous()
        if not old or not old.regions:
            return None
        lines: Final[list[str]] = []  # mutable-ok: transient OCR text, never stored in the cache
        for box in old.regions:
            remaining(deadline)
            try:
                result, _ = engine(np.asarray(page.crop(box)), use_det=False, return_word_box=False)
                line = _LINE.validate_python(result)
            except (ValueError, TypeError, RuntimeError, IndexError):
                return None
            if len(line) != 1 or not line[0][0]:
                return None
            lines.append(line[0][0])
        text: Final = "\n".join(lines)
        if not hmac.compare_digest(old.transcript, self._tag(text)):
            return None
        return Scan(text, old.glyphs, old.regions)

    def proof(
        self, output: bytes, text: str, edits: tuple[ReplacementEdit, ...], plans: tuple[tuple[Rect, str], ...]
    ) -> bytes:
        checks: Final = json.dumps((text, edits, plans)).encode()
        return hmac.digest(self.key.encode(), hashlib.sha256(output).digest() + checks, "sha256")

    def verified(self, proof: bytes) -> bool:
        old: Final = self._previous()
        return old is not None and old.output is not None and hmac.compare_digest(old.output, proof)

    def record(self, scan: Scan, proof: bytes | None) -> None:
        now: Final = time.monotonic()
        entry: Final = _Verified(
            now + min(300, self.ttl),
            self._tag(scan.text),
            proof,
            scan.regions,
            scan.glyphs if scan.regions else (),
        )
        with _VERIFIED_LOCK:
            for expired in tuple(key for key, item in _VERIFIED.items() if item.expires <= now):
                del _VERIFIED[expired]
            previous: Final = _VERIFIED.get(self.key)
            if previous and previous.transcript == entry.transcript and previous.output == proof:
                return
            _VERIFIED[self.key] = entry
            _VERIFIED.move_to_end(self.key)
            if len(_VERIFIED) > 128:
                _VERIFIED.popitem(last=False)


def recognize(png: bytes, deadline: float, scope: PixelScope | None = None) -> Scan:
    import numpy as np
    from PIL import Image

    try:
        slot: Final = _SLOTS.get(timeout=remaining(deadline))
    except Empty:
        raise HTTPException(504, "attachment_timeout") from None
    try:
        remaining(deadline)
        engine: Final = _engine(slot)
        with Image.open(io.BytesIO(png)) as page:
            rgb: Final = page if page.mode == "RGB" else page.convert("RGB")
            previous: Final = scope.reread(rgb, engine, deadline) if scope else None
            remaining(deadline)
            if previous:
                return previous
            result, _ = engine(np.asarray(rgb), return_word_box=True)
    finally:
        _SLOTS.task_done()
        _SLOTS.put_nowait(slot)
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

    return Scan(text, tuple(glyphs()), _regions(rows))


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


def reread_overlapping_label(png: bytes, scan: Scan, starts: frozenset[int], deadline: float) -> Scan | None:
    from PIL import Image, ImageOps

    # OCR can count the first character of a value again at the end of the label's box.
    def overlaps(label: Glyph, value: Glyph) -> bool:
        if label.line == value.line or value.offset not in starts:
            return False
        xs, ys = zip(*value.quad, strict=True)
        return _inside(label, (math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))))

    duplicate: Final = next((a.offset for a, b in pairwise(scan.glyphs) if overlaps(a, b)), None)
    if duplicate is None:
        return None
    margin: Final = 32
    with Image.open(io.BytesIO(png)) as image:
        width, height = image.size
        if (width + margin * 2) * (height + margin * 2) > 12_000_000:
            return None
        padded: Final = recognize(encode(ImageOps.expand(image, margin, fill="white")), deadline)
    if compact(padded.text) != compact(scan.text[:duplicate] + scan.text[duplicate + 1 :]):
        return None

    def translate(glyph: Glyph) -> Glyph:
        points: Final = tuple((x - margin, y - margin) for x, y in glyph.quad)
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
            raise HTTPException(422, "invalid_character_boxes")
        a, b, c, d = points
        return Glyph(glyph.offset, glyph.line, (a, b, c, d), glyph.confidence)

    return Scan(padded.text, tuple(translate(glyph) for glyph in padded.glyphs))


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


def _text_rect(image: Image.Image, scan: Scan, glyphs: tuple[Glyph, ...], extra: int) -> Rect:
    from PIL import ImageChops

    left, top, right, bottom = _rect(glyphs, image.size, extra)

    def boundary(glyph: Glyph, step: int, padded: int) -> int:
        adjacent: Final = glyph.offset + step
        if not 0 <= adjacent < len(scan.text) or not CJK_CHAR_RE.match(scan.text, adjacent):
            return padded
        if not CJK_CHAR_RE.match(scan.text, glyph.offset):
            return padded
        index: Final = bisect_left(scan.glyphs, adjacent, key=lambda g: g.offset)
        if index == len(scan.glyphs) or scan.glyphs[index].offset != adjacent:
            raise HTTPException(422, "incomplete_character_boxes")
        # OCR bounds are approximate. Snap only to a blank column close to the shared edge.
        xs: Final = tuple(x for x, _ in glyph.quad)
        other: Final = tuple(x for x, _ in scan.glyphs[index].quad)
        edge: Final = round((min(xs) + max(other) if step < 0 else max(xs) + min(other)) / 2)
        if (edge - padded) * step >= 0:
            return padded
        radius: Final = max(1, round((max(xs) - min(xs)) / 8))
        start, stop = max(left, edge - radius), min(right, edge + radius)
        if start >= stop:
            raise HTTPException(422, "invalid_character_boxes")
        strip: Final = image.crop((start, top, stop + 1, bottom + 1))
        background: Final = strip.crop((0, 0, strip.width, 1)).resize(strip.size)
        contrast: Final = ImageChops.difference(strip, background)
        exact: Final = contrast.getprojection()[0]
        # JPEG ringing can leave small channel differences across every background column.
        ink: Final = contrast.point(_JPEG_NOISE_FLOOR).getprojection()[0] if all(exact) else exact
        gaps: Final = (start + pos for pos, filled in enumerate(ink) if not filled)
        gap: Final = min(gaps, key=lambda x: abs(x - edge), default=None)
        if gap is None:
            raise HTTPException(422, "attachment_region_conflict")
        return gap

    first, last = boundary(glyphs[0], -1, left), boundary(glyphs[-1], 1, right)
    if first >= last:
        raise HTTPException(422, "invalid_character_boxes")
    return first, top, last, bottom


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


def redraw(
    png: bytes,
    scan: Scan,
    edits: tuple[ReplacementEdit, ...],
    font: str,
    deadline: float,
    scope: PixelScope | None = None,
) -> bytes:
    from PIL import Image, ImageDraw

    remaining(deadline)
    # The normalized page has already passed OCR. An unmodified page needs no second encoding or readback.
    if not edits:
        if scope and scan.regions:
            scope.record(scan, None)
        return png
    for extra in (0, 2):
        with Image.open(io.BytesIO(png)) as image:
            draw = ImageDraw.Draw(image)
            plans: list[tuple[Rect, str]] = []  # mutable-ok: erase every region before placing any alias
            for start, end, alias in edits:
                selected = tuple(g for g in scan.glyphs if start <= g.offset < end)
                if not selected or len(selected) != len(compact(scan.text[start:end])):
                    raise HTTPException(422, "incomplete_character_boxes")
                regions = tuple(
                    _text_rect(image, scan, tuple(group), extra) for _, group in groupby(selected, key=lambda g: g.line)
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
        remaining(deadline)
        proof = scope.proof(output, scan.text, edits, tuple(plans)) if scope else None
        if scope and proof and scope.verified(proof):
            return output
        check = recognize(output, deadline)
        actual = compact(check.text)
        if any(compact(scan.text[a:b]) in actual for a, b, _ in edits):
            continue
        if all(
            compact(alias) in compact("".join(check.text[g.offset] for g in check.glyphs if _inside(g, region)))
            for region, alias in plans
        ):
            if scope and proof:
                scope.record(scan, proof)
            return output
    raise HTTPException(422, "attachment_verification_failed")

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import importlib
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.attribute_shapes import has_attributes, require_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .config import DEFAULT_OCR_LANGS, LocalPresidioConfig
from .lexicons import BASE_ZH_PERSON_EXCLUDED_WORDS, normalize_name
from .models import BoundingBox, ImageJob, OcrBackendProtocol, OcrLine, OcrWordBox, ReplacementEdit, TextSegment
from .person_rules import is_plausible_chinese_name
from .recognizers import rapidocr_languages

if TYPE_CHECKING:
    from .vision_pixels import Row

TEXT_PART_TYPES: Final[tuple[str, ...]] = ("text", "input_text")
IMAGE_PART_TYPES: Final[tuple[str, ...]] = ("image_url", "input_image")

_FILE_BLOCK_RE: Final = re.compile(r'<file\s+name="[^"]*"\s+mime="[^"]*"\s*>(?P<body>.*?)</file>', re.DOTALL)
_EXTERNAL_MARKER_RE: Final = re.compile(
    r"<<<(?:END_)?EXTERNAL_UNTRUSTED_CONTENT[^>]*>>>|^Source:.*$|^-{3,}\s*$",
    re.MULTILINE,
)
_DATA_URL_RE: Final = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,(?P<b64>.+)$", re.DOTALL)
_RAPIDOCR_LANGS: Final[frozenset[str]] = rapidocr_languages() | frozenset({"chi_tra"})

_CJK_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)
_LATIN_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


class NonTextContentBlocked(ValueError):
    pass


def raise_blocked(detail: str) -> None:
    raise HTTPException(status_code=400, detail={"error": detail})


def is_text_part(part: object) -> bool:
    mapping: Final = as_str_mapping(part)
    return (
        mapping is not None and isinstance(mapping.get("text"), str) and mapping.get("type", "text") in TEXT_PART_TYPES
    )


def extracted_file_text_chars(text: str) -> int | None:
    blocks: Final = tuple(_FILE_BLOCK_RE.finditer(text))
    if not blocks:
        return None
    total = 0  # rebind-ok: sums effective non-whitespace characters across file blocks
    for match in blocks:
        body = _EXTERNAL_MARKER_RE.sub("", match.group("body"))
        total += len(re.sub(r"\s+", "", body))
    return total


def _is_maskable_structured_part(raw_part: object) -> bool:
    part_map: Final = as_str_mapping(raw_part)
    if part_map is None:
        return False
    part_type: Final = part_map.get("type")
    if part_type in {"tool_use", "tool_result", "thinking", "redacted_thinking", "input_json"}:
        return True
    if part_type == "document":
        if isinstance(part_map.get("content"), str) or as_object_list(part_map.get("content")) is not None:
            return True
        src: Final = as_str_mapping(part_map.get("source"))
        if src is not None:
            media: Final = str(src.get("media_type") or "").lower()
            return src.get("type") == "text" or media.startswith("text/")
    return False


def _should_passthrough_part(raw_part: object, skip_part_ids: AbstractSet[int]) -> bool:
    if id(raw_part) in skip_part_ids or is_text_part(raw_part):
        return True
    return not is_str_keyed_dict(raw_part) or _is_maskable_structured_part(raw_part)


def enforce_non_text_policy(
    messages: Sequence[object],
    config: LocalPresidioConfig,
    redact_jobs: list[ImageJob] | None = None,  # mutable-ok: appends queued image jobs for caller
    *,
    default_non_text_policy: str = "block",
    scan_images: bool = True,
    skip_part_ids: AbstractSet[int] = frozenset(),
) -> dict[str, int]:  # mutable-ok: mutable statistics dictionary
    stats: Final[dict[str, int]] = {  # mutable-ok: per-request policy counters
        "dropped_doc_image": 0,
        "dropped": 0,
        "passed": 0,
        "queued_redact": 0,
    }
    for index, message in enumerate(messages):
        if not is_str_keyed_dict(message):
            continue
        content = as_object_list(message.get("content"))
        if content is None:
            continue

        extracted_chars: int | None = None
        for raw_part in content:
            if is_text_part(raw_part):
                part_map = as_str_mapping(raw_part)
                if part_map is not None:
                    chars = extracted_file_text_chars(str(part_map["text"]))
                    if chars is not None:
                        extracted_chars = (extracted_chars or 0) + chars

        has_doc_text = extracted_chars is not None and extracted_chars >= config.min_extracted_chars
        scanned_doc = extracted_chars is not None and not has_doc_text

        new_content: list[object] = []  # mutable-ok: rebuilds message content parts when dropping items
        changed = False
        for raw_part in content:
            if _should_passthrough_part(raw_part, skip_part_ids):
                new_content.append(raw_part)
                continue
            part_type = str(raw_part.get("type") or "unknown")
            is_image = part_type in IMAGE_PART_TYPES
            is_doc_image = is_image and has_doc_text
            configured = config.doc_image_policy if is_doc_image else config.non_text_policy
            passthrough = is_image and not scan_images and configured in (None, "redact")
            policy = "pass" if passthrough else (configured or default_non_text_policy)
            note = (
                "[The page image of this file was removed (image content cannot be masked); "
                "rely on the extracted text above]"
                if is_doc_image
                else f"[A {part_type} part was removed: it cannot be masked]"
            )
            reason = (
                "the file text was extracted and the accompanying page image cannot be masked"
                if is_doc_image
                else (
                    "scanned file (no text extracted), the page image cannot be masked"
                    if scanned_doc and is_image
                    else f"{part_type} content cannot be masked"
                )
            )
            if policy == "redact" and is_image and redact_jobs is not None:
                redact_jobs.append(ImageJob(index, raw_part))
                stats["queued_redact"] += 1
                new_content.append(raw_part)
            elif policy in {"pass", "redact"}:
                stats["passed"] += 1
                new_content.append(raw_part)
            elif policy == "drop":
                stats["dropped_doc_image" if is_doc_image else "dropped"] += 1
                new_content.append({"type": "text", "text": note})
                changed = True
            else:
                raise_blocked(
                    f"messages[{index}] contains content that cannot be masked: {reason}. "
                    "Request rejected so sensitive data is not sent to the model. Remove that content, "
                    "or set PII_NON_TEXT_POLICY / PII_DOC_IMAGE_POLICY to pass / redact / drop."
                )
        if changed:
            message["content"] = new_content
    return stats


def _is_non_ascii(ch: str) -> bool:
    return bool(ch) and not ch.isascii()


def _parse_ocr_langs(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in re.split(r"[+,]", value or "") if part.strip())


@lru_cache(maxsize=8)
def _cached_tesseract_langs(binary: str) -> tuple[str, ...]:
    try:
        proc: Final = subprocess.run([binary, "--list-langs"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        verbose_proxy_logger.info("[LocalPresidio OCR] could not list tesseract languages: %s", exc)
        return ()
    if proc.returncode != 0:
        return ()
    return tuple(
        stripped
        for line in (proc.stdout or "").splitlines()
        if (stripped := line.strip()) and not stripped.lower().startswith("list of available")
    )


def _tesseract_installed_langs(binary: str = "") -> tuple[str, ...]:
    resolved: Final = shutil.which(binary) if binary else shutil.which("tesseract")
    return _cached_tesseract_langs(resolved) if resolved else ()


def _resolve_tesseract_langs(configured_raw: str) -> str:
    configured: Final = _parse_ocr_langs(configured_raw) or _parse_ocr_langs(DEFAULT_OCR_LANGS)
    installed: Final = _tesseract_installed_langs()
    if not installed:
        return "+".join(configured)
    kept: Final = tuple(lang for lang in configured if lang in installed)
    missing: Final = tuple(lang for lang in configured if lang not in installed)
    if missing:
        verbose_proxy_logger.warning(
            "[LocalPresidio OCR] tesseract missing traineddata for %s; using %s",
            missing,
            kept or ("eng",),
        )
    if kept:
        return "+".join(kept)
    fallback: Final = "eng" if "eng" in installed else installed[0]
    return fallback


class _NumpyModule(Protocol):
    def array(self, obj: object) -> object: ...


_LineRow: TypeAlias = tuple[Sequence[Sequence[float]], object, object]


class _RapidOcrV1Engine(Protocol):
    def __call__(
        self, img: object, *, return_word_box: bool = False
    ) -> tuple[Sequence[Row | _LineRow] | None, object]: ...


class _RapidOcrV1Module(Protocol):
    def RapidOCR(self) -> _RapidOcrV1Engine: ...


class _RapidOcrV3Output(Protocol):
    @property
    def boxes(self) -> Sequence[Sequence[Sequence[float]]] | None: ...

    @property
    def txts(self) -> Sequence[object] | None: ...


class _RapidOcrV3Engine(Protocol):
    def __call__(self, img: object) -> _RapidOcrV3Output | None: ...


class _RapidOcrV3Module(Protocol):
    def RapidOCR(self) -> _RapidOcrV3Engine: ...


class _SaveableImage(Protocol):
    def save(self, fp: str) -> object: ...


class _MeasurableFont(Protocol):
    def getlength(self, text: str) -> float: ...


def _ocr_line_from_quad(quad: Sequence[Sequence[float]], raw_text: object) -> OcrLine | None:
    text: Final = str(raw_text)
    if not text.strip():
        return None
    xs: Final = [float(pt[0]) for pt in quad]
    ys: Final = [float(pt[1]) for pt in quad]
    return OcrLine(text, ((0, len(text), (min(xs), min(ys), max(xs), max(ys))),))


_MIXED_FIELD: Final = re.compile(r"(?:[\u4e00-\u9fff][ \t]*){1,12}([：:＝=])[ \t]*([a-zA-Z0-9][^：:＝=\s]*)")


def _field_line(row: Row | _LineRow) -> OcrLine | None:
    if len(row) == 3:
        return _ocr_line_from_quad(row[0], row[1])
    quad, text, _, boxes, chars, _ = row
    line: Final = _ocr_line_from_quad(quad, text)
    field: Final = _MIXED_FIELD.fullmatch(text)
    if not line or not field or not boxes:
        return line
    if not chars or len(chars) != len(boxes) or len(chars) != len(text):
        return line
    if "".join(chars) != text or not all(boxes):
        return line
    # Preserve the whole value, including OCR margins. Equal character widths cut into full-width labels.
    x0, y0, x1, y1 = line.words[0][2]
    start: Final = field.start(2)
    separator: Final = boxes[field.start(1)]
    middle: Final = sum(x for x, _ in separator) / len(separator)
    boundary: Final = min(middle, min(min(point[0] for point in box) for box in boxes[start:]))
    if not x0 < boundary < x1:
        return line
    return OcrLine(
        text,
        ((0, start, (x0, y0, boundary, y1)), (start, len(text), (boundary, y0, x1, y1))),
    )


def _rapidocr_rows(engine: _RapidOcrV1Engine, image: object) -> Sequence[Row | _LineRow]:
    try:
        return engine(image, return_word_box=True)[0] or ()
    except TypeError as exc:
        if "return_word_box" not in str(exc):
            raise
        return engine(image)[0] or ()


def _build_rapidocr_backend() -> OcrBackendProtocol:
    np_mod: Final = require_attributes(importlib.import_module("numpy"), _NumpyModule, "array")
    try:
        v1_mod: Final = require_attributes(
            importlib.import_module("rapidocr_onnxruntime"),
            _RapidOcrV1Module,
            "RapidOCR",
        )
    except ImportError as v1_err:
        try:
            v3_mod: Final = require_attributes(
                importlib.import_module("rapidocr"),
                _RapidOcrV3Module,
                "RapidOCR",
            )
        except ImportError as v3_err:
            raise ImportError(f"rapidocr_onnxruntime: {v1_err}; rapidocr: {v3_err}") from v3_err
        engine_v3: Final = v3_mod.RapidOCR()

        def run_v3(image: object) -> Sequence[OcrLine]:
            out: Final = engine_v3(np_mod.array(image))
            if out is None or out.boxes is None or out.txts is None:
                return ()
            lines: Final[list[OcrLine]] = []  # mutable-ok: collects OCR lines
            for box, raw_text in zip(out.boxes, out.txts):
                line = _ocr_line_from_quad(box, raw_text)
                if line is not None:
                    lines.append(line)
            return tuple(lines)

        return run_v3
    else:
        engine_v1: Final = v1_mod.RapidOCR()

        def run_v1(image: object) -> Sequence[OcrLine]:
            lines: Final[list[OcrLine]] = []  # mutable-ok: collects OCR lines
            for row in _rapidocr_rows(engine_v1, np_mod.array(image)):
                line = _field_line(row)
                if line is not None:
                    lines.append(line)
            return tuple(lines)

        return run_v1


def _build_tesseract_backend(ocr_langs: str) -> OcrBackendProtocol:
    binary: Final = shutil.which("tesseract")
    if not binary:
        raise RuntimeError("tesseract not found")
    langs: Final = _resolve_tesseract_langs(ocr_langs)

    def run_tesseract(image: object) -> Sequence[OcrLine]:
        saveable: Final = require_attributes(image, _SaveableImage, "save")
        with tempfile.TemporaryDirectory() as tmp:
            path: Final = os.path.join(tmp, "page.png")
            saveable.save(path)
            proc: Final = subprocess.run(
                [binary, path, "stdout", "-l", langs, "tsv"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[:200])

        grouped: Final[OrderedDict[tuple[str, str, str], list[tuple[str, BoundingBox]]]] = (  # mutable-ok: TSV grouping
            OrderedDict()
        )
        for row in proc.stdout.splitlines()[1:]:
            cols = row.split("\t")
            if len(cols) < 12 or cols[0] != "5":
                continue
            word = cols[11].strip()
            if not word or float(cols[10]) < 0:
                continue
            left, top, width, height = float(cols[6]), float(cols[7]), float(cols[8]), float(cols[9])
            grouped.setdefault((cols[2], cols[3], cols[4]), []).append((word, (left, top, left + width, top + height)))

        lines: Final[list[OcrLine]] = []  # mutable-ok: collects assembled OCR lines
        for words in grouped.values():
            line_text = ""
            spans: list[OcrWordBox] = []  # mutable-ok: word boxes in current line
            for raw_word, box in words:
                cleaned_word = re.sub(r"(?<=[^\x00-\x7f])\s+(?=[^\x00-\x7f])", "", raw_word)
                if line_text and not (_is_non_ascii(line_text[-1]) and _is_non_ascii(cleaned_word[0])):
                    line_text += " "
                spans.append((len(line_text), len(line_text) + len(cleaned_word), box))
                line_text += cleaned_word
            if line_text.strip():
                lines.append(OcrLine(line_text, spans))
        return tuple(lines)

    return run_tesseract


def _join_split_emails(lines: tuple[OcrLine, ...]) -> tuple[OcrLine, ...]:
    # RapidOCR can split the @ glyph between two overlapping boxes and return the domain first.
    merged: Final = list(lines)
    consumed: Final[set[int]] = set()  # mutable-ok: omit boxes merged into the local part
    for index, domain in enumerate(lines):
        if len(domain.words) != 1 or not re.fullmatch(r"@[\w.-]+\.[a-zA-Z]{2,}", domain.text):
            continue
        x, y, right, bottom = domain.words[0][2]
        height = bottom - y
        for pos, left in enumerate(merged):
            if len(left.words) != 1 or not re.fullmatch(r"[\w.+-]{1,64}\(?", left.text):
                continue
            x0, y0, x1, y1 = left.words[0][2]
            if not (x0 < x < right and abs(x1 - x) < height / 2 and abs(y0 - y) + abs(y1 - bottom) < height / 2):
                continue
            text = left.text.removesuffix("(") + domain.text
            merged[pos] = OcrLine(text, ((0, len(text), (x0, min(y0, y), max(x1, right), max(y1, bottom))),))
            consumed.add(index)
            break
    return tuple(line for i, line in enumerate(merged) if i not in consumed)


class OcrManager:
    def __init__(self, config: LocalPresidioConfig, backend: OcrBackendProtocol | None = None) -> None:
        self._config: Final = config
        self._injected_backend: Final = backend
        self._backend: OcrBackendProtocol | None = None
        self._tried: bool = False
        self._init_lock: Final = threading.Lock()
        self._cache: Final[OrderedDict[str, tuple[OcrLine, ...]]] = OrderedDict()  # mutable-ok: bounded LRU cache
        self._cache_lock: Final = threading.Lock()

    def _engine_order(self) -> tuple[str, ...]:
        if self._config.ocr_engine != "auto":
            return (self._config.ocr_engine,)
        extra: Final = frozenset(_parse_ocr_langs(self._config.ocr_langs)) - _RAPIDOCR_LANGS
        if extra and shutil.which("tesseract") and (extra & frozenset(_tesseract_installed_langs())):
            return ("tesseract", "rapidocr")
        return ("rapidocr", "tesseract")

    def _get_backend(self) -> OcrBackendProtocol | None:
        if self._injected_backend is not None:
            return self._injected_backend
        with self._init_lock:
            if self._tried:
                return self._backend
            self._tried = True
            for name in self._engine_order():
                if name not in {"rapidocr", "tesseract"}:
                    continue
                built = self._try_build_engine(name)
                if built is not None:
                    self._backend = built
                    return built
            return None

    def _try_build_engine(self, name: str) -> OcrBackendProtocol | None:
        try:
            return _build_rapidocr_backend() if name == "rapidocr" else _build_tesseract_backend(self._config.ocr_langs)
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            verbose_proxy_logger.info("[LocalPresidio OCR] engine=%s unavailable: %s", name, exc)
            return None

    def ocr_lines_for(self, raw: bytes, *, cache: bool = True) -> tuple[OcrLine, ...] | None:
        key: Final = hashlib.sha1(raw).hexdigest()
        with self._cache_lock:
            cached: Final = self._cache.get(key) if cache else None
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        backend: Final = self._get_backend()
        if backend is None:
            return None
        try:
            from PIL import Image

            img: Final = Image.open(io.BytesIO(raw))
            img.load()
            lines: Final = _join_split_emails(tuple(backend(img.convert("RGB"))))
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            verbose_proxy_logger.warning("[LocalPresidio OCR] failed: %s", exc)
            return None
        if not cache:
            return lines
        with self._cache_lock:
            self._cache[key] = lines
            while len(self._cache) > max(self._config.ocr_cache_size, 1):
                self._cache.popitem(last=False)
        return lines

    async def prepare_image_jobs(self, jobs: Sequence[ImageJob]) -> None:
        pending: Final[list[ImageJob]] = []  # mutable-ok: jobs with valid decoded image bytes
        for job in jobs:
            url = _image_url_of(job.part)
            match = _DATA_URL_RE.match(url) if isinstance(url, str) else None
            if not match:
                continue
            try:
                raw = base64.b64decode(match.group("b64"), validate=False)
            except (binascii.Error, ValueError) as exc:
                verbose_proxy_logger.debug("[LocalPresidio OCR] invalid base64 data URL: %s", exc)
                continue
            if len(raw) > self._config.image_max_bytes:
                continue
            job.raw = raw
            pending.append(job)

        if not pending:
            return
        results: Final = await asyncio.gather(
            *(asyncio.to_thread(self.ocr_lines_for, job.raw) for job in pending if job.raw is not None),
            return_exceptions=True,
        )
        for job, lines in zip(pending, results):
            job.lines = None if isinstance(lines, BaseException) else lines


def _image_url_of(part: Mapping[str, object]) -> str | None:
    value: Final = part.get("image_url")
    nested: Final = as_str_mapping(value)
    if nested is not None:
        url: Final = nested.get("url")
        return url if isinstance(url, str) else None
    return value if isinstance(value, str) else None


def _set_image_url(part: dict[str, object], url: str) -> None:  # mutable-ok: updates message image_url in place
    existing: Final = part.get("image_url")
    if is_str_keyed_dict(existing):
        existing["url"] = url
    else:
        part["image_url"] = url  # rebind-ok: updates message image_url part dict in place


def find_font_path(need_cjk: bool, custom_font: str = "") -> str | None:
    prefix: Final = (custom_font,) if custom_font else ()
    candidates: Final = prefix + _CJK_FONT_CANDIDATES + (() if need_cjk else _LATIN_FONT_CANDIDATES)
    return next((path for path in candidates if path and os.path.exists(path)), None)


def _load_font(size: int, need_cjk: bool, custom_font: str = "") -> object | None:
    from PIL import ImageFont

    path: Final = find_font_path(need_cjk, custom_font)
    if path:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, ValueError) as exc:
            verbose_proxy_logger.debug("[LocalPresidio Image Redact] font load failed (%s): %s", path, exc)
    if need_cjk:
        return None
    try:
        return ImageFont.load_default(size)
    except (OSError, ValueError, TypeError):
        return ImageFont.load_default()


def _span_box(line: OcrLine, start: int, end: int) -> BoundingBox | None:
    boxes: Final[list[BoundingBox]] = []  # mutable-ok: proportional word slice boxes
    for word_start, word_end, (x0, y0, x1, y1) in line.words:
        s = max(start, word_start)
        e = min(end, word_end)
        if s >= e:
            continue
        count = word_end - word_start
        width = x1 - x0
        boxes.append((x0 + width * (s - word_start) / count, y0, x0 + width * (e - word_start) / count, y1))
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def redact_image_bytes(
    raw: bytes,
    edits: Sequence[tuple[OcrLine, Sequence[ReplacementEdit]]],
    custom_font: str = "",
) -> bytes | None:
    from PIL import Image, ImageDraw

    base_img: Final = Image.open(io.BytesIO(raw))
    base_img.load()
    image: Final = base_img.convert("RGB")
    draw: Final = ImageDraw.Draw(image)
    width, height = image.size
    regions = 0  # rebind-ok: counts redacted bounding boxes

    for line, replacements in edits:
        for start, end, fake in replacements:
            box = _span_box(line, start, end)
            if box is None:
                return None
            x0 = max(0, int(box[0]) - 5)
            y0 = max(0, int(box[1]) - 2)
            x1 = min(width, int(box[2]) + 5)
            y1 = min(height, int(box[3]) + 2)
            if x1 <= x0 or y1 <= y0:
                return None
            crop = image.crop((x0, y0, x1, y1)).resize((24, 6))
            colors = crop.getcolors(maxcolors=24 * 6) or []
            bg_raw = max(colors, key=lambda item: item[0])[1] if colors else (255, 255, 255)
            background = (
                (int(bg_raw[0]), int(bg_raw[1]), int(bg_raw[2]))
                if isinstance(bg_raw, tuple) and len(bg_raw) >= 3
                else (255, 255, 255)
            )
            draw.rectangle((x0, y0, x1, y1), fill=background)
            regions += 1

            label = fake.strip()
            luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2]
            foreground = (0, 0, 0) if luminance > 128 else (255, 255, 255)
            need_cjk = any(_is_non_ascii(ch) for ch in label)
            size = max(8, int((y1 - y0) * 0.8))
            font = _load_font(size, need_cjk, custom_font)
            if font is None:
                draw.rectangle((x0, y0, x1, y1), fill=foreground)
                continue
            while size > 8 and has_attributes(font, _MeasurableFont, "getlength") and font.getlength(label) > (x1 - x0):
                size -= 1
                font = _load_font(size, need_cjk, custom_font)
            draw.text((x0, (y0 + y1) / 2), label, font=font, fill=foreground, anchor="lm")  # pyright: ignore[reportArgumentType]  # PIL font protocol

    if regions == 0:
        return None
    out: Final = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def apply_image_redactions(jobs: Sequence[ImageJob], custom_font: str = "") -> int:
    regions = 0  # rebind-ok: counts total painted image regions across jobs
    for job in jobs:
        if not job.edits or job.raw is None:
            continue
        try:
            redacted = redact_image_bytes(job.raw, job.edits, custom_font)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            verbose_proxy_logger.warning("[LocalPresidio Image Redact] failed: %s", exc)
            continue
        if redacted is None:
            continue
        _set_image_url(job.part, "data:image/png;base64," + base64.b64encode(redacted).decode("ascii"))
        regions += sum(len(reps) for _, reps in job.edits)
    return regions


def add_ocr_table_person_spans(
    segments: Sequence[TextSegment],
    public_persons: AbstractSet[str] = frozenset(),
    extra_zh_excluded: AbstractSet[str] = frozenset(),
) -> int:
    excluded: Final = BASE_ZH_PERSON_EXCLUDED_WORDS | extra_zh_excluded
    added = 0  # rebind-ok: counts table-adjacent inferred Chinese names
    for index, segment in enumerate(segments[:-1]):
        if any(kind == "PERSON" for _, _, kind, _ in segment.spans):
            continue
        name = segment.text.strip()
        if not is_plausible_chinese_name(name) or name in excluded or normalize_name(name) in public_persons:
            continue
        next_segment = segments[index + 1]
        if not any(kind == "STREET_ADDRESS" for _, _, kind, _ in next_segment.spans):
            continue
        start = segment.text.find(name)
        merged = sorted(
            (*segment.spans, (start, start + len(name), "PERSON", 0.9)),
            key=lambda sp: (sp[0], sp[1], sp[2]),
        )
        segment.spans = tuple(merged)
        added += 1
    return added

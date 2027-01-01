"""Validate inline images and extract text from document attachments for managed chat."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, TypeAlias
from xml.etree import ElementTree

from fastapi import HTTPException
from pydantic import Field, TypeAdapter, model_validator
from pydantic_core import PydanticCustomError

from litellm.proxy.guardrails.guardrail_hooks.local_presidio.image_redactor import OcrManager, redact_image_bytes
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.input_sources import InputRanges
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.models import (
    OcrBackendProtocol,
    OcrLine,
    OcrWordBox,
    ReplacementEdit,
)
from litellm.proxy.guardrails.guardrail_hooks.local_presidio.page_renderer import render_pdf

from .gateway_policy import Contract, gateway_detector
from .gateway_tools import MAX_CHAT_CHARS, Message, MessageFields

_MAX_BYTES: Final = 8 * 1024 * 1024
_MAX_PIXELS: Final = 12_000_000
_OFFICE: Final = "application/vnd.openxmlformats-officedocument."
_TYPES: Final = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".docx": _OFFICE + "wordprocessingml.document",
    ".xlsx": _OFFICE + "spreadsheetml.sheet",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


class File(Contract):
    filename: str = Field(min_length=1, max_length=255, pattern=r"^[^/\\\x00-\x1f]+$")
    file_data: str = Field(repr=False, max_length=12_000_000)


class Inline(Contract):
    type: Literal["file"]
    file: File


class ImageURL(Contract):
    url: str = Field(repr=False, max_length=12_000_000)
    detail: Literal["auto", "low", "high"] = "auto"


class Picture(Contract):
    type: Literal["image_url"]
    image_url: ImageURL


class Text(Contract):
    type: Literal["text"]
    text: str = Field(repr=False, max_length=MAX_CHAT_CHARS)


_Part: TypeAlias = Annotated[Text | Inline | Picture, Field(discriminator="type")]


class Incoming(MessageFields):
    content: str | tuple[_Part, ...] | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def check_content(self) -> Self:
        if self.content is None and not self.tool_calls:
            raise PydanticCustomError("missing_content", "Expected message content or tool calls")
        return self


def _validate_image(raw: bytes, mime: str | None = None) -> None:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > _MAX_PIXELS or getattr(im, "n_frames", 1) != 1:
                raise HTTPException(422, "invalid_image_size")
            if mime and Image.MIME.get(im.format or "") != mime:
                raise HTTPException(422, "invalid_attachment_type")
            im.verify()
    except Image.DecompressionBombError:
        raise HTTPException(422, "invalid_image_size") from None
    except (ValueError, OSError, SyntaxError):
        raise HTTPException(422, "unreadable_attachment") from None


def _require_blank_image(raw: bytes) -> None:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        if image.getcolors(maxcolors=1) is None:
            raise HTTPException(422, "no_image_text")


class LocalOCR:
    def __init__(self, backend: OcrBackendProtocol | None = None) -> None:
        self.engine: Final = OcrManager(gateway_detector().config, backend)
        self.lock: Final = threading.Lock()

    def lines(self, raw: bytes) -> tuple[OcrLine, ...]:
        with self.lock:
            lines: Final = self.engine.ocr_lines_for(raw, cache=False)
        if lines is None:
            raise HTTPException(503, "local_ocr_unavailable")
        return lines

    def read(self, raw: bytes) -> str:
        _validate_image(raw)
        return "\n".join(line.text for line in self.lines(raw))


@lru_cache(maxsize=1)
def local_ocr() -> LocalOCR:
    return LocalOCR()


@dataclass(frozen=True, slots=True)
class ImagePart:
    picture: Picture
    raw: bytes = field(repr=False)

    layer: str = field(default="", repr=False)
    page: int = 0

    def scan(self) -> OcrLine:
        lines: Final = local_ocr().lines(self.raw)
        text: Final = "\n".join(line.text for line in lines)
        if "\x00" in text or len(text) > 100000:
            raise HTTPException(422, "invalid_image_text")
        if not text.strip():
            _require_blank_image(self.raw)
            return OcrLine("", ())

        def words() -> Iterator[OcrWordBox]:
            offset = 0  # rebind-ok: account for the separating newline in the joined text
            for line in lines:
                for start, end, box in line.words:
                    yield start + offset, end + offset, box
                offset += len(line.text) + 1

        return OcrLine(text, tuple(words()))

    def render(self, line: OcrLine, edits: tuple[ReplacementEdit, ...]) -> Picture:
        if not edits:
            return self.picture
        try:
            raw: Final = redact_image_bytes(self.raw, ((line, edits),), gateway_detector().config.image_font)
        except (ImportError, OSError, ValueError, RuntimeError):
            raise HTTPException(503, "image_redaction_failed") from None
        if raw is None:
            raise HTTPException(503, "image_redaction_failed")
        url: Final = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        return Picture(type="image_url", image_url=self.picture.image_url.model_copy(update={"url": url}))


def _image(image: ImageURL) -> ImagePart:
    header, _, encoded = image.url.partition(",")
    if header not in ("data:image/png;base64", "data:image/jpeg;base64"):
        raise HTTPException(422, "inline_image_required")
    try:
        raw: Final = base64.b64decode(encoded, validate=True)
        if not 0 < len(raw) <= _MAX_BYTES:
            raise HTTPException(422, "invalid_attachment_size")
        _validate_image(raw, header.removeprefix("data:").removesuffix(";base64"))
    except ImportError:
        raise HTTPException(503, "attachment_engine_unavailable") from None
    except ValueError:
        raise HTTPException(422, "unreadable_attachment") from None
    return ImagePart(Picture(type="image_url", image_url=image), raw)


def _pdf_page_text(png: bytes, layer: str) -> str:
    text: Final = "\n".join(dict.fromkeys((layer, local_ocr().read(png).strip()))).strip()
    if not text:
        _require_blank_image(png)
    return text


def _pdf(raw: bytes) -> Extracted:
    pages: Final = tuple(_pdf_page_text(png, layer) for png, layer in render_pdf(raw, 12))
    return _ocr_text(pages, "\n\n")


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    data: Final = archive.read(name).decode("utf-8-sig")
    if "<!DOCTYPE" in data or "<!ENTITY" in data or "\x00" in data:
        raise HTTPException(422, "unsupported_office_xml")
    return ElementTree.fromstring(data)


def _cell_text(node: ElementTree.Element) -> str:
    return "".join(el.text or "" for el in node.iter() if el.tag.rsplit("}", 1)[-1] == "t")


@dataclass(frozen=True, slots=True)
class Extracted:
    text: str = field(repr=False)
    word_breaks: frozenset[int] = frozenset()
    ocr_ranges: InputRanges = ()


def _ocr_text(pages: tuple[str, ...], separator: str, prefix: Extracted | None = None) -> Extracted:
    def ranges() -> Iterator[tuple[int, int]]:
        offset = len(prefix.text) + len(separator) if prefix else 0  # rebind-ok: advance past each OCR page
        for page in pages:
            if page:
                yield offset, offset + len(page)
            offset += len(page) + len(separator)

    text: Final = separator.join((prefix.text, *pages) if prefix else pages)
    return Extracted(text, prefix.word_breaks if prefix else frozenset(), tuple(ranges()))


def _word_paragraphs(z: zipfile.ZipFile) -> Iterator[ElementTree.Element]:
    for name in sorted(z.namelist()):
        if re.fullmatch(r"word/(document|header\d+|footer\d+|footnotes|endnotes)\.xml", name):
            yield from _xml(z, name).iterfind(".//{*}p")


def _word_text(z: zipfile.ZipFile) -> Extracted:
    controls: Final = {"tab": "\t", "br": "\n", "cr": "\n"}
    text: Final = io.StringIO()
    breaks: Final[set[int]] = set()  # mutable-ok: collect only layout controls, excluding paragraph boundaries
    for index, paragraph in enumerate(_word_paragraphs(z)):
        if index:
            text.write("\n")
        run_children = frozenset(paragraph.iterfind(".//{*}r/*"))
        for node in paragraph.iter():
            tag = node.tag.rsplit("}", 1)[-1]
            if tag == "t":
                text.write(node.text or "")
            elif tag in controls and node in run_children:
                breaks.add(text.tell())
                text.write(controls[tag])
        if text.tell() > 100000:
            raise HTTPException(422, "empty_or_oversize_attachment")
    return Extracted(text.getvalue(), frozenset(breaks))


def _sheet_lines(z: zipfile.ZipFile) -> Iterator[str]:
    names: Final = sorted(z.namelist())
    strings: Final = (
        tuple(_cell_text(si) for si in _xml(z, "xl/sharedStrings.xml").iterfind(".//{*}si"))
        if "xl/sharedStrings.xml" in names
        else ()
    )
    for name in names:
        if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name):
            for cell in _xml(z, name).iterfind(".//{*}c"):
                value = cell.findtext("{*}v") or ""
                if cell.find("{*}f") is not None:
                    raise HTTPException(422, "unsupported_spreadsheet_formula")
                if cell.get("t") == "s":
                    if not value.isdecimal():
                        raise HTTPException(422, "invalid_shared_string")
                    yield strings[int(value)]
                else:
                    yield _cell_text(cell) or value


def _office(raw: bytes, suffix: str) -> Extracted:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info: Final = z.infolist()
        if len(info) > 256 or sum(i.file_size for i in info) > 16 * 1024 * 1024:
            raise HTTPException(422, "attachment_too_large")
        if len(set(z.namelist())) != len(info) or any(i.flag_bits & 1 for i in info):
            raise HTTPException(422, "invalid_office_archive")
        if any(i.filename.endswith(".bin") or "/embeddings/" in i.filename for i in info):
            raise HTTPException(422, "unsupported_embedded_content")
        content: Final = _word_text(z) if suffix == ".docx" else Extracted("\n".join(_sheet_lines(z)))
        images: Final = tuple(name for name in z.namelist() if "/media/" in name)
        if len(images) > 8:
            raise HTTPException(422, "too_many_images")
        return _ocr_text(tuple(local_ocr().read(z.read(name)) for name in images), "\n", content)


def extract_file(file: File) -> Extracted:
    suffix: Final = "." + file.filename.rsplit(".", 1)[-1].lower()
    mime: Final = _TYPES.get(suffix)
    if mime is None:
        raise HTTPException(422, "unsupported_attachment")
    header, sep, encoded = file.file_data.partition(",")
    if sep and header != f"data:{mime};base64":
        raise HTTPException(422, "invalid_attachment_type")
    try:
        raw: Final = base64.b64decode(encoded if sep else header, validate=True)
        if not 0 < len(raw) <= _MAX_BYTES:
            raise HTTPException(422, "invalid_attachment_size")
        content: Final = (
            _pdf(raw)
            if suffix == ".pdf"
            else _office(raw, suffix)
            if suffix in (".docx", ".xlsx")
            else _ocr_text((local_ocr().read(raw),), "\n")
            if mime.startswith("image/")
            else Extracted(raw.decode("utf-8-sig"))
        )
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(503, "attachment_engine_unavailable") from None
    except (
        ValueError,
        OSError,
        RuntimeError,
        IndexError,
        KeyError,
        OverflowError,
        ElementTree.ParseError,
        zipfile.BadZipFile,
    ):
        # Decoder failures may contain filenames, content, or diagnostics from native libraries.
        raise HTTPException(422, "unreadable_attachment") from None
    if not content.text.strip() or "\x00" in content.text or len(content.text) > 100000:
        raise HTTPException(422, "empty_or_oversize_attachment")
    prefix: Final = file.filename + "\n"
    return Extracted(
        prefix + content.text,
        frozenset(len(prefix) + i for i in content.word_breaks),
        tuple((len(prefix) + start, len(prefix) + end) for start, end in content.ocr_ranges),
    )


def extract(file: File) -> str:
    return extract_file(file).text


@dataclass(frozen=True, slots=True)
class Segment:
    index: int
    text: str
    attachment: bool
    image: ImagePart | None = None
    word_breaks: frozenset[int] = frozenset()
    ocr_ranges: InputRanges = ()


@dataclass(frozen=True, slots=True)
class Layout:
    digest: str
    indexes: tuple[int, ...]
    attachments: frozenset[int]
    count: int
    images: Mapping[int, ImagePart] = field(repr=False)
    word_breaks: Mapping[int, frozenset[int]] = field(default_factory=dict[int, frozenset[int]])
    ocr_ranges: Mapping[int, InputRanges] = field(default_factory=dict[int, InputRanges])

    def assemble(self, messages: tuple[Message, ...], pictures: Mapping[int, Picture]) -> Iterator[Message | Incoming]:
        for _, positions in groupby(range(len(messages)), self.indexes.__getitem__):
            indexes = tuple(positions)
            if not any(i in self.images for i in indexes):
                yield from (messages[i] for i in indexes)
                continue
            first = messages[indexes[0]]
            parts: list[Text | Picture] = []  # mutable-ok: interleave protected text and images
            for i in indexes:
                if messages[i].content:
                    parts.append(Text(type="text", text=messages[i].content))
                if i in self.images:
                    parts.append(pictures[i])
            yield Incoming(role=first.role, name=first.name, content=tuple(parts))


def _pdf_images(index: int, file: File) -> Iterator[Segment]:
    header, sep, encoded = file.file_data.partition(",")
    if sep and header != "data:application/pdf;base64":
        raise HTTPException(422, "invalid_attachment_type")
    try:
        raw: Final = base64.b64decode(encoded if sep else header, validate=True)
        cfg: Final = gateway_detector().config
        if len(raw) > min(_MAX_BYTES, cfg.pdf_max_bytes) or not {"image", "pdf"}.issubset(cfg.admitted_modalities):
            raise HTTPException(422, "invalid_pdf")
        pages: Final = render_pdf(raw, min(12, cfg.pdf_max_pages))
    except HTTPException:
        raise
    except (ImportError, ValueError, OSError, RuntimeError, OverflowError, IndexError, KeyError, TypeError):
        raise HTTPException(422, "unreadable_attachment") from None
    for number, (png, layer) in enumerate(pages, 1):
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        picture = Picture(type="image_url", image_url=ImageURL(url=url))
        image = ImagePart(picture, png, file.filename + "\n" + layer, number)
        yield Segment(index, f"attachment.pdf [{number}/{len(pages)}]", True, image)


def _parts(index: int, message: Incoming) -> Iterator[Segment]:
    if message.content is None:
        yield Segment(index, "", False)
        return
    if isinstance(message.content, str):
        yield Segment(index, message.content, False)
        return
    adjacent: Final[list[str]] = []  # mutable-ok: merge split text before matching keywords
    for item in message.content:
        if isinstance(item, Text):
            adjacent.append(item.text)
            continue
        if adjacent:
            yield Segment(index, "".join(adjacent), False)
            adjacent.clear()
        if isinstance(item, Picture):
            yield Segment(index, "", True, _image(item.image_url))
            continue
        mime = _TYPES.get("." + item.file.filename.rsplit(".", 1)[-1].lower())
        if mime == "application/pdf" and gateway_detector().config.attachment_vision:
            yield from _pdf_images(index, item.file)
        elif mime and mime.startswith("image/"):
            data = item.file.file_data
            prefix = f"data:{mime};base64,"
            if "," in data and not data.startswith(prefix):
                raise HTTPException(422, "invalid_attachment_type")
            image = _image(ImageURL(url=data if "," in data else prefix + data))
            if gateway_detector().config.attachment_vision:
                yield Segment(index, "attachment.png", True, ImagePart(image.picture, image.raw, item.file.filename))
            else:
                yield Segment(index, item.file.filename, True, image)
        else:
            content = extract_file(item.file)
            yield Segment(index, content.text, True, word_breaks=content.word_breaks, ocr_ranges=content.ocr_ranges)
    if adjacent:
        yield Segment(index, "".join(adjacent), False)


def expand(raw: bytes) -> tuple[Mapping[str, object], Layout]:
    body: Final = TypeAdapter(Mapping[str, object]).validate_json(raw)
    messages: Final = TypeAdapter(tuple[Incoming, ...]).validate_python(body.get("messages"))
    if not 1 <= len(messages) <= 512:
        raise HTTPException(422, "invalid_message_count")
    # Reject before decoding images or rendering PDF pages. Keep the expanded segment limit below.
    attachments = 0
    segments = 0
    for message in messages:
        if not isinstance(message.content, tuple):
            segments += 1
            continue
        if not 1 <= len(message.content) <= 64:
            raise HTTPException(422, "invalid_parts")
        in_text = False
        for item in message.content:
            if isinstance(item, Text):
                if not in_text:
                    segments += 1
                in_text = True
            else:
                if message.role != "user":
                    raise HTTPException(422, "attachment_requires_user_message")
                in_text = False
                segments += 1
                attachments += 1
                if attachments > 8:
                    raise HTTPException(422, "too_many_parts")
    if segments > 512:
        raise HTTPException(422, "too_many_parts")
    digest: Final = hashlib.sha256(
        json.dumps(body["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    parts: Final[list[Segment]] = []  # mutable-ok: enforce limits during extraction
    for index, msg in enumerate(messages):
        for part in _parts(index, msg):
            parts.append(part)
            if len(parts) > 512:
                raise HTTPException(422, "too_many_parts")
    layout: Final = Layout(
        digest,
        tuple(p.index for p in parts),
        frozenset(i for i, p in enumerate(parts) if p.attachment),
        len(messages),
        MappingProxyType({i: p.image for i, p in enumerate(parts) if p.image is not None}),
        MappingProxyType({i: p.word_breaks for i, p in enumerate(parts) if p.word_breaks}),
        MappingProxyType({i: p.ocr_ranges for i, p in enumerate(parts) if p.ocr_ranges}),
    )
    expanded: Final = [
        {**messages[p.index].model_dump(exclude={"content"}, exclude_none=True), "content": p.text} for p in parts
    ]
    return {**body, "messages": expanded}, layout

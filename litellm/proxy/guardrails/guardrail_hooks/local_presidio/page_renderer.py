"""Serialize PDFium only while copying rendered page pixels and local text layers."""

from __future__ import annotations

import importlib
import io
import threading
from typing import Final, Protocol

from fastapi import HTTPException

from litellm.litellm_core_utils.attribute_shapes import require_attributes

_PDF_LOCK: Final = threading.Lock()
_MAX_PIXELS: Final = 12_000_000


class _Pixels(Protocol):
    def save(self, fp: io.BytesIO, format: str) -> None: ...


class _Bitmap(Protocol):
    def to_pil(self) -> _Pixels: ...
    def close(self) -> None: ...


class _TextPage(Protocol):
    def get_text_bounded(self) -> str: ...
    def close(self) -> None: ...


class _Page(Protocol):
    def get_size(self) -> tuple[float, float]: ...
    def get_textpage(self) -> _TextPage: ...
    def render(self, *, scale: float) -> _Bitmap: ...
    def close(self) -> None: ...


class _Document(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, key: int) -> _Page: ...
    def close(self) -> None: ...


class _PDF(Protocol):
    def PdfDocument(self, data: bytes) -> _Document: ...


def _pdf_page(page: _Page) -> tuple[bytes, str]:
    width, height = page.get_size()
    if not (0 < width <= 3000 and 0 < height <= 3000 and width * height * 4 <= _MAX_PIXELS):
        raise HTTPException(422, "invalid_page_size")
    layer: Final = page.get_textpage()
    try:
        text: Final = layer.get_text_bounded().strip()
    finally:
        layer.close()
    bitmap: Final = page.render(scale=2)
    try:
        buf: Final = io.BytesIO()
        bitmap.to_pil().save(buf, format="PNG")
        return buf.getvalue(), text
    finally:
        bitmap.close()


def render_pdf(raw: bytes, limit: int) -> tuple[tuple[bytes, str], ...]:
    if not raw.startswith(b"%PDF-") or b"/Encrypt" in raw:
        raise HTTPException(422, "invalid_or_encrypted_pdf")
    engine: Final = require_attributes(importlib.import_module("pypdfium2"), _PDF, "PdfDocument")
    # PDFium cannot process multiple documents concurrently in the same process.
    with _PDF_LOCK:
        pdf: Final = engine.PdfDocument(raw)
        try:
            if not 1 <= len(pdf) <= limit:
                raise HTTPException(422, "invalid_page_count")
            pages: Final[list[tuple[bytes, str]]] = []  # mutable-ok: consume one page at a time
            for idx in range(len(pdf)):
                page = pdf[idx]
                try:
                    pages.append(_pdf_page(page))
                    if sum(len(png) for png, _ in pages) > 64 * 1024 * 1024:
                        raise HTTPException(422, "attachment_limit")
                finally:
                    page.close()
            return tuple(pages)
        finally:
            pdf.close()

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from PIL import Image, ImageDraw, ImageFont

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .config import LocalPresidioConfig
from .errors import PdfInspectionFailure, UnsupportedModalityFailure, raise_guardrail_blocked
from .image_redactor import OcrManager, redact_image_bytes
from .models import OcrLine, PdfRendererProtocol, ReplacementEdit, TextSegment
from .recognizers import detect_language, find_execution_secrets
from .surrogates import ConversationAnonymizer

_MAX_INFLATE_BYTES: Final = 16 * 1024 * 1024
_PDF_MAGIC: Final = b"%PDF-"
_OBJ_RE: Final = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*?)endobj", re.DOTALL)
_STREAM_RE: Final = re.compile(rb"<<(.*?)>>\s*stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PAGE_REF_RE: Final = re.compile(rb"/Type\s*/Page\b(?!s)")
_CONTENTS_REF_RE: Final = re.compile(rb"/Contents\s+(?:(\d+)\s+\d+\s+R|\[([^\]]+)\])")
_REF_ID_RE: Final = re.compile(rb"(\d+)\s+\d+\s+R")
_XOBJECT_IMAGE_RE: Final = re.compile(rb"/Subtype\s*/Image\b")
_ENCRYPT_RE: Final = re.compile(rb"/Encrypt\b")
_DANGEROUS_PDF_RE: Final = re.compile(rb"/(?:EmbeddedFiles|JavaScript|JS|Launch|RichMedia|XFA)\b")
_ANNOT_TEXT_RE: Final = re.compile(rb"/(?:Contents|V|TU|T)\s*\(((?:\\.|[^\\)])*)\)")
_TEXT_SHOW_OP_RE: Final = re.compile(rb"(\((?:\\.|[^\\)])*\)|<[0-9A-Fa-f\s]+>)\s*(?:Tj|'|\"|\s*TJ)")
_TEXT_ARRAY_RE: Final = re.compile(rb"\[(.*?)\]\s*TJ", re.DOTALL)
_TEXT_LIT_RE: Final = re.compile(rb"\(((?:\\.|[^\\)])*)\)|<([0-9A-Fa-f\s]+)>")
_INT_FIELD_RE_MAP: Final = {
    "Width": re.compile(rb"/Width\s+(\d+)"),
    "Height": re.compile(rb"/Height\s+(\d+)"),
}

_DISALLOWED_PART_TYPES: Final[frozenset[str]] = frozenset(
    {"input_audio", "audio", "audio_url", "video", "video_url", "input_video"}
)


@dataclass(slots=True)
class PdfPageData:
    page_number: int
    structural_text: str
    structural_segment: TextSegment | None = None
    image_bytes_list: tuple[bytes, ...] = ()
    ocr_segments: list[tuple[bytes, tuple[OcrLine, ...], list[TextSegment]]] = field(  # mutable-ok: links page OCR jobs
        default_factory=list
    )


@dataclass(slots=True)
class PdfAttachmentJob:
    carrier_kind: str
    carrier_dict: dict[str, object]  # mutable-ok: mutated in place with sanitized text or flattened PDF
    payload_holder: dict[str, object]  # mutable-ok: holder of file/source metadata
    filename_key: str
    raw_filename: str
    filename_segment: TextSegment | None
    attachment_id: str
    raw_bytes: bytes
    page_count: int
    pages: tuple[PdfPageData, ...]
    original_metadata_values: tuple[str, ...] = ()


def _document_modality_and_id(part: Mapping[str, object], default_id: str) -> tuple[str | None, str]:
    src: Final = as_str_mapping(part.get("source"))
    title: Final = str(part.get("title") or default_id)
    if src is None:
        return None, default_id
    media: Final = str(src.get("media_type") or "").lower()
    if media == "application/pdf":
        return "pdf", title
    if media.startswith(("audio/", "video/")):
        return media.split("/", 1)[0], title
    if media and not media.startswith("text/"):
        return media, title
    return None, default_id


def _part_modality_and_id(part: Mapping[str, object], default_id: str) -> tuple[str | None, str]:
    ptype: Final = str(part.get("type") or "").strip().lower()
    if ptype in _DISALLOWED_PART_TYPES:
        return ptype.replace("input_", "").replace("_url", ""), default_id
    if ptype in {"file", "input_file"}:
        file_obj: Final = as_str_mapping(part.get("file")) or part
        fname: Final = str(file_obj.get("filename") or file_obj.get("file_name") or default_id)
        fdata: Final = str(file_obj.get("file_data") or file_obj.get("data") or "")
        mime: Final = str(file_obj.get("mime_type") or file_obj.get("media_type") or "").lower()
        if fdata.startswith("data:audio/"):
            return "audio", fname
        if fdata.startswith("data:video/"):
            return "video", fname
        if mime.startswith(("audio/", "video/")):
            return mime.split("/", 1)[0], fname
        if (
            fdata.startswith("data:application/pdf;base64,")
            or mime == "application/pdf"
            or fname.lower().endswith(".pdf")
        ):
            return "pdf", fname
        if mime:
            return mime, fname
        return "binary_file", fname
    if ptype == "document":
        return _document_modality_and_id(part, default_id)
    return None, default_id


def _is_unadmitted_file_mime(mime: str, admitted: frozenset[str]) -> bool:
    if not mime or mime == "application/pdf":
        return False
    if mime.startswith(("text/", "image/")):
        return False
    return mime not in admitted


def _scan_container_parts_for_modality(
    parts: Sequence[object],
    prefix: str,
    admitted: frozenset[str],
    policy_version: str,
) -> None:
    for idx, raw_part in enumerate(parts):
        part_map = as_str_mapping(raw_part)
        if part_map is None:
            continue
        att_id = f"{prefix}[{idx}]"
        modality, resolved_id = _part_modality_and_id(part_map, att_id)
        if modality is not None and modality not in admitted:
            raise_guardrail_blocked(
                UnsupportedModalityFailure(modality=modality, attachment_id=resolved_id, policy_version=policy_version)
            )


def enforce_multimodal_admission(
    data: Mapping[str, object],
    config: LocalPresidioConfig,
    *,
    policy_version: str,
) -> None:
    admitted: Final = frozenset(m.lower() for m in config.admitted_modalities)
    for list_key in ("messages", "input"):
        raw_items = as_object_list(data.get(list_key))
        if raw_items is None:
            continue
        for idx, item in enumerate(raw_items):
            item_map = as_str_mapping(item)
            if item_map is None:
                continue
            item_type = str(item_map.get("type") or "").lower()
            if item_type in _DISALLOWED_PART_TYPES:
                mod = item_type.replace("input_", "").replace("_url", "")
                if mod not in admitted:
                    raise_guardrail_blocked(
                        UnsupportedModalityFailure(
                            modality=mod, attachment_id=f"{list_key}[{idx}]", policy_version=policy_version
                        )
                    )
            if item_type in {"input_file", "file", "document"}:
                _scan_container_parts_for_modality((item_map,), f"{list_key}[{idx}]", admitted, policy_version)
            content = as_object_list(item_map.get("content"))
            if content is not None:
                _scan_container_parts_for_modality(content, f"{list_key}[{idx}].content", admitted, policy_version)
    raw_files: Final = as_object_list(data.get("files"))
    if raw_files is not None:
        for idx, entry in enumerate(raw_files):
            e_map = as_str_mapping(entry)
            if e_map is None:
                continue
            mime = str(e_map.get("mime_type") or e_map.get("media_type") or "").lower()
            fname = str(e_map.get("filename") or f"files[{idx}]")
            if _is_unadmitted_file_mime(mime, admitted):
                raise_guardrail_blocked(
                    UnsupportedModalityFailure(modality=mime, attachment_id=fname, policy_version=policy_version)
                )


def _decode_pdf_base64(raw_data: str, attachment_id: str, max_bytes: int, policy_version: str) -> bytes:
    trimmed: Final = raw_data.strip()
    b64_payload: Final = trimmed.split("base64,", 1)[1] if ";base64," in trimmed else trimmed
    try:
        decoded: Final = base64.b64decode(b64_payload.encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "corrupted_pdf",
                "Invalid base64 PDF attachment payload",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
        _ = exc
    if (
        len(decoded) > max_bytes
        or not decoded[:1024].lstrip().startswith(_PDF_MAGIC)
        or b"%%EOF" not in decoded[-2048:]
    ):
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "corrupted_pdf",
                "Malformed or oversized PDF attachment",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
    if _ENCRYPT_RE.search(decoded):
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "encrypted_pdf",
                "Encrypted PDF attachments are not permitted",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
    if _DANGEROUS_PDF_RE.search(decoded):
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "pdf_embedded_attachment_blocked",
                "PDF contains prohibited embedded files, JavaScript, or launch actions",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
    return decoded


def _safe_inflate(stream_bytes: bytes, attachment_id: str, policy_version: str) -> bytes:
    decomp: Final = zlib.decompressobj()
    try:
        out: Final = decomp.decompress(stream_bytes, _MAX_INFLATE_BYTES + 1)
    except zlib.error:
        return stream_bytes
    if len(out) > _MAX_INFLATE_BYTES:
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "corrupted_pdf",
                "PDF compressed stream exceeded inflation safety cap",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
    return out


def _unescape_pdf_literal(raw: bytes) -> str:
    cleaned: Final = (
        raw.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b"\\(", b"(")
        .replace(b"\\)", b")")
        .replace(b"\\\\", b"\\")
    )
    if cleaned.startswith(b"\xfe\xff"):
        return cleaned[2:].decode("utf-16-be", errors="replace")
    return cleaned.decode("utf-8", errors="replace")


def _decode_pdf_hex(raw: bytes) -> str:
    compact: Final = re.sub(rb"\s+", b"", raw)
    compact_padded: Final = compact + b"0" if len(compact) % 2 else compact
    try:
        data: Final = bytes.fromhex(compact_padded.decode("ascii"))
    except ValueError:
        return ""
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _extract_pdf_text_from_stream(stream_bytes: bytes) -> str:
    pieces: Final[list[str]] = []  # mutable-ok: collects decoded text operators from PDF stream
    for match in _TEXT_ARRAY_RE.finditer(stream_bytes):
        inner = match.group(1)
        for lit_m in _TEXT_LIT_RE.finditer(inner):
            lit = lit_m.group(1)
            hex_b = lit_m.group(2)
            if lit is not None:
                pieces.append(_unescape_pdf_literal(lit))
            elif hex_b is not None:
                pieces.append(_decode_pdf_hex(hex_b))
    without_arrays: Final = _TEXT_ARRAY_RE.sub(b" ", stream_bytes)
    for op_m in _TEXT_SHOW_OP_RE.finditer(without_arrays):
        tok = op_m.group(1)
        if tok.startswith(b"(") and tok.endswith(b")"):
            pieces.append(_unescape_pdf_literal(tok[1:-1]))
        elif tok.startswith(b"<") and tok.endswith(b">"):
            pieces.append(_decode_pdf_hex(tok[1:-1]))
    return " ".join(part.strip() for part in pieces if part.strip())


def _image_bytes_from_xobject(
    dict_bytes: bytes,
    stream_data: bytes,
    attachment_id: str,
    policy_version: str,
) -> bytes | None:
    if b"/DCTDecode" in dict_bytes:
        try:
            with Image.open(io.BytesIO(stream_data)) as img:
                dct_out: Final = io.BytesIO()
                img.convert("RGB").save(dct_out, format="PNG")
                return dct_out.getvalue()
        except (OSError, ValueError):
            return None
    raw_pixels: Final = (
        _safe_inflate(stream_data, attachment_id, policy_version) if b"/FlateDecode" in dict_bytes else stream_data
    )
    w_m: Final = _INT_FIELD_RE_MAP["Width"].search(dict_bytes)
    h_m: Final = _INT_FIELD_RE_MAP["Height"].search(dict_bytes)
    if w_m is None or h_m is None:
        return None
    width: Final = int(w_m.group(1))
    height: Final = int(h_m.group(1))
    if not (0 < width <= 10000 and 0 < height <= 10000):
        return None
    mode: Final = "L" if b"/DeviceGray" in dict_bytes else "RGB"
    expected_len: Final = width * height * (1 if mode == "L" else 3)
    if len(raw_pixels) < expected_len:
        return None
    try:
        pixel_img: Final = Image.frombytes(mode, (width, height), raw_pixels[:expected_len])
        out: Final = io.BytesIO()
        pixel_img.convert("RGB").save(out, format="PNG")
        return out.getvalue()
    except (OSError, ValueError):
        return None


def _extract_metadata_leak_strings(raw_pdf: bytes) -> tuple[str, ...]:
    vals: Final[list[str]] = []  # mutable-ok: captures Info/XMP strings so reconstruction can verify zero leak
    for m in re.finditer(rb"/(?:Author|Title|Subject|Keywords|Creator|Producer)\s*\(((?:\\.|[^\\)])+)\)", raw_pdf):
        text = _unescape_pdf_literal(m.group(1)).strip()
        if len(text) >= 3:
            vals.append(text)
    return tuple(dict.fromkeys(vals))


def _scan_raw_pdf_objects(
    raw_pdf: bytes,
) -> tuple[tuple[tuple[int, bytes], ...], Mapping[int, tuple[bytes, bytes]], tuple[str, ...]]:
    page_objs: Final[list[tuple[int, bytes]]] = []  # mutable-ok: collects parsed PDF /Page objects
    obj_streams: Final[dict[int, tuple[bytes, bytes]]] = {}  # mutable-ok: maps PDF object id -> (dict, stream)
    annot_texts: Final[list[str]] = []  # mutable-ok: collects annotation & form field strings

    for obj_m in _OBJ_RE.finditer(raw_pdf):
        obj_id = int(obj_m.group(1))
        body = obj_m.group(2)
        st_m = _STREAM_RE.search(body)
        if st_m:
            obj_streams[obj_id] = (st_m.group(1), st_m.group(2))
        if _PAGE_REF_RE.search(body):
            page_objs.append((obj_id, body))
        if b"/Annot" in body or b"/FT" in body:
            for a_m in _ANNOT_TEXT_RE.finditer(body):
                decoded_annot = _unescape_pdf_literal(a_m.group(1)).strip()
                if decoded_annot:
                    annot_texts.append(decoded_annot)
    return tuple(page_objs), obj_streams, tuple(annot_texts)


def _extract_single_page_data(
    raw_pdf: bytes,
    p_idx: int,
    page_body: bytes,
    *,
    obj_streams: Mapping[int, tuple[bytes, bytes]],
    global_images: Mapping[int, bytes],
    annot_texts: Sequence[str],
    attachment_id: str,
    policy_version: str,
    renderer: PdfRendererProtocol | None,
) -> PdfPageData:
    c_refs: Final[list[int]] = []  # mutable-ok: content stream object ids for this page
    for c_m in _CONTENTS_REF_RE.finditer(page_body):
        if c_m.group(1):
            c_refs.append(int(c_m.group(1)))
        elif c_m.group(2):
            c_refs.extend(int(inner_m.group(1)) for inner_m in _REF_ID_RE.finditer(c_m.group(2)))
    text_parts: Final[list[str]] = []  # mutable-ok: collects structural text fragments
    for cid in c_refs:
        entry = obj_streams.get(cid)
        if entry is None:
            continue
        dict_b, st_b = entry
        decoded_st = _safe_inflate(st_b, attachment_id, policy_version) if b"/FlateDecode" in dict_b else st_b
        extracted = _extract_pdf_text_from_stream(decoded_st)
        if extracted:
            text_parts.append(extracted)
    if p_idx == 1 and annot_texts:
        text_parts.extend(annot_texts)

    ref_imgs: Final[tuple[bytes, ...]] = tuple(
        global_images[int(ref_m.group(1))]
        for ref_m in _REF_ID_RE.finditer(page_body)
        if int(ref_m.group(1)) in global_images
    )
    rendered: Final = renderer(raw_pdf, p_idx - 1) if (renderer is not None and not ref_imgs) else None
    final_imgs: Final[tuple[bytes, ...]] = (rendered,) if rendered else ref_imgs
    return PdfPageData(
        page_number=p_idx,
        structural_text="\n".join(text_parts).strip(),
        image_bytes_list=final_imgs,
    )


def _parse_pdf_pages(
    raw_pdf: bytes,
    attachment_id: str,
    config: LocalPresidioConfig,
    *,
    policy_version: str,
    renderer: PdfRendererProtocol | None,
) -> tuple[PdfPageData, ...]:
    page_objs, obj_streams, annot_texts = _scan_raw_pdf_objects(raw_pdf)
    if not page_objs:
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "corrupted_pdf",
                "PDF contains no valid page objects",
                attachment_id=attachment_id,
                policy_version=policy_version,
            )
        )
    if len(page_objs) > config.pdf_max_pages:
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "pdf_page_limit_exceeded",
                f"PDF page count {len(page_objs)} exceeds limit {config.pdf_max_pages}",
                attachment_id=attachment_id,
                page=len(page_objs),
                policy_version=policy_version,
            )
        )

    global_images: Final[dict[int, bytes]] = {}  # mutable-ok: maps image XObject id -> PNG bytes
    for obj_id, (dict_b, raw_st) in obj_streams.items():
        if _XOBJECT_IMAGE_RE.search(dict_b):
            png = _image_bytes_from_xobject(dict_b, raw_st, attachment_id, policy_version)
            if png is not None:
                global_images[obj_id] = png

    return tuple(
        _extract_single_page_data(
            raw_pdf,
            p_idx,
            page_body,
            obj_streams=obj_streams,
            global_images=global_images,
            annot_texts=annot_texts,
            attachment_id=attachment_id,
            policy_version=policy_version,
            renderer=renderer,
        )
        for p_idx, (_, page_body) in enumerate(page_objs, start=1)
    )


def _iter_pdf_carriers(data: dict[str, object]) -> list[tuple[str, dict[str, object], str]]:  # mutable-ok: carrier list
    carriers: Final[list[tuple[str, dict[str, object], str]]] = []  # mutable-ok: collects mutable PDF carrier blocks
    for list_key in ("messages", "input"):
        raw_items = as_object_list(data.get(list_key))
        if raw_items is None:
            continue
        for idx, item in enumerate(raw_items):
            if not is_str_keyed_dict(item):
                continue
            itype = str(item.get("type") or "").lower()
            if itype in {"file", "input_file", "document"}:
                carriers.append((itype, item, f"{list_key}[{idx}]"))
                continue
            content = as_object_list(item.get("content"))
            if content is None:
                continue
            for blk_idx, blk in enumerate(content):
                if not is_str_keyed_dict(blk):
                    continue
                btype = str(blk.get("type") or "").lower()
                if btype in {"file", "input_file"}:
                    carriers.append((btype, blk, f"{list_key}[{idx}].content[{blk_idx}]"))
                elif btype == "document":
                    src = as_str_mapping(blk.get("source"))
                    if src is not None and str(src.get("media_type") or "").lower() == "application/pdf":
                        carriers.append(("document", blk, f"{list_key}[{idx}].content[{blk_idx}]"))
    return carriers


def _extract_document_carrier_info(
    carrier_dict: dict[str, object],  # mutable-ok: holds carrier reference
    default_id: str,
) -> tuple[dict[str, object], str, str, str] | None:  # mutable-ok: carrier return tuple
    src: Final = carrier_dict.get("source")
    if not is_str_keyed_dict(src):
        return None
    raw_data: Final = src.get("data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None
    title: Final = str(carrier_dict.get("title") or "")
    return carrier_dict, "title", title or default_id, raw_data


def _extract_carrier_info(
    carrier_kind: str,
    carrier_dict: dict[str, object],  # mutable-ok: mutates carrier filename/source
    default_id: str,
) -> tuple[dict[str, object], str, str, str] | None:  # mutable-ok: returns mutable payload holder dict
    if carrier_kind == "document":
        return _extract_document_carrier_info(carrier_dict, default_id)
    nested: Final = carrier_dict.get("file")
    holder: Final[dict[str, object]] = (  # mutable-ok: payload holder
        nested if is_str_keyed_dict(nested) else carrier_dict
    )
    raw_data: Final = holder.get("file_data") or holder.get("data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None
    fname_key: Final = "filename" if "filename" in holder else ("file_name" if "file_name" in holder else "filename")
    fname: Final = str(holder.get(fname_key) or "")
    mime: Final = str(holder.get("mime_type") or holder.get("media_type") or "").lower()
    is_pdf: Final = (
        raw_data.lstrip().startswith("data:application/pdf;base64,")
        or mime == "application/pdf"
        or fname.lower().endswith(".pdf")
    )
    if not is_pdf:
        return None
    return holder, fname_key, fname or default_id, raw_data


async def prepare_pdf_jobs(
    data: dict[str, object],  # mutable-ok: carrier dicts edited in place during reconstruction
    config: LocalPresidioConfig,
    ocr_manager: OcrManager,
    *,
    policy_version: str,
    renderer: PdfRendererProtocol | None = None,
) -> tuple[tuple[PdfAttachmentJob, ...], tuple[TextSegment, ...]]:
    carriers: Final = _iter_pdf_carriers(data)
    if not carriers:
        return (), ()

    jobs: Final[list[PdfAttachmentJob]] = []  # mutable-ok: collects prepared PDF jobs
    all_segments: Final[list[TextSegment]] = []  # mutable-ok: collects inspectable PDF text segments
    for carrier_kind, carrier_dict, default_id in carriers:
        info = _extract_carrier_info(carrier_kind, carrier_dict, default_id)
        if info is None:
            continue
        holder, fname_key, att_id, raw_b64 = info
        raw_bytes = _decode_pdf_base64(raw_b64, att_id, config.pdf_max_bytes, policy_version)
        meta_leaks = _extract_metadata_leak_strings(raw_bytes)
        pages = _parse_pdf_pages(
            raw_bytes,
            att_id,
            config,
            policy_version=policy_version,
            renderer=renderer,
        )
        raw_fname = str(holder.get(fname_key) or "")
        fname_seg: TextSegment | None = None
        if raw_fname:
            fname_seg = TextSegment(
                role="user",
                text=raw_fname,
                setter=None,
                analyze=True,
                lang=detect_language(raw_fname),
                field_path=f"{default_id}.{fname_key}",
            )
            all_segments.append(fname_seg)

        for page in pages:
            if page.structural_text:
                p_seg = TextSegment(
                    role="user",
                    text=page.structural_text,
                    setter=None,
                    analyze=True,
                    lang=detect_language(page.structural_text),
                    field_path=f"{default_id}.page[{page.page_number}].structural",
                )
                page.structural_segment = p_seg
                all_segments.append(p_seg)

            if page.image_bytes_list:
                page_ocr_char_count = 0
                for img_idx, img_bytes in enumerate(page.image_bytes_list):
                    lines: tuple[OcrLine, ...] = (await asyncio.to_thread(ocr_manager.ocr_lines_for, img_bytes)) or ()
                    if not lines and not page.structural_text:
                        raise_guardrail_blocked(
                            PdfInspectionFailure(
                                "pdf_ocr_incomplete",
                                f"Page {page.page_number} image OCR returned no text",
                                attachment_id=att_id,
                                page=page.page_number,
                                policy_version=policy_version,
                            )
                        )
                    img_segs: list[TextSegment] = []  # mutable-ok: OCR line segments
                    for line_idx, line in enumerate(lines):
                        page_ocr_char_count += len(re.sub(r"\s+", "", line.text))
                        o_seg = TextSegment(
                            role="user",
                            text=line.text,
                            setter=None,
                            analyze=True,
                            lang=detect_language(line.text),
                            field_path=f"{default_id}.page[{page.page_number}].img[{img_idx}].line[{line_idx}]",
                        )
                        img_segs.append(o_seg)
                        all_segments.append(o_seg)
                    page.ocr_segments.append((img_bytes, lines, img_segs))

                if not page.structural_text and page_ocr_char_count < config.pdf_min_ocr_chars:
                    raise_guardrail_blocked(
                        PdfInspectionFailure(
                            "pdf_ocr_incomplete",
                            f"Page {page.page_number} OCR extracted {page_ocr_char_count} chars below threshold {config.pdf_min_ocr_chars}",
                            attachment_id=att_id,
                            page=page.page_number,
                            policy_version=policy_version,
                        )
                    )

        jobs.append(
            PdfAttachmentJob(
                carrier_kind=carrier_kind,
                carrier_dict=carrier_dict,
                payload_holder=holder,
                filename_key=fname_key,
                raw_filename=raw_fname,
                filename_segment=fname_seg,
                attachment_id=att_id,
                raw_bytes=raw_bytes,
                page_count=len(pages),
                pages=pages,
                original_metadata_values=meta_leaks,
            )
        )
    return tuple(jobs), tuple(all_segments)


def _encode_flattened_jpeg_pdf(page_images: Sequence[Image.Image]) -> bytes:
    jpeg_pages: Final[list[tuple[int, int, bytes]]] = []  # mutable-ok: collects (w, h, jpeg_bytes) per page
    for img in page_images:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        jpeg_pages.append((rgb.width, rgb.height, buf.getvalue()))

    objects: Final[list[bytes]] = []  # mutable-ok: accumulates PDF indirect objects
    page_obj_ids: Final[list[int]] = []  # mutable-ok: tracks /Page object numbers
    next_id = 3  # rebind-ok: 1=Catalog, 2=Pages
    for width, height, jpg in jpeg_pages:
        page_id = next_id
        img_id = next_id + 1
        content_id = next_id + 2
        next_id += 3
        page_obj_ids.append(page_id)
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /XObject << /Im0 {img_id} 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        img_obj = (
            (
                f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n"
            ).encode("ascii")
            + jpg
            + b"\nendstream"
        )
        content_stream = f"q {width} 0 0 {height} 0 0 cm /Im0 Do Q".encode("ascii")
        content_obj = f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii") + content_stream + b"\nendstream"
        objects.extend((page_dict, img_obj, content_obj))

    kids_str: Final = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    header_objs: Final = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>".encode("ascii"),
        *objects,
    )

    out: Final = bytearray(b"%PDF-1.4\n")
    offsets: Final[list[int]] = [0]  # mutable-ok: byte offsets for xref table
    for obj_num, body in enumerate(header_objs, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos: Final = len(out)
    out.extend(f"xref\n0 {len(header_objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(header_objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _check_residual_text(
    text: str,
    anonymizer: ConversationAnonymizer,
    extra_forbidden: Sequence[str],
    *,
    attachment_id: str,
    page_num: int,
    policy_version: str,
) -> None:
    if find_execution_secrets(text):
        raise_guardrail_blocked(
            PdfInspectionFailure(
                "pdf_residual_detected",
                "Residual L4 execution secret detected in reconstructed PDF output",
                attachment_id=attachment_id,
                page=page_num,
                policy_version=policy_version,
            )
        )
    for orig in anonymizer.entity_map:
        if orig and orig in text:
            raise_guardrail_blocked(
                PdfInspectionFailure(
                    "pdf_residual_detected",
                    "Residual sensitive text detected in reconstructed PDF output",
                    attachment_id=attachment_id,
                    page=page_num,
                    policy_version=policy_version,
                )
            )
    for secret_meta in extra_forbidden:
        if secret_meta and secret_meta in text:
            raise_guardrail_blocked(
                PdfInspectionFailure(
                    "pdf_residual_detected",
                    "Residual PDF metadata detected in reconstructed PDF output",
                    attachment_id=attachment_id,
                    page=page_num,
                    policy_version=policy_version,
                )
            )


def _render_sanitized_page_bitmap(
    structural_text: str,
    redacted_images: Sequence[bytes],
    custom_font: str = "",
) -> Image.Image:
    width: Final = 1000
    parsed_imgs: Final[list[Image.Image]] = []  # mutable-ok: holds decoded PNG page images
    total_img_h = 0  # rebind-ok: sums embedded image heights
    for raw_png in redacted_images:
        with Image.open(io.BytesIO(raw_png)) as im:
            rgb = im.convert("RGB")
            parsed_imgs.append(rgb.copy())
            total_img_h += rgb.height + 20

    text_lines: Final = [line for line in structural_text.splitlines() if line.strip()] if structural_text else []
    text_h: Final = max(120, len(text_lines) * 28 + 60) if text_lines else 0
    total_h: Final = max(400, total_img_h + text_h + 40)
    canvas: Final = Image.new("RGB", (width, total_h), color=(255, 255, 255))
    draw: Final = ImageDraw.Draw(canvas)
    font: Final = ImageFont.truetype(custom_font, 18) if custom_font else ImageFont.load_default()
    y = 20  # rebind-ok: vertical layout cursor
    for line in text_lines:
        draw.text((24, y), line[:140], fill=(0, 0, 0), font=font)
        y += 28
    for im in parsed_imgs:
        canvas.paste(im, (20, y))
        y += im.height + 20
    return canvas


def _process_page_ocr_segments(
    page: PdfPageData,
    job: PdfAttachmentJob,
    anonymizer: ConversationAnonymizer,
    config: LocalPresidioConfig,
    *,
    mode: str,
    policy_version: str,
) -> tuple[tuple[str, ...], tuple[bytes, ...]]:
    ocr_texts: Final[list[str]] = []  # mutable-ok: mode A OCR text lines
    redacted_pngs: Final[list[bytes]] = []  # mutable-ok: mode B redacted image PNGs
    for img_bytes, lines, segs in page.ocr_segments:
        line_edits: list[tuple[OcrLine, tuple[ReplacementEdit, ...]]] = []  # mutable-ok: per-image line edits
        for line, seg in zip(lines, segs, strict=False):
            clean_line = anonymizer.replace(seg.text, seg.spans)
            _check_residual_text(
                clean_line,
                anonymizer,
                job.original_metadata_values,
                attachment_id=job.attachment_id,
                page_num=page.page_number,
                policy_version=policy_version,
            )
            ocr_texts.append(clean_line)
            reps = anonymizer.find_replacements(seg.text, seg.spans)
            if reps:
                line_edits.append((line, reps))
        if mode == "flattened_pdf":
            if line_edits:
                painted = redact_image_bytes(img_bytes, line_edits, config.image_font)
                if painted is None:
                    raise_guardrail_blocked(
                        PdfInspectionFailure(
                            "pdf_ocr_incomplete",
                            f"Failed to paint redacted image on page {page.page_number}",
                            attachment_id=job.attachment_id,
                            page=page.page_number,
                            policy_version=policy_version,
                        )
                    )
                redacted_pngs.append(painted)
            else:
                redacted_pngs.append(img_bytes)
    return tuple(ocr_texts), tuple(redacted_pngs)


def _write_sanitized_pdf_payload(
    job: PdfAttachmentJob,
    clean_filename: str,
    page_blocks: Sequence[str],
    flattened_canvases: Sequence[Image.Image],
    anonymizer: ConversationAnonymizer,
    *,
    mode: str,
    policy_version: str,
) -> None:
    if mode == "flattened_pdf":
        new_pdf: Final = _encode_flattened_jpeg_pdf(flattened_canvases)
        raw_ascii_probe: Final = new_pdf.decode("latin-1", errors="ignore")
        _check_residual_text(
            raw_ascii_probe,
            anonymizer,
            job.original_metadata_values,
            attachment_id=job.attachment_id,
            page_num=1,
            policy_version=policy_version,
        )
        b64_str: Final = base64.b64encode(new_pdf).decode("ascii")
        encoded: Final = f"data:application/pdf;base64,{b64_str}"
        if job.carrier_kind == "document":
            job.carrier_dict["title"] = clean_filename  # rebind-ok: replaces carrier title with sanitized filename
            job.carrier_dict["source"] = {  # rebind-ok: replaces document PDF bytes with flattened PDF
                "type": "base64",
                "media_type": "application/pdf",
                "data": b64_str,
            }
            return
        job.payload_holder[job.filename_key] = clean_filename  # rebind-ok: sanitizes attachment filename in place
        if "file_data" in job.payload_holder or job.carrier_kind in {"file", "input_file"}:
            job.payload_holder["file_data"] = encoded  # rebind-ok: replaces file_data with flattened PDF
        else:
            job.payload_holder["data"] = encoded  # rebind-ok: replaces data with flattened PDF
        return

    rendered_doc: Final = f"[Document: {clean_filename}]\n" + "\n\n".join(page_blocks)
    job.carrier_dict.clear()
    job.carrier_dict["type"] = "input_text" if job.carrier_kind == "input_file" else "text"  # rebind-ok: text carrier
    job.carrier_dict["text"] = rendered_doc  # rebind-ok: stores sanitized Mode A document text


async def _finalize_single_pdf_job(
    job: PdfAttachmentJob,
    anonymizer: ConversationAnonymizer,
    config: LocalPresidioConfig,
    ocr_manager: OcrManager,
    *,
    mode: str,
    policy_version: str,
) -> None:
    clean_filename: Final = (
        anonymizer.replace(job.filename_segment.text, job.filename_segment.spans)
        if job.filename_segment is not None
        else job.raw_filename
    )
    if job.filename_segment is not None:
        _check_residual_text(
            clean_filename,
            anonymizer,
            (),
            attachment_id=job.attachment_id,
            page_num=0,
            policy_version=policy_version,
        )

    page_blocks: Final[list[str]] = []  # mutable-ok: mode A structured text pages
    flattened_canvases: Final[list[Image.Image]] = []  # mutable-ok: mode B rendered bitmaps
    for page in job.pages:
        clean_struct = (
            anonymizer.replace(page.structural_segment.text, page.structural_segment.spans)
            if page.structural_segment is not None
            else ""
        )
        if clean_struct:
            _check_residual_text(
                clean_struct,
                anonymizer,
                job.original_metadata_values,
                attachment_id=job.attachment_id,
                page_num=page.page_number,
                policy_version=policy_version,
            )
        ocr_texts, redacted_pngs = _process_page_ocr_segments(
            page,
            job,
            anonymizer,
            config,
            mode=mode,
            policy_version=policy_version,
        )
        if mode == "flattened_pdf":
            bitmap = _render_sanitized_page_bitmap(clean_struct, redacted_pngs, config.image_font)
            rescan_buf = io.BytesIO()
            bitmap.save(rescan_buf, format="PNG")
            rescan_lines: tuple[OcrLine, ...] = (
                await asyncio.to_thread(ocr_manager.ocr_lines_for, rescan_buf.getvalue())
            ) or ()
            for rline in rescan_lines:
                _check_residual_text(
                    rline.text,
                    anonymizer,
                    job.original_metadata_values,
                    attachment_id=job.attachment_id,
                    page_num=page.page_number,
                    policy_version=policy_version,
                )
            flattened_canvases.append(bitmap)
        else:
            combined_page = "\n".join(part for part in (clean_struct, *ocr_texts) if part).strip()
            page_blocks.append(f"[Page {page.page_number}]\n{combined_page}")

    _write_sanitized_pdf_payload(
        job,
        clean_filename,
        page_blocks,
        flattened_canvases,
        anonymizer,
        mode=mode,
        policy_version=policy_version,
    )


async def finalize_pdf_jobs(
    jobs: Sequence[PdfAttachmentJob],
    anonymizer: ConversationAnonymizer,
    config: LocalPresidioConfig,
    ocr_manager: OcrManager,
    *,
    policy_version: str,
) -> tuple[frozenset[int], tuple[str, ...]]:
    sanitized_carrier_ids: Final[set[int]] = set()  # mutable-ok: marks flattened PDFs exempt from non-text block
    audit_paths: Final[list[str]] = []  # mutable-ok: collects processed attachment paths
    mode: Final = config.pdf_output_mode
    for job in jobs:
        await _finalize_single_pdf_job(
            job,
            anonymizer,
            config,
            ocr_manager,
            mode=mode,
            policy_version=policy_version,
        )
        sanitized_carrier_ids.add(id(job.carrier_dict))
        audit_paths.append(job.attachment_id)
    return frozenset(sanitized_carrier_ids), tuple(audit_paths)

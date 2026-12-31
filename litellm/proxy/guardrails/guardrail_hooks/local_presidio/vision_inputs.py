"""Keep visual carriers separate from text analysis until all pages have been verified."""

from __future__ import annotations

import base64
import time
from collections.abc import Iterator, Mapping, MutableSequence
from dataclasses import dataclass
from itertools import chain
from typing import Final

from fastapi import HTTPException

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

from .analysis_cache import AnalysisCache
from .attachment_vision import Page, PageBatch, check_target, image_url, prepare_pages, render_pages, restrict_external
from .config import LocalPresidioConfig
from .models import ReplacementEdit, SpanTuple, TextSegment
from .page_renderer import render_pdf
from .recipient_policy import RequestPrivacyConstraints
from .recognizers import PiiDetector, RegexFallbackAnalyzer, detect_language
from .surrogates import ConversationAnonymizer
from .tiered_policy import (
    EffectiveRequestPolicy,
    PolicyAction,
    apply_segment_with_policy,
    detect_custom_category_spans,
    resolve_effective_action,
)

_MEDIA: Final = frozenset({"file", "input_file", "document", "image", "image_url", "input_image"})


@dataclass(frozen=True, slots=True, repr=False)
class Carrier:
    parts: MutableSequence[object]  # mutable-ok: replace one original block with the ordered page copies
    part: dict[str, object]  # mutable-ok: identity within the input list
    path: str
    protocol: str

    def decode(self, cfg: LocalPresidioConfig) -> tuple[tuple[bytes, str], ...]:
        holder: Final = as_str_mapping(self.part.get("file")) or as_str_mapping(self.part.get("source")) or self.part
        name: Final = str(holder.get("filename") or holder.get("file_name") or self.part.get("title") or "")
        image: Final = holder.get("image_url")
        url: Final = as_str_mapping(image)
        data: Final = (url.get("url") if url else image) or holder.get("file_data") or holder.get("data")
        if (
            not isinstance(data, str)
            or not data
            or any((len(name) > 255, holder.get("file_id"), holder.get("file_url")))
        ):
            raise HTTPException(422, "inline_attachment_required")
        header, sep, encoded = data.partition(",")
        if sep and not (header.startswith("data:") and header.endswith(";base64")):
            raise HTTPException(422, "invalid_attachment_type")
        if image and not sep:
            raise HTTPException(422, "inline_attachment_required")
        if len(data) > 2 * max(cfg.pdf_max_bytes, cfg.image_max_bytes):
            raise HTTPException(422, "invalid_attachment_size")
        raw: Final = base64.b64decode(encoded if sep else header, validate=True)
        if "image" not in cfg.admitted_modalities:
            raise HTTPException(422, "unsupported_modality")
        if raw.startswith(b"%PDF-"):
            if "pdf" not in cfg.admitted_modalities or len(raw) > cfg.pdf_max_bytes:
                raise HTTPException(422, "invalid_pdf")
            return tuple((png, name + "\n" + layer) for png, layer in render_pdf(raw, cfg.pdf_max_pages))
        if name.lower().endswith(".pdf") or len(raw) > cfg.image_max_bytes:
            raise HTTPException(422, "invalid_attachment")
        return ((raw, name),)

    def blocks(self, images: tuple[bytes, ...]) -> Iterator[Mapping[str, object]]:
        for index, png in enumerate(images, 1):
            if self.part["type"] in ("file", "document", "input_file"):
                yield {
                    "type": "input_text" if self.protocol == "responses" else "text",
                    "text": f"attachment [{index}/{len(images)}]",
                }
            if self.protocol == "anthropic":
                yield {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(png).decode("ascii"),
                    },
                }
            elif self.protocol == "responses":
                yield {"type": "input_image", "image_url": image_url(png)}
            else:
                yield {"type": "image_url", "image_url": {"url": image_url(png)}}


def _carriers(parts: object, path: str, protocol: str) -> Iterator[Carrier]:
    items: Final = as_object_list(parts)
    if not isinstance(items, MutableSequence):
        return
    for index, part in enumerate(items):
        if not is_str_keyed_dict(part):
            continue
        here = f"{path}[{index}]"
        kind = str(part.get("type", ""))
        if kind in _MEDIA:
            if kind == "document" and (as_str_mapping(part.get("source")) or {}).get("type") == "text":
                continue
            yield Carrier(items, part, here, "anthropic" if kind in ("image", "document") else protocol)
        else:
            if any(key in part for key in ("image_url", "file_data", "file_id", "file_url")):
                raise HTTPException(422, "invalid_attachment")
            yield from _carriers(part.get("content"), here + ".content", protocol)


@dataclass(frozen=True, slots=True, repr=False)
class Job:
    carrier: Carrier
    pages: tuple[Page, ...]
    segments: tuple[TextSegment, ...]

    def plan(
        self, anonymizer: ConversationAnonymizer, policy: EffectiveRequestPolicy
    ) -> tuple[tuple[ReplacementEdit, ...], ...]:
        def edits(seg: TextSegment) -> tuple[ReplacementEdit, ...]:
            if policy.enabled:
                planned: Final[list[ReplacementEdit]] = []  # mutable-ok: collect tiered policy decisions
                apply_segment_with_policy(seg, anonymizer=anonymizer, policy=policy, edits=planned)
                return tuple(planned)
            replacements: Final = anonymizer.find_replacements(seg.text, seg.spans)
            if any(not any(x <= a and y >= b for x, y, _ in replacements) for a, b, _, _ in seg.spans):
                raise HTTPException(422, "unresolved_attachment_value")
            return replacements

        return tuple(map(edits, self.segments))


def finalize(
    jobs: tuple[Job, ...], anon: ConversationAnonymizer, policy: EffectiveRequestPolicy, font: str
) -> Mapping[str, tuple[ReplacementEdit, ...]]:
    # Assign aliases serially in source order before starting any pixel workers.
    pages: Final = tuple(chain.from_iterable(job.pages for job in jobs))
    edits: Final = tuple(chain.from_iterable(job.plan(anon, policy) for job in jobs))
    verified: Final = iter(render_pages(pages, edits, font))
    for job in jobs:
        carrier = job.carrier
        index = next(i for i, item in enumerate(carrier.parts) if item is carrier.part)
        images = tuple(next(verified) for _ in job.pages)
        carrier.parts[index : index + 1] = tuple(carrier.blocks(images))
    segments: Final = chain.from_iterable(job.segments for job in jobs)
    return {seg.field_path: changes for seg, changes in zip(segments, edits, strict=True)}


def restoration(
    anon: ConversationAnonymizer, edits: Mapping[str, tuple[ReplacementEdit, ...]] | None, written: tuple[str, ...]
) -> Mapping[str, str]:
    if edits is None:
        return anon.restore_map()
    emitted: Final = frozenset(value for _, _, value in chain.from_iterable(edits.values()))
    visible: Final = "\x00".join(written)
    return {alias: original for alias, original in anon.restore_map().items() if alias in emitted or alias in visible}


def _select(
    data: Mapping[str, object], cfg: LocalPresidioConfig, policy: EffectiveRequestPolicy
) -> tuple[Carrier, ...]:
    if data.get("files") or data.get("input_file") or data.get("input_image"):
        raise HTTPException(422, "inline_attachment_required")
    candidates: Final = (
        *_carriers(data.get("messages"), "messages", "chat"),
        *_carriers(data.get("input"), "input", "responses"),
    )
    if not candidates:
        return ()
    if len(candidates) > 8:
        raise HTTPException(422, "attachment_limit")
    carriers: Final[list[Carrier]] = []  # mutable-ok: exclude dropped parts before any I/O
    for item in candidates:
        mode = cfg.doc_image_policy if item.part["type"] in ("file", "input_file", "document") else cfg.non_text_policy
        if mode == "block":
            raise HTTPException(422, "attachment_blocked")
        if mode == "drop":
            item.part.clear()
            item.part.update(type="input_text" if item.protocol == "responses" else "text", text="[removed]")
        elif mode != "pass" or policy.enabled or cfg.disallowed_entity_types:
            carriers.append(item)
    return tuple(carriers)


@dataclass(frozen=True, slots=True, repr=False)
class PreparedInputs:
    carriers: tuple[Carrier, ...]
    sizes: tuple[int, ...]
    batch: PageBatch

    def jobs(self) -> tuple[Job, ...]:
        pages: Final = iter(self.batch.classified)
        jobs: Final[list[Job]] = []  # mutable-ok: bind the verified page order to source locations
        for carrier, size in zip(self.carriers, self.sizes, strict=True):
            batch = tuple(next(pages) for _ in range(size))
            segments = tuple(
                TextSegment(
                    "user",
                    page.scan.text,
                    None,
                    True,
                    detect_language(page.scan.text),
                    page.spans,
                    field_path=f"{carrier.path}.page[{idx}]",
                )
                for idx, page in enumerate(batch)
            )
            jobs.append(Job(carrier, batch, segments))
        return tuple(jobs)


def prepare(
    data: Mapping[str, object],
    cfg: LocalPresidioConfig,
    policy: EffectiveRequestPolicy,
    constraints: RequestPrivacyConstraints,
    history: AnalysisCache | None,
) -> PreparedInputs | None:
    from .privacy import SEMANTIC_ENTITIES, vision_categories

    vision: Final = cfg.attachment_vision
    if not vision:
        return None
    deadline: Final = time.monotonic() + vision.request_deadline_seconds
    carriers: Final = _select(data, cfg, policy)
    if not carriers:
        return None
    check_target(data.get("model"))
    local: Final = PiiDetector(cfg, analyzer=RegexFallbackAnalyzer())
    kinds: Final = (
        *cfg.entities,
        *constraints.disallowed_entity_types,
        *(("STREET_ADDRESS",) if cfg.detect_address else ()),
    )
    categories: Final = vision_categories(kinds)
    reviewed: Final = SEMANTIC_ENTITIES.intersection(categories.values())

    def check(text: str) -> tuple[SpanTuple, ...]:
        _, spans, _ = local.detect_pii_spans(text, use_local_cache=False)
        extra: Final = detect_custom_category_spans(text, policy) if policy.enabled else ()
        for _, _, kind, _ in (*spans, *extra):
            if kind in constraints.disallowed_entity_types or (
                policy.enabled
                and resolve_effective_action(policy, category=kind, field_path="attachment", text_context=text)
                == PolicyAction.PAUSE
            ):
                raise HTTPException(403, "attachment_blocked")
        return tuple(span for span in spans if span[2] not in reviewed)

    try:
        groups: Final = tuple(c.decode(cfg) for c in carriers)
    except HTTPException:
        raise
    except (ImportError, ValueError, OSError, RuntimeError, OverflowError, IndexError, KeyError, TypeError):
        raise HTTPException(422, "invalid_attachment") from None
    batch: Final = prepare_pages(
        vision,
        tuple(chain.from_iterable(groups)),
        categories,
        check,
        restricted=restrict_external(cfg, constraints),
        deadline=deadline,
        history=history,
    )
    for carrier in carriers:
        kind = carrier.part["type"]
        carrier.part.clear()
        carrier.part["type"] = kind
    return PreparedInputs(carriers, tuple(map(len, groups)), batch)

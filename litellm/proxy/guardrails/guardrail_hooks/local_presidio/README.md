# Local Presidio with a remote CLUENER analyzer

Set `PII_REMOTE_ANALYZER_URL` to the trusted service root. The gateway appends `/analyze` and sends the bearer token from `PII_REMOTE_ANALYZER_API_KEY` or `PRESIDIO_API_KEY`. Keep the service on a protected network. The analyzer receives personal data to locate spans. Leave replacement notices and request body logging disabled.

```yaml
guardrails:
  - guardrail_name: local-pii
    litellm_params:
      guardrail: local_presidio
      mode: [pre_call, post_call]
      default_on: true
      pii_replace_enable: true
      show_replacements: false
      remote_analyzer_url: os.environ/PII_REMOTE_ANALYZER_URL
      remote_analyzer_timeout_seconds: 10
      remote_analyzer_deadline_seconds: 30
      remote_analyzer_chunk_chars: 1800
      remote_analyzer_concurrency: 2
      remote_analyzer_max_retries: 0
      remote_analyzer_fallback_to_local: false
      remote_analyzer_version: cluener-v2
      qwen_text_enabled: false
      qwen_text_min_chars: 1200
```

## Optional Qwen text analysis

Enable `qwen_text_enabled` only when the deployment may send unmasked text to the configured Qwen endpoint.
The text route uses the validated `attachment_vision` endpoint, model, key, and shared concurrency limit.
It requires a remote ONNX analyzer for ordinary fields. Authorizing image analysis alone leaves text routing off.
The environment settings are `PII_QWEN_TEXT_ENABLED` and `PII_QWEN_TEXT_MIN_CHARS`. Explicit YAML values take precedence.

The gateway selects Qwen for individual analysis fields at or above the threshold in Unicode characters,
or for shorter fields with birth date cues such as 生日, 出生于, or date of birth. It decides before packing dialogue.
Local-only, no-retention, and incompatible recipient policies keep the existing restricted path.
When text routing is enabled and `DATE_OF_BIRTH` is selected, a local rule also detects explicitly labeled
birth dates in Chinese and year-first numeric formats, even when the request cannot use Qwen.
Credentials and excluded content are hidden before the request. Qwen returns verbatim values for local alignment,
rule checks, and replacement. A timeout, truncated reply, or unaligned result fails the analysis.
Set `qwen_text_enabled` to false and reload the proxy to restore ONNX routing.

## Opt-in Chat Completions privacy log

OpenClaw and managed AskPepio requests keep assistant text free of privacy logs. Set `metadata.pii_show_replacements` to the boolean `true` for a client-only log. This preference is separate from the redaction switches and the legacy standalone `show_replacements` Markdown option. It grants no restoration rights.

When UI restoration is authorized and the current user input has reversible replacements, the response includes a top-level `privacy_notice`. For streaming, read it from the final `stop` chunk. Tool calls do not include the field.

```json
{"privacy_notice":{"replacements":[{"type":"EMAIL","original":"reader@example.org","surrogate":"alias@example.org"}]}}
```

The log respects `show_replacements_original` and `notice_max_items` (up to 20 entries). A positive `omitted` count indicates additional entries. Display the values as plain text. Discard the field before logging, persisting or resending the response. Older Chinese and English Markdown footers are removed from assistant history before detection.

The concurrency limit applies to each analyzer instance. Two proxy workers with one instance each can send four requests at once. The total time budget covers queueing, chunks and retries during remote detection. A timed out HTTP call keeps its slot until the transport finishes. Increase `remote_analyzer_version` when models or recognition rules change so cached results, including empty results, stay separate.

Authentication failures, redirects, invalid results and explicit `analysis_busy`, `analysis_incomplete` or `analysis_failed` responses stop the request even with local fallback enabled. Test this with synthetic data and verify the upstream model receives no request.

The standard proxy masks recognized credentials locally before remote detection. A credential discovered only after this step stops the call before the gateway saves a session mapping. Extracted PDF and OCR text with credentials also stops the call. Managed chat defaults to blocking credentials and treats a replacement request for a secret as irreversible masking.

Managed chat uses `ORGANIZATION` for organizations and `DATE_OF_BIRTH` for both birth date labels, including `DE_BIRTHDATE`. If the gateway sets an explicit `entities` list, include these three labels and `API_KEY`, `SECRET` and `OTP`. Omitting the list uses the configured defaults.

## Managed AskPepio spend logs

When full prompt storage is enabled, body-only redaction lets LiteLLM log the messages sent to the model and the reply before client-side restoration. Current and historical attachments can contain **unredacted data** in these logs. Mandatory policy checks, logging opt-outs, no-retention rules and storage size limits still apply. Original file archiving is configured separately with `LITELLM_ARCHIVE_UPLOADS`.

## Chat text sent to ONNX

By default the proxy analyzes user text, assistant replies from the request history, tool argument values, and tool results. An explicit `PII_ANALYZE_ROLES` setting still controls which roles the standard guardrail analyzes. Tool names, argument keys, call IDs, reasoning, system and developer prompts, and tool definitions stay out of remote recognition. User attachments follow the existing attachment policy.

For OpenClaw messages the proxy validates `metadata.openclaw_input` against each message before using its text ranges. An empty range list marks generated context. When a digest or offset is stale, wrapper detection handles that message. A digest checks alignment and does not authenticate the sender.

Local credential checks still cover the request. Managed chat also checks mandatory keywords, identifiers, and blocking rules locally, including under `scope=all`. Entities that only the remote model recognizes can go undetected in excluded fields. Use mandatory local rules for sensitive terms in generated instructions or schemas.

Within a retained session, the proxy reuses signed recognition results for unchanged text and tool values, including empty results. Changes to the surrounding runtime context or tool schema do not invalidate the text. Local checks and the current policy still apply on cache hits.

## Optional Qwen and RapidOCR attachment processing

Install the pinned [attachment dependencies](../../../management_endpoints/askpepio/requirements-attachments.txt) and a CJK TrueType font in each proxy worker image. The guardrail loads RapidOCR on the first protected page. Detection, classification and recognition each use two intra-op threads and one inter-op thread. Both entry points share a single OCR execution lock per worker. The text analyzer stays on its existing route.

Merge these fields into the guardrail's existing `litellm_params` only on deployments authorized to send **unredacted page pixels** to the Beijing endpoint. Keep prompt logging, spend-log payloads and payload tracing disabled. Set `PII_VISION_API_KEY` through the deployment secret manager. Omitting `attachment_vision` or setting `enabled` to `false` keeps the legacy attachment processor.

```yaml
non_text_policy: redact
doc_image_policy: redact
retain_business_payload_in_logs: false
attachment_vision:
  enabled: true
  model: qwen3.8-27b
  base_url: https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1
  api_key: os.environ/PII_VISION_API_KEY
  endpoint_scope: external
  allow_external_pages: true
  pdf_output: page_images
  concurrency: 2
  page_timeout_seconds: 30
  request_deadline_seconds: 90
  rapidocr:
    intra_op_num_threads: 2
    inter_op_num_threads: 1
    return_word_box: true
```

For an internal OpenAI-compatible deployment, use `endpoint_scope: internal`, `allow_external_pages: false`, a private service URL and dedicated credentials. Supported host forms include private IP addresses, localhost and names ending in `.internal` or `.svc.cluster.local`. Enforce private DNS and outbound firewall rules in the deployment. No automatic cloud fallback is performed. External processing is blocked under local-only or no-retention constraints. If recipient or region allowlists are configured they must also permit `qwen3.8-27b` and `cn-beijing` respectively.

Use an image-capable downstream deployment. The gateway accepts inline base64 images and PDFs, emits PNGs in page order with generic attachment labels and discards original filenames. Each Qwen call receives one normalized page and fixed classification instructions. The local preflight can miss secrets. Only enable this route when raw document processing is authorized. A page that cannot be read, aligned, rendered or verified blocks the request. The feature protects visible text. Faces, signatures, barcodes and generated binary responses require separate controls.

Run the synthetic regression suite with the attachment dependencies installed.

```sh
python -m pytest -q tests/unit/proxy/guardrails/guardrail_hooks/test_local_presidio_vision.py
```

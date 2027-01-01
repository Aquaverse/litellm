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

## Optional text LLM adapter

By default, detection uses the existing ONNX or local analyzer. To route eligible text to an approved
Chat Completions endpoint instead, add the following keys under `litellm_params` and reload the proxy.
This route does not require `attachment_vision` or a remote ONNX service.

```yaml
qwen_text_enabled: false
text_llm:
  enabled: true
  allow_external_text: true
  base_url: os.environ/PII_TEXT_BASE_URL
  api_key: os.environ/PII_TEXT_API_KEY
  model: os.environ/PII_TEXT_MODEL
  min_chars: 1
  concurrency: 2
```

**The detector receives text before PII replacement.** This can include text extracted from attachments.
Credentials and excluded spans are masked, but names, addresses and other personal data may be visible.
Only authorize a trusted endpoint. Set `text_llm.region` to its deployment region when region restrictions apply.
Local-only, no-retention and incompatible recipient policies disable this route; existing restrictions on other
analyzers still apply. The adapter does not enable page uploads or change the business model.

- Set `PII_TEXT_BASE_URL` to the HTTPS API root including any version prefix, not the full `/chat/completions` URL.
  The adapter uses a bearer key, does not follow redirects and requests `response_format: {type: json_object}`.
  The response must match the configured model ID, finish with `stop`, and return verbatim values in
  `message.content`, for example `{"items":[["PERSON","Jane Doe"]]}` or `{"items":[]}`.
- `min_chars` applies to each field before packing. `1` routes all eligible nonempty fields to the LLM.
  Keep `remote_analyzer_url` and set `min_chars: 1200` for short fields to continue using ONNX. Without
  a remote analyzer, fields not selected for the LLM use the existing local path.
- The adapter shares `remote_analyzer_deadline_seconds`. A selected LLM timing out, returning truncated
  or invalid results, or citing a value absent from the input blocks the request rather than retrying on ONNX.
  To roll back, set `text_llm.enabled: false` and reload. Do not enable both text adapters at once.

## Detector usage in Logs

Open a request in **Logs → Guardrails & Policy Compliance** and expand the `local_presidio` evaluation.
In `metadata.guardrail_information[]`, `detection_method` identifies the backend and configured LLM or vision
model. `guardrail_usage` contains numeric counters prefixed with `llm_`, `onnx_` or `vision_`:

- `calls` counts outbound attempts, including retries; `failures` counts failed attempts. `latency_ms` is the
  sum of attempt durations, not wall time. Concurrent calls can sum to more than the guardrail duration.
- `cache_hits` counts reused text analyses separately. A cache-only evaluation can omit `calls` entirely.
- `prompt_tokens`, `completion_tokens` and `total_tokens` reflect reported usage. If both components are
  present, the total can be derived. Missing counts are not estimates and are omitted.

These counters contain no input text or model answers and do not add tokens or charges to the business model.
Each outbound attempt also emits a `LocalPresidio` server log with its backend, timing, failure count and
available token counts, including when admission fails before a regular request log is created.

## Qwen PII usage

Proxy admins and admin viewers can open **Observability > Qwen PII usage** at `/ui/qwen-usage`.
The report defaults to seven Beijing calendar days. `GET /guardrails/usage/qwen` takes inclusive
`start_date` and `end_date` parameters in YYYY-MM-DD format for up to 31 days. It reads retained
`local_presidio` entries from spend logs and matches each channel's detector model independently.
A business model named Qwen does not count as a detection. Calls without a spend log are outside the report.

The chart separates text from images and PDF pages. Average latency divides total attempt time by attempts.
Calls saved sums cache hits and coalesced lookups. To estimate cost, enter the input and output prices
in CNY per million tokens. The page applies those prices to reported usage across both channels until
you reload or leave the page. These estimates never change spend or budgets.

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

For each successfully analyzed text range or image page, Qwen determines the person, organization, and
address spans for the categories it reviewed. An empty result also counts as reviewed. Local patterns cannot
widen a returned name into a following verb or supply a missing name in that range. Signed cache hits use
the same rules. Unsent text and categories outside the model request keep their existing local checks.
Mandatory blocks, enterprise keywords, credential isolation, and structured contact checks still apply.
Image redaction also requires aligned OCR boxes and verified output. Ambiguous regions stop the request.

Set `qwen_text_enabled` to false and reload the proxy to restore ONNX routing.

### Scheduling and timing

Within a worker, eligible text and pages share the configured Qwen concurrency limit. Either can use all
idle slots. When both queues have work, the next free slot alternates between them in arrival order within
each queue. Active pages run to completion. Field workers take another field as soon as they finish one.
For eligible text of any length, set `qwen_text_min_chars: 1` and keep the existing guardrail activation policy.
Set `attachment_vision.concurrency: 4` to allow four concurrent Qwen calls per proxy worker, shared with pages.
Managed batches routed entirely to Qwen use this limit independently of `remote_analyzer_concurrency`.
The gateway still requires every mandatory check before forwarding a request.

Concurrent requests for exactly the same detector input can share a single in-flight Qwen lookup within
an authorized session, policy, detector configuration, and worker. Only the validated entity offsets and
types are shared. Each request applies its own replacement policy and deadline. A waiter can stop without
cancelling its peer. If the shared lookup fails, all remaining waiters fail closed. A later request can retry.

In `guardrail_usage`, `llm_coalesced` counts waiters and `llm_join_ms` counts their wait time. The request
making the call owns its usage. `llm_preprocess_ms` and `llm_cache_read_ms` measure text preparation and
signed cache reads. Both `llm_` and `vision_` report `queue_ms`, `http_ms`, and `parse_ms`. Transport traces
provide `tcp_ms` and `tls_ms` for new connections, `headers_ms` for elapsed time to response headers, and
`body_ms` for reading the response. These measurements overlap. Headers do not measure model time to
first token. Timings sum across fields in each request. Use guardrail duration for wall time.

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

## Managed workflow accounts

The local credential check classifies structured workflow records before applying a login block, even when
optional body or attachment redaction is disabled. A matching `Account=Sample-OPS-42；Status=待复核` record
uses the enterprise `TERM` action. With the default policy, the provider receives a business alias and only
the authorized reply can restore it. A login context, an incomplete record or a disabled `TERM` rule keeps
the credential policy in force. This classification does not enable remote analysis of an unselected source.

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

## Original content in Logs

Use this only on a trusted proxy for authorized diagnostics. Original text may contain passwords or other
credentials. Set the following environment variables on all proxy workers and restart them:

```dotenv
LITELLM_PII_RETAIN_ORIGINALS=0
LITELLM_PII_ORIGINALS_TTL_SECONDS=3600
```

- `0` (default) disables original text and automatic image capture. Request metadata cannot enable them.
- `request` requires an explicit JSON boolean, for example `{"metadata":{"pii_retain_originals":true}}`.
- `1` enables capture for all eligible requests. Set `metadata.pii_retain_originals` to `false` to opt a
  request out of both text and image previews, including explicit image comparison.
- Set the TTL to 1–86400 seconds for temporary previews or `-1` for permanent files. Zero or an invalid
  value disables new automatic captures. Clients cannot set the TTL.

The standard `local_presidio` pre-call hook captures the last user turn's text only when that text changes
or the guardrail blocks the request. This includes supported `input` and `prompt` text. It skips history,
system instructions, headers, Base64 data URLs, and text over 64 KiB. It does not capture text for bypassed,
managed, or internal calls. It never relaxes a block or changes what goes to a model.

Capture requires a master key, UI restoration permission, and permission to store
prompts. No-retention, local-only, and message redaction or logging restrictions take precedence. Keep
`retain_business_payload_in_logs: false`. Only a random reference goes into the guardrail log. Temporary
previews use encrypted keys in a private `REDIS_URL`. If storage fails, previews are unavailable and
protection still applies. No past requests are backfilled.

In **Logs**, open a new request as a full proxy administrator and choose **View original text (sensitive)** to fetch
the text on demand. Choose **Delete original text** or **Delete saved images** and confirm to delete
the corresponding preview without revealing it. This deletes all pages in an image preview, including
processed copies. The spend log and its reference remain. Route the `LiteLLM Proxy.pii_preview` logger
at INFO to a restricted audit sink for successful reads and deletes. It records the actor, action, type,
and reference, never the preview content.

### Permanent files

Set `LITELLM_PII_ORIGINALS_TTL_SECONDS=-1` with `LITELLM_PII_RETAIN_ORIGINALS=request` or `1`.
Set `LITELLM_PII_ORIGINALS_DIR` to an absolute path outside the web root on persistent storage shared by
all workers. Set `LITELLM_PII_ORIGINALS_KEY` to a dedicated 32-byte random key encoded as 64 hexadecimal
characters. Generate it once, for example with `openssl rand -hex 32`, and keep it in a secret store
separate from the archive. FIPS deployments also require the same `LITELLM_SALT_KEY` on every worker.
Losing or replacing either required key makes existing files unreadable.

The proxy stores original text and image pairs in the originals directory and blocked PNGs in the separate
rejected-image directory described below. Files use authenticated encryption and mode 0600 in directories
owned by the proxy with mode 0700. Permanent previews do not use Redis. An unavailable key or directory
does not trigger a fallback to temporary storage. Turning capture off disables reads of permanent files
but does not erase them. Switching to a positive TTL affects new captures only.

Monitor disk use. Files have no automatic expiry, even if the corresponding spend log expires. Delete
previews before removing logs to keep the UI references usable. Exclude both directories from backups
unless you have a separate retention and deletion policy for backup copies.

## Image comparison in Logs

Set `attachment_vision.comparison_ttl_seconds` to a value between 1 and 86400 on a trusted proxy.
The default of 0 disables image capture even in permanent mode. With originals enabled for the request,
only redacted pages and eligible rejected pages are captured automatically. Temporary captures use the
shorter of the two TTLs. Permanent mode overrides a positive image TTL.
Set `metadata.pii_compare_images: false` to skip images while keeping eligible text. Explicit image comparison
(`metadata.pii_compare_images: true`) also includes unchanged pages and remains available independently
when automatic capture is off, unless the request opts out of originals.
The same permission and privacy checks apply to image previews as to text.

Open **Logs**, select a request, expand the local PII guardrail, and choose **Compare images**.
Only a full proxy administrator can fetch the pair. The original is the normalized page before edits,
and the processed PNG is the image prepared for the downstream model. For temporary captures, Redis
holds the encrypted pairs until expiration. Limit access to Redis and its backups.
Pairs larger than 8 MiB combined per request are skipped.

Local credential checks run before remote classification. Once classification starts, the vision detector
can already have seen a page even if a later check rejects it. A rejected request stops before downstream
inference. There is no processed image for a rejected page.

Logs show `422: attachment_credential` as a PII block rather than a model error. The pre-call guardrail
records `guardrail_action: BLOCK` and distinct `violation_categories` (for example, `PASSWORD`), not
credential values or OCR text. Older records without categories show a generic credential warning.
Only records with a saved image reference can offer an administrator a preview.

To inspect rejected pages in the proxy's **Logs**, also set `LITELLM_ARCHIVE_REJECTED_UPLOADS=1` and
`LITELLM_PII_REJECTED_IMAGE_DIR` to a dedicated absolute path outside the web root. Use a private directory
owned by the proxy (mode 0700) shared by workers serving the same logs. The capture and retention
rules above still apply. Leave the directory unset to disable rejected-page storage.

On a page-specific OCR, alignment, or redraw rejection, only the offending normalized PNG (up to 8 MiB)
is saved as an encrypted binary file, mode 0600. Invalid uploads and unrelated pages are not saved.
Logs hold a random ID. **View blocked image** fetches PNG bytes on demand. For temporary captures,
Redis holds an encrypted, expiring key, not the rejected image. The proxy schedules temporary file
deletion at expiry and checks for leftover temporary files on startup.
Exclude this directory and the temporary Redis keys from backups. The general upload archive is separate.

Run the synthetic regression suite with the attachment dependencies installed.

```sh
python -m pytest -q tests/unit/proxy/guardrails/guardrail_hooks/test_local_presidio_vision.py
```

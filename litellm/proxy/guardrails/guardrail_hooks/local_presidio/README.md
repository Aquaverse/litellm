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
```

The concurrency limit applies to each analyzer instance. Two proxy workers with one instance each can send four requests at once. The total time budget covers queueing, chunks and retries during remote detection. A timed out HTTP call keeps its slot until the transport finishes. Increase `remote_analyzer_version` when models or recognition rules change so cached results, including empty results, stay separate.

Authentication failures, redirects, invalid results and explicit `analysis_busy`, `analysis_incomplete` or `analysis_failed` responses stop the request even with local fallback enabled. Test this with synthetic data and verify the upstream model receives no request.

The standard proxy masks recognized credentials locally before remote detection. A credential discovered only after this step stops the call before the gateway saves a session mapping. Extracted PDF and OCR text with credentials also stops the call. Managed chat defaults to blocking credentials and treats a replacement request for a secret as irreversible masking.

Managed chat uses `ORGANIZATION` for organizations and `DATE_OF_BIRTH` for both birth date labels, including `DE_BIRTHDATE`. If the gateway sets an explicit `entities` list, include these three labels and `API_KEY`, `SECRET` and `OTP`. Omitting the list uses the configured defaults.

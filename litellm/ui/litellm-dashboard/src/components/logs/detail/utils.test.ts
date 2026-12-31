import { describe, expect, it } from "vitest";
import { getCredentialBlock, getRequestOutcome, sortSessionLogs } from "./utils";

describe("getRequestOutcome", () => {
  const block = { guardrail_status: "guardrail_intervened", guardrail_action: "BLOCK" };

  it("accepts an explicit block in metadata but prefers the recorded request outcome", () => {
    const metadata = { status: "failure", guardrail_information: block };
    expect(getRequestOutcome({ metadata }).status).toBe("blocked");
    expect(getRequestOutcome({ metadata, status: "success" }).status).toBe("success");
    expect(getRequestOutcome({ status: "blocked" }).status).toBe("blocked");
  });

  it.each([
    { error_information: { error_code: 422, error_message: "Invalid request" } },
    { guardrail_information: [{ ...block, guardrail_action: "MASK" }] },
    { guardrail_information: [{ ...block, guardrail_status: "guardrail_failed_to_respond" }] },
    { guardrail_information: [{ guardrail_status: "guardrail_intervened" }] },
  ])("does not infer a policy block from an unrelated failure: %j", (metadata) => {
    expect(getRequestOutcome({ status: "failure", metadata }).status).toBe("failure");
  });
});

describe("getCredentialBlock", () => {
  const error = { error_code: 422, error_message: "422: attachment_credential", error_class: "HTTPException" };
  const metadata = { status: "failure", applied_guardrails: ["local-pii"], error_information: error };
  const entry = {
    guardrail_provider: "local_presidio",
    guardrail_status: "guardrail_intervened",
    guardrail_mode: "pre_call",
    detection_method: "llm:detector+local_ocr",
  };

  it("uses local detector categories, never arbitrary metadata values", () => {
    const guardrail = { ...entry, violation_categories: ["PASSWORD", "untrusted", "API_KEY", null] };
    expect(getCredentialBlock({ ...metadata, guardrail_information: guardrail })).toEqual({
      localOcr: true,
      categories: ["PASSWORD", "API_KEY"],
    });
  });

  it("keeps the OCR source even if an earlier worker logged no categories", () => {
    expect(getCredentialBlock({ ...metadata, guardrail_information: [entry] })).toEqual({
      localOcr: true,
      categories: [],
    });
  });

  it.each([
    { status: "success" },
    { error_information: { ...error, error_code: "503" } },
    { error_information: { ...error, error_message: "Provider error: 422: attachment_credential" } },
    { error_information: { ...error, error_class: "ProviderError" } },
    { applied_guardrails: ["other"] },
    { guardrail_information: [{ ...entry, guardrail_provider: "other" }] },
    { guardrail_information: [{ ...entry, guardrail_mode: "post_call" }] },
    { guardrail_information: [{ ...entry, guardrail_status: "success" }] },
  ])("does not label unrelated responses as local blocks: %j", (overrides) => {
    expect(getCredentialBlock({ ...metadata, ...overrides })).toBeNull();
  });
});

const log = (id: string, startTime: string, endTime: string, request_duration_ms?: number) => ({
  request_id: id,
  startTime,
  endTime,
  request_duration_ms,
});

const ids = (rows: { request_id: string }[]) => rows.map((row) => row.request_id);

describe("sortSessionLogs", () => {
  const rows = [
    log("mid-duration", "2026-07-08T10:00:01.000Z", "2026-07-08T10:00:01.500Z", 2000),
    log("longest", "2026-07-08T10:00:02.000Z", "2026-07-08T10:00:02.500Z", 5000),
    log("shortest", "2026-07-08T10:00:03.000Z", "2026-07-08T10:00:03.500Z", 300),
    log("earliest-no-duration-field", "2026-07-08T10:00:00.000Z", "2026-07-08T10:00:04.000Z"),
  ];

  it("duration mode sorts longest call first, deriving duration from timestamps when the field is missing", () => {
    expect(ids(sortSessionLogs(rows, "duration"))).toEqual([
      "longest",
      "earliest-no-duration-field",
      "mid-duration",
      "shortest",
    ]);
  });

  it("start_time mode sorts calls in the order they started", () => {
    expect(ids(sortSessionLogs(rows, "start_time"))).toEqual([
      "earliest-no-duration-field",
      "mid-duration",
      "longest",
      "shortest",
    ]);
  });

  it("does not mutate the input array", () => {
    const input = [...rows];
    sortSessionLogs(input, "duration");
    expect(ids(input)).toEqual(ids(rows));
  });
});

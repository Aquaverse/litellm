import { afterEach, describe, expect, it, vi } from "vitest";
import { dailyReport, estimate, reportDates, summarize } from "./utils";

const text = {
  day: "2026-02-02",
  channel: "llm" as const,
  calls: 3,
  failures: 1,
  cache_hits: 4,
  coalesced: 2,
  latency_ms: 900,
  prompt_tokens: 1000,
  completion_tokens: 200,
  total_tokens: 1200,
};
const image = {
  ...text,
  channel: "vision" as const,
  calls: 1,
  latency_ms: 500,
  cache_hits: 0,
  failures: 0,
  coalesced: 0,
};

describe("Qwen PII daily totals", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("uses seven inclusive Beijing dates even when UTC is still on the previous day", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-01-31T16:00:00Z"));
    const result = reportDates(null, null);
    expect(result.days).toHaveLength(7);
    expect(result.query).toEqual({ start_date: "2026-01-26", end_date: "2026-02-01" });
    expect(reportDates("2026-01-01", "2026-01-31").days).toHaveLength(31);
    expect(reportDates("2026-01-01", "2026-02-01").days).toHaveLength(0);
    expect(reportDates("2026-01-04", "2026-01-03").days).toHaveLength(0);
  });

  it("weights durations by attempts, leaves gaps unpriced and excludes reuse from calls", () => {
    const [empty, day] = dailyReport(["2026-02-01", text.day], [text, image]);
    expect(empty).toMatchObject({ calls: 0, latency: null, tokens: null });
    const expected = { calls: 4, failures: 1, latency: 350, hits: 4, joined: 2, tokens: 2400 };
    expect(day).toMatchObject(expected);
    expect(estimate(day, { input: "2", output: "5" })).toBeCloseTo(0.006, 6);
    expect(estimate(day, { input: "0", output: "0" })).toBe(0);
    expect(estimate(day, { input: "", output: "5" })).toBeNull();
    expect(estimate(day, { input: "-1", output: "5" })).toBeNull();
  });

  it("keeps missing tokens distinct from reported zero and does not price a total without a breakdown", () => {
    const missing = summarize([{ ...image, prompt_tokens: null, completion_tokens: null, total_tokens: null }]);
    expect(missing.tokens).toBeNull();
    expect(summarize([{ ...image, total_tokens: 0 }]).tokens).toBe(0);
    expect(estimate({ ...missing, tokens: 42 }, { input: "1", output: "1" })).toBeNull();
    expect(estimate({ ...summarize([text]), tokens: 42 }, { input: "1", output: "1" })).toBeNull();
  });
});

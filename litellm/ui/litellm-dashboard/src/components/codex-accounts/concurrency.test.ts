import { describe, expect, it } from "vitest";
import { summarizeConcurrency } from "./concurrency";

const base = {
  concurrency: 1,
  succeeded: 8,
  limited: 0,
  timeouts: 0,
  server_errors: 0,
  other_errors: 0,
  cancelled: 0,
  p95_ms: null,
};

describe("concurrency observations", () => {
  it("distinguishes isolated issues from the lowest level with repeated issues", () => {
    const results = summarizeConcurrency([
      { ...base, concurrency: 8, limited: 5 },
      { ...base, concurrency: 6, limited: 1, timeouts: 1, cancelled: 60 },
      { ...base, concurrency: 4, succeeded: 39, server_errors: 2 },
      { ...base, concurrency: 3, succeeded: 7, server_errors: 2 },
      { ...base, concurrency: 2, succeeded: 9, limited: 1 },
      { ...base, other_errors: 4 },
    ]);
    expect(results.firstError?.concurrency).toBe(2);
    expect(results.signal).toMatchObject({ concurrency: 6, attempts: 10, rate: 0.2 });
    expect(results.cancelled).toBe(60);
    expect(results.attempts).toBe(95);
    expect(results.rate).toBe(12 / 95);
  });

  it("includes the five percent boundary and treats cancellations alone as no sample", () => {
    expect(summarizeConcurrency([{ ...base, succeeded: 38, limited: 2 }]).signal?.rate).toBe(0.05);
    expect(summarizeConcurrency([{ ...base, succeeded: 0, cancelled: 2 }])).toMatchObject({
      attempts: 0,
      rate: null,
      signal: undefined,
    });
    expect(summarizeConcurrency([]).firstError).toBeUndefined();
  });
});

import type { components } from "@/lib/http/schema";

type Level = components["schemas"]["CodexConcurrencyLevel"];

function summarize(row: Level) {
  const failures = row.limited + row.timeouts + row.server_errors;
  const attempts = row.succeeded + failures + row.other_errors;
  const rate = attempts ? failures / attempts : null;
  const signal = attempts >= 10 && failures >= 2 && (rate ?? 0) >= 0.05;
  return { ...row, failures, attempts, rate, signal };
}

export function summarizeConcurrency(levels: Level[]) {
  const rows = levels.map(summarize).sort((a, b) => a.concurrency - b.concurrency);
  const attempts = rows.reduce((total, row) => total + row.attempts, 0);
  const failures = rows.reduce((total, row) => total + row.failures, 0);
  return {
    rows,
    attempts,
    rate: attempts ? failures / attempts : null,
    cancelled: rows.reduce((total, row) => total + row.cancelled, 0),
    signal: rows.find((row) => row.signal),
    firstError: rows.find((row) => row.failures > 0),
  };
}

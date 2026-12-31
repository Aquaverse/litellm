import type { components } from "@/lib/http/schema";
import type { RelativeTimeOption } from "@/components/shared/date_range_presets";
import moment from "moment";
import { createParser } from "nuqs";

type Row = components["schemas"]["QwenUsageRow"];
export type Rates = { input: string; output: string };

const format = "YYYY-MM-DD";
const dayParser = createParser({
  parse: (value) => (moment(value, format, true).isValid() ? value : null),
  serialize: (value) => value,
});
export const dateParsers = { from: dayParser, to: dayParser };

function range(days: number) {
  const today = moment().utcOffset(480).format(format);
  return {
    from: moment(today)
      .subtract(days - 1, "days")
      .toDate(),
    to: moment(today).toDate(),
  };
}

export const presets: RelativeTimeOption[] = [
  { label: "shared.dateRangePresets.today", shortLabel: "today", settingValue: "today", getValue: () => range(1) },
  {
    label: "shared.dateRangePresets.last7Days",
    shortLabel: "7d",
    settingValue: "last_7_days",
    getValue: () => range(7),
  },
  {
    label: "shared.dateRangePresets.last30Days",
    shortLabel: "30d",
    settingValue: "last_30_days",
    getValue: () => range(30),
  },
];

export function reportDates(from: string | null, to: string | null) {
  const defaults = range(7);
  const start = moment(from ?? defaults.from);
  const end = moment(to ?? defaults.to);
  const count = end.diff(start, "days") + 1;
  return {
    value: { from: start.toDate(), to: end.toDate() },
    query: { start_date: start.format(format), end_date: end.format(format) },
    days: Array.from({ length: count > 0 && count <= 31 ? count : 0 }, (_, i) =>
      start.clone().add(i, "days").format(format),
    ),
  };
}

export function summarize(rows: Row[]) {
  const sum = (key: Exclude<keyof Row, "day" | "channel">) => rows.reduce((acc, row) => acc + (row[key] ?? 0), 0);
  const reported = (key: "prompt_tokens" | "completion_tokens" | "total_tokens") =>
    rows.some((row) => row[key] !== null) ? sum(key) : null;
  const calls = sum("calls");
  return {
    calls,
    failures: sum("failures"),
    hits: sum("cache_hits"),
    joined: sum("coalesced"),
    input: reported("prompt_tokens"),
    output: reported("completion_tokens"),
    tokens: reported("total_tokens"),
    latency:
      calls && !rows.some((r) => r.calls && r.latency_ms === null) ? Math.round(sum("latency_ms") / calls) : null,
  };
}

export type Summary = ReturnType<typeof summarize>;

export function dailyReport(days: string[], rows: Row[]) {
  return days.map((day) => {
    const entries = rows.filter((row) => row.day === day);
    return {
      day,
      ...summarize(entries),
      llm: entries.find((row) => row.channel === "llm"),
      vision: entries.find((row) => row.channel === "vision"),
    };
  });
}

export function hasRates(rates: Rates) {
  return [rates.input, rates.output].every(
    (rate) => rate.trim() !== "" && Number.isFinite(Number(rate)) && Number(rate) >= 0,
  );
}

export function estimate({ input, output, tokens }: Summary, rates: Rates) {
  if (!hasRates(rates) || input === null || output === null) return null;
  if (tokens !== null && tokens !== input + output) return null;
  return (input * Number(rates.input) + output * Number(rates.output)) / 1_000_000;
}

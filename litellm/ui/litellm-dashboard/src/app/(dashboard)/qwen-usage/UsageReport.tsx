import { Activity, Calculator, Coins, FileText, ImageIcon, Layers, Repeat2 } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { MetricCard } from "@/components/GuardrailsMonitor/MetricCard";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { components } from "@/lib/http/schema";
import { dailyReport, estimate, hasRates, summarize, type Rates, type Summary } from "./utils";

type Report = components["schemas"]["QwenUsageReport"];
type Pricing = { rates: Rates; onRatesChange: (rates: Rates) => void };

const colors = { llm: "var(--chart-2)", vision: "var(--chart-1)" };
const rateFields = ["input", "output"] as const;
const metrics = ["calls", "total_tokens"] as const;
const columns = ["calls", "failures", "input", "output", "hits", "joined", "latency", "cost"] as const;
const channels = ["llm", "vision"] as const;
const count = (value: number | null) => value?.toLocaleString() ?? "–";
const moneyOptions: Intl.NumberFormatOptions = {
  style: "currency",
  currency: "CNY",
  minimumFractionDigits: 2,
  maximumFractionDigits: 4,
};
const money = new Intl.NumberFormat("zh-CN", moneyOptions);
const cost = (summary: Summary, rates: Rates) => {
  const value = estimate(summary, rates);
  if (value === null) return "–";
  if (value > 0 && value < 0.0001) return "< ¥0.0001";
  return money.format(value);
};

function PriceEditor({ rates, onRatesChange }: Pricing) {
  const { t } = useTranslation();
  return (
    <Popover>
      <PopoverTrigger render={<Button variant="link" size="xs" className="mt-0.5 w-fit px-0" />}>
        <Calculator />
        {t(hasRates(rates) ? "qwenUsage.editRates" : "qwenUsage.setRates")}
      </PopoverTrigger>
      <PopoverContent align="end">
        <PopoverTitle>{t("qwenUsage.rates")}</PopoverTitle>
        {rateFields.map((field) => (
          <label key={field} className="grid gap-1.5">
            {t(field === "input" ? "qwenUsage.input" : "qwenUsage.output")}
            <Input
              type="number"
              min={0}
              step="any"
              value={rates[field]}
              aria-invalid={Number(rates[field]) < 0}
              onChange={(event) => onRatesChange({ ...rates, [field]: event.target.value })}
            />
          </label>
        ))}
        {Object.values(rates).some((rate) => Number(rate) < 0) && (
          <p role="alert" className="text-destructive">
            {t("qwenUsage.invalidRate")}
          </p>
        )}
        <p className="text-xs text-muted-foreground">{t("qwenUsage.rateHint")}</p>
      </PopoverContent>
    </Popover>
  );
}

function Trend({ daily }: { daily: ReturnType<typeof dailyReport> }) {
  const { t } = useTranslation();
  const [metric, setMetric] = useState<"calls" | "total_tokens">("calls");
  const config = {
    llm: { label: t("qwenUsage.llm"), color: colors.llm },
    vision: { label: t("qwenUsage.vision"), color: colors.vision },
  };
  const data = daily.map((row) => ({
    day: row.day,
    llm: row.llm?.[metric] ?? null,
    vision: row.vision?.[metric] ?? null,
  }));
  return (
    <section className="min-w-0 rounded-lg border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-semibold">{t("qwenUsage.trend")}</h2>
        <div className="inline-flex rounded-lg bg-muted p-1">
          {metrics.map((key) => (
            <Button
              key={key}
              size="xs"
              variant={metric === key ? "outline" : "ghost"}
              aria-pressed={metric === key}
              onClick={() => setMetric(key)}
            >
              {t(key === "calls" ? "qwenUsage.callTab" : "qwenUsage.tokenTab")}
            </Button>
          ))}
        </div>
      </div>
      <ChartContainer config={config} className="mt-5 h-48 w-full">
        <BarChart data={data} margin={{ left: 0, right: 6 }}>
          <CartesianGrid vertical={false} strokeDasharray="3 3" />
          <XAxis
            dataKey="day"
            tickFormatter={(value: string) => value.slice(5)}
            axisLine={false}
            tickLine={false}
            tickMargin={8}
            minTickGap={12}
          />
          <YAxis allowDecimals={false} axisLine={false} tickLine={false} width="auto" tickFormatter={count} />
          <ChartTooltip content={<ChartTooltipContent />} />
          {channels.map((channel) => (
            <Bar
              key={channel}
              dataKey={channel}
              fill={colors[channel]}
              stackId="usage"
              maxBarSize={48}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ChartContainer>
      <div className="mt-3 flex justify-center gap-5 text-xs text-muted-foreground">
        {channels.map((channel) => (
          <span className="flex items-center gap-1.5" key={channel}>
            <span className="size-2.5 rounded-sm" style={{ background: colors[channel] }} />
            {config[channel].label}
          </span>
        ))}
      </div>
    </section>
  );
}

export function UsageReport({ rows, days, rates, onRatesChange }: Report & Pricing & { days: string[] }) {
  const { t } = useTranslation();
  const total = summarize(rows);
  const daily = dailyReport(days, rows);
  const duration = (value: number | null) => (value === null ? "–" : t("qwenUsage.time", { value: count(value) }));
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          icon={<Activity className="size-4" />}
          label={t("qwenUsage.calls")}
          value={count(total.calls)}
          subtitle={t("qwenUsage.failed", { value: count(total.failures) })}
        />
        <MetricCard
          icon={<Layers className="size-4" />}
          label={t("qwenUsage.tokens")}
          value={count(total.tokens)}
          subtitle={t("qwenUsage.split", { input: count(total.input), output: count(total.output) })}
        />
        <MetricCard
          icon={<Repeat2 className="size-4" />}
          label={t("qwenUsage.reuse")}
          value={count(total.hits + total.joined)}
          subtitle={t("qwenUsage.reuseSplit", { hits: count(total.hits), joined: count(total.joined) })}
        />
        <MetricCard
          icon={<Coins className="size-4" />}
          label={t("qwenUsage.cost")}
          value={hasRates(rates) ? cost(total, rates) : t("qwenUsage.noRates")}
          hint={<PriceEditor rates={rates} onRatesChange={onRatesChange} />}
        />
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(18rem,1fr)]">
        <Trend daily={daily} />
        <section className="flex flex-col rounded-lg border bg-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-semibold">{t("qwenUsage.byChannel")}</h2>
            <span className="text-xs text-muted-foreground">
              {t("qwenUsage.latency")} · {duration(total.latency)}
            </span>
          </div>
          {channels.map((channel) => {
            const group = summarize(rows.filter((row) => row.channel === channel));
            const Icon = channel === "llm" ? FileText : ImageIcon;
            return (
              <div
                key={channel}
                className="flex flex-1 flex-col justify-center gap-3 border-b py-4 last:border-0 last:pb-0"
              >
                <div className="flex items-center justify-between text-sm font-medium">
                  <span className="flex items-center gap-2">
                    <Icon className="size-4" style={{ color: colors[channel] }} />
                    {t(channel === "llm" ? "qwenUsage.llm" : "qwenUsage.vision")}
                  </span>
                  <span>{t("qwenUsage.attempts", { value: count(group.calls) })}</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full rounded-full"
                    style={{
                      background: colors[channel],
                      width: (total.calls ? (group.calls * 100) / total.calls : 0) + "%",
                    }}
                  />
                </div>
                <div className="flex justify-between gap-2 text-xs text-muted-foreground">
                  <span>
                    {t("qwenUsage.tokens")} · {count(group.tokens)}
                  </span>
                  <span>{duration(group.latency)}</span>
                </div>
              </div>
            );
          })}
        </section>
      </div>
      <section className="min-w-0 overflow-hidden rounded-lg border bg-card">
        <h2 className="px-5 py-4 font-semibold">{t("qwenUsage.daily")}</h2>
        <Table>
          <TableHeader>
            <TableRow className="bg-muted/50">
              <TableHead className="pl-5">{t("qwenUsage.date")}</TableHead>
              {columns.map((key) => (
                <TableHead key={key} className="text-right last:pr-5">
                  {t(`qwenUsage.${key}`)}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {daily
              .slice()
              .reverse()
              .map((row) => (
                <TableRow key={row.day} className="text-right tabular-nums">
                  <TableCell className="pl-5 text-left font-medium">{row.day}</TableCell>
                  <TableCell>{count(row.calls)}</TableCell>
                  <TableCell className={row.failures ? "text-destructive" : ""}>{count(row.failures)}</TableCell>
                  <TableCell>{count(row.input)}</TableCell>
                  <TableCell>{count(row.output)}</TableCell>
                  <TableCell>{count(row.hits)}</TableCell>
                  <TableCell>{count(row.joined)}</TableCell>
                  <TableCell>{duration(row.latency)}</TableCell>
                  <TableCell className="pr-5">{cost(row, rates)}</TableCell>
                </TableRow>
              ))}
          </TableBody>
        </Table>
      </section>
      <p className="text-xs leading-5 text-muted-foreground">{t("qwenUsage.note")}</p>
    </>
  );
}

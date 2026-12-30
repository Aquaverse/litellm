"use client";

import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Activity, RefreshCw, TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/cva.config";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { CapacityPanel } from "./CodexCapacity";
import { summarizeConcurrency } from "./concurrency";

type Account = components["schemas"]["CodexAccountView"];
type Report = components["schemas"]["CodexConcurrency"];
const useLabels = () => useTranslation(undefined, { keyPrefix: "codexAccounts.traffic" });

function statsQuery(id: string, model: string) {
  return {
    queryKey: ["codex-accounts", "concurrency", id, model],
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const params = { path: { account_id: id }, query: { model: model || undefined } };
      const result = await backgroundFetchClient.GET("/codex/accounts/{account_id}/concurrency", { params, signal });
      return result.data;
    },
    refetchInterval: 5000,
    retry: false,
    gcTime: 0,
    placeholderData: keepPreviousData,
  };
}

function percent(rate: number | null) {
  return rate === null ? "—" : `${Number((rate * 100).toFixed(1))}%`;
}

function Statistics({ report }: { report: Report }) {
  const { t } = useLabels();
  const summary = summarizeConcurrency(report.levels);
  const issue = summary.signal ?? summary.firstError;
  const cards = [
    [t("active"), report.active],
    [t("peak"), report.peak],
    [t("attempts"), summary.attempts],
    [t("rate"), percent(summary.rate)],
  ];
  const columns = [
    t("level"),
    t("attempts"),
    t("success"),
    "429",
    t("timeouts"),
    "5xx",
    t("other"),
    t("rate"),
    t("p95"),
  ];
  return (
    <>
      <dl className="grid grid-cols-2 gap-y-3 rounded-xl border py-3 sm:grid-cols-4 sm:divide-x">
        {cards.map(([label, value]) => (
          <div key={label} className="space-y-1 px-4">
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="text-xl font-semibold tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {issue ? (
        <div
          className={cn("flex items-start gap-3 rounded-lg p-3", summary.signal ? "bg-amber-500/10" : "bg-muted/60")}
        >
          <TriangleAlert className="mt-0.5 size-4 shrink-0 text-amber-600" />
          <div className="space-y-1">
            <p className="font-medium">{t(summary.signal ? "signal" : "first", { level: issue.concurrency })}</p>
            <p className="text-sm">
              {t("detail", { errors: issue.failures, total: issue.attempts, rate: percent(issue.rate) })}
              {!summary.signal && <> {t("weak")}</>}
            </p>
          </div>
        </div>
      ) : (
        <p className="rounded-lg bg-muted/60 p-3">{t(summary.attempts ? "quiet" : "empty")}</p>
      )}
      {summary.attempts > 0 && (
        <div className="max-h-72 overflow-auto rounded-lg border">
          <table className="w-full whitespace-nowrap text-right text-xs tabular-nums">
            <thead className="sticky top-0 z-sticky bg-muted text-muted-foreground">
              <tr>
                {columns.map((column) => (
                  <th scope="col" className="px-3 py-2.5 font-medium first:text-left" key={column}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y">
              {summary.rows
                .filter((row) => row.attempts > 0)
                .map((row) => (
                  <tr key={row.concurrency} className={cn("*:px-3 *:py-2.5", row.signal && "bg-amber-500/10")}>
                    <th scope="row" className="text-left font-semibold">
                      {row.concurrency}
                    </th>
                    <td>{row.attempts}</td>
                    <td>{row.succeeded}</td>
                    <td className={cn(row.limited > 0 && "font-semibold text-amber-600")}>{row.limited}</td>
                    <td>{row.timeouts}</td>
                    <td>{row.server_errors}</td>
                    <td>{row.other_errors}</td>
                    <td>
                      <div className="flex items-center justify-end gap-2">
                        <div aria-hidden className="h-1.5 w-12 overflow-hidden rounded bg-muted">
                          <div className="h-full bg-amber-500" style={{ width: percent(row.rate) }} />
                        </div>
                        <span className="w-11 font-medium">{percent(row.rate)}</span>
                      </div>
                    </td>
                    <td>{row.p95_ms === null ? "—" : (row.p95_ms / 1000).toFixed(2)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="space-y-1.5 text-xs leading-relaxed text-muted-foreground">
        <p>{t("scope", { cancelled: summary.cancelled })}</p>
        <p>{t("rule")}</p>
        <p>{t("latency")}</p>
      </div>
    </>
  );
}

function ConcurrencyPanel({ account }: { account: Account }) {
  const { t } = useLabels();
  const [model, setModel] = useState("");
  const stats = useQuery(statsQuery(account.id, model));
  const models = stats.data?.models ?? [];
  const report = stats.isError || stats.isPlaceholderData ? undefined : stats.data;
  return (
    <>
      <DialogHeader>
        <DialogTitle>{t("title")}</DialogTitle>
        <DialogDescription className="break-words">
          {t("description", { name: account.email || account.id.slice(0, 8) })}
        </DialogDescription>
      </DialogHeader>
      <CapacityPanel account={account} />
      <div className="flex items-center justify-between gap-3">
        <Select value={model} onValueChange={(value) => setModel(value ?? "")}>
          <SelectTrigger aria-label={t("model")} className="min-w-0 max-w-full">
            <SelectValue className="truncate">{model || t("all")}</SelectValue>
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="">{t("all")}</SelectItem>
            {models.map((name) => (
              <SelectItem key={name} value={name}>
                {name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button size="sm" variant="outline" disabled={stats.isFetching} onClick={() => void stats.refetch()}>
          {stats.isFetching ? <Spinner /> : <RefreshCw />}
          {t("refresh")}
        </Button>
      </div>
      {stats.isError && (
        <p role="alert" className="text-destructive">
          {t("failed")}
        </p>
      )}
      {(stats.isPending || stats.isPlaceholderData) && <Spinner />}
      {report && <Statistics report={report} />}
    </>
  );
}

export default function CodexConcurrency({ account }: { account: Account }) {
  const { t } = useLabels();
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger render={<Button size="xs" variant="link" className="px-0" />}>
        <Activity />
        {t("trigger")}
      </DialogTrigger>
      <DialogContent className="max-h-[calc(100dvh-2rem)] grid-cols-1 gap-4 overflow-y-auto sm:max-w-3xl">
        {open && <ConcurrencyPanel account={account} />}
      </DialogContent>
    </Dialog>
  );
}

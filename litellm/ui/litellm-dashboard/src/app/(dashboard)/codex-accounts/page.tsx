"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, CircleAlert, CirclePause, Clock3, Pause, Play, RefreshCw, Trash2, Users } from "lucide-react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import AddCodexModel from "@/components/codex-accounts/AddCodexModel";
import CodexConcurrency from "@/components/codex-accounts/CodexConcurrency";
import ConnectCodex, { ReauthorizeCodex } from "@/components/codex-accounts/ConnectCodex";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { cn } from "@/lib/cva.config";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { isProxyAdminRole } from "@/utils/roles";

type Account = components["schemas"]["CodexAccountView"];
type Allowance = components["schemas"]["CodexAllowance"];
const useLabels = () => useTranslation(undefined, { keyPrefix: "codexAccounts" });

const statusStyles = {
  active: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  paused: "bg-slate-500/10 text-slate-600 dark:text-slate-300",
  exhausted: "bg-amber-500/10 text-amber-800 dark:text-amber-400",
  reauthorize: "bg-red-500/10 text-red-700 dark:text-red-400",
  unavailable: "bg-red-500/10 text-red-700 dark:text-red-400",
  unassigned: "bg-muted text-muted-foreground",
};

function Summary({ rows }: { rows: Account[] }) {
  const { t } = useLabels();
  const count = (status: Account["status"]) => rows.filter((row) => row.status === status).length;
  const active = count("active");
  const exhausted = count("exhausted");
  const paused = count("paused");
  const entries = [
    { title: t("total"), value: rows.length, icon: Users, color: "text-foreground" },
    { title: t("available"), value: active, icon: CheckCircle2, color: "text-emerald-600" },
    { title: t("depleted"), value: exhausted, icon: Clock3, color: "text-amber-600" },
    { title: t("stopped"), value: paused, icon: CirclePause, color: "text-muted-foreground" },
    { title: t("issues"), value: rows.length - active - exhausted - paused, icon: CircleAlert, color: "text-rose-600" },
  ];
  return (
    <dl className="grid grid-cols-2 gap-y-4 rounded-xl border bg-card py-4 sm:grid-cols-5 sm:divide-x">
      {entries.map(({ title, value, icon: Icon, color }) => (
        <div
          key={title}
          className="space-y-2 px-5 max-sm:first:col-span-2 max-sm:first:flex max-sm:first:items-center max-sm:first:justify-between max-sm:first:space-y-0 max-sm:first:border-b max-sm:first:pb-3"
        >
          <dt className="flex items-center gap-2 text-sm text-muted-foreground">
            <Icon className={cn("size-4", color)} />
            {title}
          </dt>
          <dd className="text-2xl font-semibold tabular-nums">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function barColor(value: number) {
  if (value <= 10) return "bg-rose-500";
  if (value <= 25) return "bg-amber-500";
  return "bg-emerald-500";
}

const resetFormat: Intl.DateTimeFormatOptions = {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
};

function Quota({ allowance, title, paused }: { allowance: Allowance | null; title: string; paused: boolean }) {
  const { t, i18n } = useLabels();
  const reset = allowance?.resets_at ? new Date(allowance.resets_at * 1000) : null;
  const label = reset?.toLocaleString(i18n.language, resetFormat);
  return (
    <div className="min-w-0 space-y-1.5">
      <p className="text-xs font-medium text-muted-foreground xl:sr-only">{title}</p>
      {allowance ? (
        <>
          <div className="flex items-center gap-2.5">
            <div
              className="h-1.5 max-w-28 flex-1 overflow-hidden rounded-full bg-muted"
              role="meter"
              aria-label={title}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={allowance.remaining_percent}
            >
              <div
                className={cn("h-full rounded-full", paused ? "bg-slate-400" : barColor(allowance.remaining_percent))}
                style={{ width: allowance.remaining_percent + "%" }}
              />
            </div>
            <span className="text-sm font-semibold tabular-nums">
              {allowance.remaining_percent.toLocaleString(i18n.language, { maximumFractionDigits: 1 })}%
            </span>
          </div>
          <p className="text-xs text-muted-foreground tabular-nums">
            {reset ? (
              <time dateTime={reset.toISOString()} title={reset.toLocaleString(i18n.language)}>
                {t("reset", { time: label })}
              </time>
            ) : (
              t("noReset")
            )}
          </p>
        </>
      ) : (
        <span className="text-sm text-muted-foreground">{t("missing")}</span>
      )}
    </div>
  );
}

function Actions({ account, label }: { account: Account; label: string }) {
  const { t } = useLabels();
  const query = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const paused = account.status === "paused";
  const action = useMutation({
    mutationFn: async (kind: "toggle" | "delete") => {
      const params = { path: { account_id: account.id } };
      if (kind === "delete") {
        await backgroundFetchClient.DELETE("/codex/accounts/{account_id}", { params });
        setConfirm(false);
      } else {
        await backgroundFetchClient.PATCH("/codex/accounts/{account_id}", { params, body: { paused: !paused } });
      }
    },
    onSettled: async (_, __, kind) => {
      if (kind === "delete") void query.invalidateQueries({ queryKey: ["models", "list"] });
      await query.invalidateQueries({ queryKey: ["codex-accounts"] });
    },
  });
  return (
    <div className="col-span-2 flex flex-wrap items-center gap-0.5 xl:col-span-1 xl:justify-end">
      <Button size="sm" variant="ghost" onClick={() => action.mutate("toggle")} disabled={action.isPending}>
        {paused ? <Play /> : <Pause />}
        {paused ? t("enable") : t("pause")}
      </Button>
      <ReauthorizeCodex target={account} disabled={action.isPending} />
      <AlertDialog
        open={confirm}
        onOpenChange={(next) => {
          if (!action.isPending) {
            action.reset();
            setConfirm(next);
          }
        }}
      >
        <AlertDialogTrigger
          disabled={action.isPending}
          render={
            <Button
              size="icon-sm"
              variant="ghost"
              className="text-destructive hover:bg-destructive/10 hover:text-destructive/80"
              aria-label={t("remove")}
              title={t("remove")}
            />
          }
        >
          <Trash2 />
        </AlertDialogTrigger>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle className="break-all">{t("confirm", { email: label })}</AlertDialogTitle>
            <AlertDialogDescription>{t("warning")}</AlertDialogDescription>
          </AlertDialogHeader>
          <p className="break-words text-sm">
            {t("linked")} · {account.groups.join(", ") || t("noGroup")}
          </p>
          {action.isError && (
            <p role="alert" className="text-sm text-destructive">
              {t("actionFailed")}
            </p>
          )}
          <AlertDialogFooter>
            <AlertDialogCancel disabled={action.isPending}>{t("cancel")}</AlertDialogCancel>
            <Button variant="destructive" onClick={() => action.mutate("delete")} disabled={action.isPending}>
              {action.isPending && <Spinner />}
              {t("remove")}
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      {!confirm && action.isError && (
        <p role="alert" className="w-full text-xs text-destructive">
          {t("actionFailed")}
        </p>
      )}
    </div>
  );
}

const columns = "grid items-center gap-x-5 px-5 xl:grid-cols-[minmax(12rem,1.25fr)_minmax(6rem,0.65fr)_1fr_1fr_14rem]";

function AccountList({ rows }: { rows: Account[] }) {
  const { t } = useLabels();
  if (!rows.length)
    return (
      <div className="rounded-xl border border-dashed p-12 text-center">
        <Users className="mx-auto mb-3 size-7 text-muted-foreground" />
        <h2 className="font-semibold">{t("empty")}</h2>
        <p className="mt-2 text-sm text-muted-foreground">{t("emptyHint")}</p>
      </div>
    );
  return (
    <>
      <Summary rows={rows} />
      <section className="overflow-hidden rounded-xl border bg-card">
        <div
          aria-hidden
          className={cn(columns, "hidden border-b bg-muted/40 py-3 text-sm font-medium text-muted-foreground xl:grid")}
        >
          <span>{t("account")}</span>
          <span>{t("status")}</span>
          <span>{t("short")}</span>
          <span>{t("week")}</span>
          <span className="text-right">{t("actions")}</span>
        </div>
        <ul className="divide-y">
          {rows.map((account) => {
            const label = account.email || t("unknown", { id: account.id.slice(0, 8) });
            return (
              <li
                key={account.id}
                aria-label={label}
                className={cn(columns, "grid-cols-2 gap-y-4 py-5 hover:bg-muted/20")}
              >
                <div className="col-span-2 flex items-center justify-between gap-2 xl:contents">
                  <div className="min-w-0 space-y-1.5">
                    <p className="break-all text-sm font-medium">{label}</p>
                    <p className="break-all text-xs text-muted-foreground">
                      {account.groups.join(" · ") || t("noGroup")}
                    </p>
                    <div className="flex flex-wrap items-center gap-x-3">
                      <AddCodexModel account={account} />
                      <CodexConcurrency account={account} />
                    </div>
                  </div>
                  <span
                    className={cn(
                      "inline-flex w-fit shrink-0 items-center gap-1.5 justify-self-end rounded-full px-2.5 py-1 text-xs font-medium xl:justify-self-start",
                      statusStyles[account.status],
                    )}
                  >
                    <span className="size-1.5 rounded-full bg-current" />
                    {t(account.status)}
                  </span>
                </div>
                <Quota title={t("short")} allowance={account.five_hour} paused={account.status === "paused"} />
                <Quota title={t("week")} allowance={account.weekly} paused={account.status === "paused"} />
                <Actions account={account} label={label} />
              </li>
            );
          })}
        </ul>
      </section>
      {rows.some((row) => row.status === "paused") && (
        <p className="text-xs text-muted-foreground">{t("pausedHint")}</p>
      )}
    </>
  );
}

const accountQuery = {
  queryFn: async ({ signal }: { signal: AbortSignal }) => {
    const result = await backgroundFetchClient.GET("/codex/accounts", { signal });
    return result.data ?? [];
  },
  retry: false,
  refetchInterval: 30000,
  gcTime: 0,
};

export default function CodexAccountsPage() {
  const { t, i18n } = useLabels();
  const { userRole, isViewOnly, userId, accessToken } = useAuthorized();
  const controlPlane = useControlPlane();
  const allowed = !controlPlane && !isViewOnly && isProxyAdminRole(userRole);
  const accounts = useQuery({
    ...accountQuery,
    queryKey: ["codex-accounts", userId],
    enabled: allowed && Boolean(accessToken),
  });
  if (!allowed)
    return (
      <PageContent>
        <p role="alert">{t("access")}</p>
      </PageContent>
    );
  const updated = new Date(accounts.dataUpdatedAt).toLocaleTimeString(i18n.language, { hour12: false });
  return (
    <PageContent>
      <PageHeader
        aside={
          <>
            {accounts.dataUpdatedAt > 0 && (
              <span className="mr-1 text-xs text-muted-foreground">{t("updated", { time: updated })}</span>
            )}
            <Button variant="outline" disabled={accounts.isFetching} onClick={() => void accounts.refetch()}>
              <RefreshCw className={cn(accounts.isFetching && "animate-spin")} />
              {t("refresh")}
            </Button>
            <ConnectCodex role={userRole} readOnly={isViewOnly} controlPlane={Boolean(controlPlane)} />
          </>
        }
      >
        <PageHeaderTitle>{t("title")}</PageHeaderTitle>
        <PageHeaderDescription>{t("description")}</PageHeaderDescription>
      </PageHeader>
      {accounts.isLoading && <Spinner className="mx-auto mt-12" />}
      {accounts.error && (
        <p role="alert" className="text-destructive">
          {accounts.error instanceof ApiError ? accounts.error.message : t("failed")}
        </p>
      )}
      {accounts.data && <AccountList rows={accounts.data} />}
    </PageContent>
  );
}

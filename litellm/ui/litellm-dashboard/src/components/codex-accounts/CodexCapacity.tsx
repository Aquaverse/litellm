"use client";

import { useId, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

type Account = components["schemas"]["CodexAccountView"];
type Window = components["schemas"]["CacheWindow"];
const useLabels = () => useTranslation(undefined, { keyPrefix: "codexAccounts.capacity" });

function hitRate(window: Window | undefined, missing: string) {
  return window?.input_tokens
    ? new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 }).format(
        window.cached_tokens / window.input_tokens,
      )
    : missing;
}

export function CapacitySummary({ account }: { account: Account }) {
  const { t } = useLabels();
  const hour = account.prompt_cache?.find((window) => window.minutes === 60);
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs tabular-nums text-muted-foreground">
      <span
        className={
          account.max_concurrency != null && (account.active_requests ?? 0) >= account.max_concurrency
            ? "text-amber-600"
            : ""
        }
      >
        {t("active")}{" "}
        <strong>
          {account.active_requests ?? "–"} / {account.max_concurrency ?? "∞"}
        </strong>
      </span>
      <span>
        {t("lastHour")} <strong>{hitRate(hour, t("missing"))}</strong>
      </span>
    </div>
  );
}

function LimitEditor({ account }: { account: Account }) {
  const { t } = useLabels();
  const id = useId();
  const client = useQueryClient();
  const [draft, setDraft] = useState<string | null>(null);
  const current = account.max_concurrency ?? null;
  const value = draft ?? String(current ?? "");
  const valid = /^[1-9]\d*$/.test(value) && Number.isSafeInteger(Number(value));
  const save = useMutation({
    mutationFn: async (maximum: number | null) => {
      await backgroundFetchClient.PUT("/codex/accounts/{account_id}/concurrency", {
        params: { path: { account_id: account.id } },
        body: { max_concurrency: maximum },
      });
    },
    onSuccess: () => setDraft(null),
    onSettled: () => client.invalidateQueries({ queryKey: ["codex-accounts"] }),
  });
  return (
    <form
      className="space-y-1.5"
      onSubmit={(event) => {
        event.preventDefault();
        if (valid && !save.isPending && Number(value) !== current) save.mutate(Number(value));
      }}
    >
      <label className="font-medium" htmlFor={id}>
        {t("maximum")}
      </label>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          id={id}
          inputMode="numeric"
          className="w-32"
          placeholder={t("unlimited")}
          disabled={save.isPending}
          value={value}
          aria-invalid={draft !== null && !valid}
          onChange={(event) => {
            setDraft(event.target.value);
            save.reset();
          }}
        />
        <Button type="submit" size="sm" disabled={save.isPending || !valid || Number(value) === current}>
          {t("save")}
        </Button>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={save.isPending || current === null}
          onClick={() => save.mutate(null)}
        >
          {t("clear")}
        </Button>
        {save.isSuccess && (
          <span role="status" className="text-xs text-muted-foreground">
            {t("saved")}
          </span>
        )}
      </div>
      {draft !== null && !valid && (
        <p role="alert" className="text-xs text-destructive">
          {t("invalid")}
        </p>
      )}
      {save.isError && (
        <p role="alert" className="text-xs text-destructive">
          {t("failed")}
        </p>
      )}
      <p className="text-xs text-muted-foreground">{t("scope")}</p>
    </form>
  );
}

export function CapacityPanel({ account }: { account: Account }) {
  const { t } = useLabels();
  const [minutes, setMinutes] = useState(60);
  const window = account.prompt_cache?.find((value) => value.minutes === minutes);
  const cards = [
    [t("hit"), hitRate(window, t("missing"))],
    [t("read"), window?.samples ? window.cached_tokens.toLocaleString() : "–"],
    [t("uncached"), window?.samples ? (window.input_tokens - window.cached_tokens).toLocaleString() : "–"],
    [t("samples"), window?.samples ?? "–"],
  ];
  return (
    <section className="space-y-3 border-b pb-4">
      <LimitEditor account={account} />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-medium">{t("cache")}</h3>
        <div role="group" aria-label={t("window")} className="flex gap-1">
          {([5, 60, 1440] as const).map((length) => (
            <Button
              key={length}
              size="xs"
              variant={minutes === length ? "secondary" : "ghost"}
              aria-pressed={minutes === length}
              onClick={() => setMinutes(length)}
            >
              {t(`window${length}`)}
            </Button>
          ))}
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-y-2 rounded-lg bg-muted/50 py-3 sm:grid-cols-4">
        {cards.map(([label, value]) => (
          <div key={label} className="px-3">
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="text-base font-semibold tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs text-muted-foreground">{t("method")}</p>
    </section>
  );
}

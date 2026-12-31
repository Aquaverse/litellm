"use client";

import { RefreshCw, ShieldEllipsis } from "lucide-react";
import moment from "moment";
import { useQueryStates } from "nuqs";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { AdminOnlyNotice } from "@/components/shared/AdminOnlyNotice";
import AdvancedDatePicker from "@/components/shared/advanced_date_picker";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { $api } from "@/lib/http/api";
import useAuthorized from "../hooks/useAuthorized";
import useCan from "../hooks/useCan";
import { UsageReport } from "./UsageReport";
import { dateParsers, presets, reportDates } from "./utils";

export default function QwenUsagePage() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const canView = useCan("viewGuardrailUsage");
  const [{ from, to }, setRange] = useQueryStates(dateParsers);
  const { days, query, value } = reportDates(from, to);
  const [rates, setRates] = useState({ input: "", output: "" });
  const usage = $api.useQuery(
    "get",
    "/guardrails/usage/qwen",
    { params: { query } },
    {
      enabled: Boolean(accessToken && canView && days.length),
      retry: false,
      refetchOnWindowFocus: false,
    },
  );
  const title = t("shell.nav.items.qwenUsage");

  if (!canView) return <AdminOnlyNotice framed pageTitle={title} />;

  function renderReport() {
    if (!days.length) return <p role="alert">{t("qwenUsage.rangeError")}</p>;
    if (usage.isError)
      return (
        <p role="alert" className="text-destructive">
          {t("qwenUsage.error")}
        </p>
      );
    if (!usage.data)
      return (
        <div role="status" aria-label={t("qwenUsage.loading")} className="space-y-5">
          <Skeleton className="h-32 w-full" />
          <Skeleton className="h-72 w-full" />
        </div>
      );
    if (usage.data.rows.length === 0)
      return (
        <div role="status" className="rounded-lg border px-5 py-20 text-center">
          <p className="font-medium">{t("qwenUsage.empty")}</p>
          <p className="mt-1 text-sm text-muted-foreground">{t("qwenUsage.emptyHint")}</p>
        </div>
      );
    return <UsageReport days={days} rows={usage.data.rows} rates={rates} onRatesChange={setRates} />;
  }

  return (
    <div className="space-y-6">
      <PageHeader
        aside={
          <>
            <AdvancedDatePicker
              label=""
              value={value}
              showTimeRange={false}
              presets={presets}
              maxRangeDays={30}
              onValueChange={({ from, to }) => {
                if (from && to)
                  void setRange({ from: moment(from).format("YYYY-MM-DD"), to: moment(to).format("YYYY-MM-DD") });
              }}
            />
            <Button
              variant="outline"
              size="icon"
              aria-label={t("qwenUsage.refresh")}
              title={t("qwenUsage.refresh")}
              disabled={usage.isFetching || !days.length || !accessToken}
              onClick={() => void usage.refetch()}
            >
              <RefreshCw className={usage.isFetching ? "animate-spin" : ""} />
            </Button>
          </>
        }
      >
        <PageHeaderTitle>
          <ShieldEllipsis />
          {title}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("qwenUsage.description")}</PageHeaderDescription>
      </PageHeader>
      {renderReport()}
    </div>
  );
}

"use client";

import { useCallback, useMemo, useState } from "react";
import { functionalUpdate, type CellContext, type ColumnDef } from "@tanstack/react-table";
import { ChevronRight } from "lucide-react";
import { useQueryStates } from "nuqs";
import { useTranslation } from "react-i18next";
import { useDeployments } from "@/app/(dashboard)/hooks/models/useModels";
import { DataTable, DataTableToolbar } from "@/components/shared/DataTable";
import { IdCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/cva.config";
import { useModelDetailRouting } from "../../detailNavigation";
import { GroupPricingButton, GroupPricingDialog } from "./GroupPricingDialog";
import { deploymentStatus, groupDeployments, type Account, type ModelGroup } from "./modelGroups";
import { ModelsTeamSelect, useModelsTeams } from "./ModelsTeamSelect";
import { useDeploymentAccounts } from "./useDeploymentAccounts";
import { PERSONAL_TEAM_VALUE, sharedFilters } from "./useModelsView";

type Accounts = ReadonlyMap<string, Account>;

function DeploymentRows({ group, accounts }: { group: ModelGroup; accounts: Accounts }) {
  const { t } = useTranslation();
  const { openModel } = useModelDetailRouting();
  const showQuota = group.deployments.some((d) => accounts.has(d.model_info?.id ?? ""));
  return (
    <div className="bg-muted/25 px-4 py-2 sm:pl-10">
      <Table aria-label={group.name}>
        <TableHeader>
          <TableRow>
            <TableHead>{t("modelsAndEndpoints.groups.account")}</TableHead>
            <TableHead>{t("codexAccounts.status")}</TableHead>
            {showQuota && <TableHead>{t("codexAccounts.short")}</TableHead>}
            {showQuota && <TableHead>{t("codexAccounts.week")}</TableHead>}
            <TableHead>{t("modelsAndEndpoints.groups.deploymentId")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {group.deployments.map((deployment, index) => {
            const id = deployment.model_info?.id;
            const account = accounts.get(id ?? "");
            const status = deploymentStatus(deployment, account);
            const identity = account
              ? account.email || t("codexAccounts.unknown", { id: account.id.slice(0, 8) })
              : deployment.litellm_params?.litellm_credential_name ||
                (id?.startsWith("codex-")
                  ? t("codexAccounts.missing")
                  : t("modelsAndEndpoints.modelsTableColumns.credentialTypes.manual"));
            return (
              <TableRow key={id ?? index}>
                <TableCell>
                  <span className="font-medium">{identity}</span>
                  <div className="text-xs text-muted-foreground">{deployment.litellm_params?.model}</div>
                </TableCell>
                <TableCell>
                  {status ? (
                    <Badge
                      variant="secondary"
                      className={cn(status === "active" && "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400")}
                    >
                      {t(`codexAccounts.${status}`)}
                    </Badge>
                  ) : (
                    "–"
                  )}
                </TableCell>
                {showQuota &&
                  [account?.five_hour, account?.weekly].map((window, i) => (
                    <TableCell key={i} className="tabular-nums">
                      {window ? window.remaining_percent + "%" : "–"}
                    </TableCell>
                  ))}
                <TableCell>
                  <IdCell value={id} onClick={openModel} dataTestId={id ? `model-id-${id}` : undefined} copyable />
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}

function GroupToggle({ row }: CellContext<ModelGroup, unknown>) {
  const { t } = useTranslation();
  return (
    <button
      type="button"
      className="group flex w-full items-center gap-2 rounded-sm py-1 text-left font-medium hover:underline focus-visible:ring-2 focus-visible:ring-ring"
      aria-expanded={row.getIsExpanded()}
      onClick={row.getToggleExpandedHandler()}
    >
      <ChevronRight
        aria-hidden
        className="size-4 shrink-0 text-muted-foreground transition-transform group-aria-expanded:rotate-90"
      />
      <span>
        {row.original.name}
        {row.original.teamId && (
          <span className="block text-xs font-normal text-muted-foreground">
            {t("modelsAndEndpoints.modelsTableColumns.columns.teamId")} · {row.original.teamId}
          </span>
        )}
      </span>
    </button>
  );
}

function useGroupColumns(accounts: Accounts, openPricing: (key: string) => void): ColumnDef<ModelGroup>[] {
  const { t } = useTranslation();
  const pricingCell = useCallback(
    ({ row }: CellContext<ModelGroup, unknown>) => <GroupPricingButton group={row.original} onOpen={openPricing} />,
    [openPricing],
  );
  return useMemo<ColumnDef<ModelGroup>[]>(
    () => [
      {
        accessorKey: "name",
        header: t("modelsAndEndpoints.groups.name"),
        cell: GroupToggle,
      },
      {
        id: "upstream",
        header: t("codexAccounts.traffic.model"),
        accessorFn: (group) =>
          [...new Set(group.deployments.map((d) => d.litellm_params?.model).filter(Boolean))].join(", "),
        cell: ({ getValue }) => <span className="text-muted-foreground">{getValue<string>() || "–"}</span>,
      },
      {
        id: "pricing",
        header: t("modelsAndEndpoints.groups.pricing.column"),
        cell: pricingCell,
      },
      {
        id: "count",
        enableGlobalFilter: false,
        header: t("modelsAndEndpoints.groups.deployments"),
        accessorFn: (group) => group.deployments.length,
      },
      {
        id: "available",
        header: t("modelsAndEndpoints.groups.enabled"),
        cell: ({ row }) => {
          const states = row.original.deployments.map((d) => deploymentStatus(d, accounts.get(d.model_info?.id ?? "")));
          if (states.includes(null)) return "–";
          const active = states.filter((state) => state === "active").length;
          return (
            <span className="inline-flex items-center gap-2 tabular-nums">
              <span
                className={cn(
                  "size-2 rounded-full",
                  active === states.length && "bg-emerald-500",
                  active > 0 && active < states.length && "bg-amber-500",
                  active === 0 && "bg-muted-foreground",
                )}
              />
              {active} / {states.length}
            </span>
          );
        },
      },
    ],
    [accounts, pricingCell, t],
  );
}

export default function ModelGroupsPanel() {
  const { t } = useTranslation();
  const [{ model_search: search, filter_team: team }, setFilters] = useQueryStates(sharedFilters);
  const { teams, teamOptions, isLoadingTeams } = useModelsTeams();
  const groups = useDeployments(groupDeployments, team === PERSONAL_TEAM_VALUE ? undefined : team);
  const hasCodex = groups.data?.some((group) => group.deployments.some((d) => d.model_info?.id?.startsWith("codex-")));
  const { byId, labels, refreshAccounts, isError, isFetching } = useDeploymentAccounts(Boolean(hasCodex));
  const [pricingKey, setPricingKey] = useState<string | null>(null);
  const pricingGroup = groups.data?.find((group) => group.key === pricingKey);
  const columns = useGroupColumns(byId, setPricingKey);
  const setSearch = (value: string) => void setFilters({ model_search: value });
  const refresh = () => {
    void groups.refetch();
    refreshAccounts();
  };
  return (
    <div className="space-y-3">
      {isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("codexAccounts.failed")}
        </p>
      )}
      {pricingGroup && (
        <GroupPricingDialog
          group={pricingGroup}
          labels={labels}
          teams={teams ?? null}
          refreshGroup={async () => {
            const latest = await groups.refetch();
            return latest.isSuccess ? latest.data.find((group) => group.key === pricingKey) : undefined;
          }}
          onClose={() => setPricingKey(null)}
        />
      )}
      <DataTable
        data={groups.data ?? []}
        columns={columns}
        getRowId={(group) => group.key}
        isLoading={groups.isLoading}
        isError={groups.isError}
        onRetry={refresh}
        noDataMessage={t("modelsAndEndpoints.groups.empty")}
        paginationMode="client"
        filterMode="client"
        globalFilter={search}
        onGlobalFilterChange={(update) => setSearch(functionalUpdate(update, search))}
        getRowCanExpand={() => true}
        renderSubComponent={({ row }) => <DeploymentRows group={row.original} accounts={byId} />}
        toolbar={(table) => (
          <DataTableToolbar
            table={table}
            searchValue={search}
            onSearchChange={setSearch}
            searchPlaceholder={t("modelsAndEndpoints.allModelsTable.searchPlaceholder")}
            onRefresh={refresh}
            isRefreshing={groups.isFetching || isFetching}
            showViewOptions={false}
          >
            <ModelsTeamSelect
              selectedTeamValue={team}
              teamOptions={teamOptions}
              isLoadingTeams={isLoadingTeams}
              onTeamChange={(value) => void setFilters({ filter_team: value })}
            />
            {!groups.isLoading && !groups.isError && (
              <span className="text-xs tabular-nums text-muted-foreground">
                {t("modelsAndEndpoints.groups.modelCount", { count: table.getFilteredRowModel().rows.length })}
                {" · "}
                {t("modelsAndEndpoints.groups.deploymentCount", {
                  count: table
                    .getFilteredRowModel()
                    .rows.reduce((sum, row) => sum + row.original.deployments.length, 0),
                })}
              </span>
            )}
          </DataTableToolbar>
        )}
      />
    </div>
  );
}

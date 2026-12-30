import { useCallback, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { useCodexAccounts } from "@/components/codex-accounts/useCodexAccounts";
import { accountsByDeployment } from "./modelGroups";

export function useDeploymentAccounts(hasCodex: boolean) {
  const { t } = useTranslation();
  const { accounts, canFetch } = useCodexAccounts(hasCodex);
  const { data, refetch } = accounts;
  const byId = useMemo(() => accountsByDeployment(canFetch ? data : undefined), [data, canFetch]);
  const labels = useMemo(
    () =>
      new Map(
        Array.from(byId, ([id, account]) => [
          id,
          account.email || t("codexAccounts.unknown", { id: account.id.slice(0, 8) }),
        ]),
      ),
    [byId, t],
  );
  const refreshAccounts = useCallback(() => {
    if (canFetch) void refetch();
  }, [canFetch, refetch]);
  return {
    byId,
    labels,
    refreshAccounts,
    isError: canFetch && accounts.isError,
    isFetching: canFetch && accounts.isFetching,
  };
}

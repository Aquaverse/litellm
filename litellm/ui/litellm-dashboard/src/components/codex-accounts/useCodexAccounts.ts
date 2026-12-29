import { useQuery } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { backgroundFetchClient } from "@/lib/http/api";
import { isProxyAdminRole } from "@/utils/roles";

export function useCodexAccounts(enabled = true) {
  const { userRole, isViewOnly, userId, accessToken } = useAuthorized();
  const controlPlane = useControlPlane();
  const allowed = !controlPlane && !isViewOnly && isProxyAdminRole(userRole);
  const canFetch = allowed && enabled && Boolean(accessToken);
  const options = {
    queryKey: ["codex-accounts", userId],
    enabled: canFetch,
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const result = await backgroundFetchClient.GET("/codex/accounts", { signal });
      return result.data ?? [];
    },
    retry: false,
    refetchInterval: 30000,
    gcTime: 0,
  };
  return { accounts: useQuery(options), allowed, canFetch };
}

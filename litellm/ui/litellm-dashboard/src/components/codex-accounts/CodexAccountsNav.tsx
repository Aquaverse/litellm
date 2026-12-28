import { UserRoundCog } from "lucide-react";
import { all_admin_roles, isProxyAdminRole } from "@/utils/roles";

export const codexAccountsNav = {
  key: "codex-accounts",
  page: "codex-accounts",
  label: "codexAccounts.title",
  icon: <UserRoundCog strokeWidth={1.75} />,
  roles: all_admin_roles.filter(isProxyAdminRole),
};

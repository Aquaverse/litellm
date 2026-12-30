import { isAutoRouterDeployment, type AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";
import type { components } from "@/lib/http/schema";

export type Account = components["schemas"]["CodexAccountView"];

export interface ModelGroup {
  key: string;
  name: string;
  teamId: string | null;
  deployments: AutoRouterDeployment[];
}

export function groupDeployments(deployments: AutoRouterDeployment[]): ModelGroup[] {
  const groups = new Map<string, ModelGroup>();
  for (const deployment of deployments) {
    if (!deployment.model_name || isAutoRouterDeployment(deployment)) continue;
    const teamId = deployment.model_info?.team_id ?? null;
    const key = JSON.stringify([teamId, deployment.model_name]);
    const existing = groups.get(key);
    if (existing) {
      existing.deployments.push(deployment);
    } else {
      const name = deployment.model_info?.team_public_model_name || deployment.model_name;
      const group = { key, name, teamId, deployments: [deployment] };
      groups.set(key, group);
    }
  }
  return [...groups.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export function accountsByDeployment(accounts: Account[] = []) {
  return new Map(accounts.flatMap((account) => (account.deployment_ids ?? []).map((id) => [id, account] as const)));
}

export function deploymentStatus(deployment: AutoRouterDeployment, account?: Account) {
  if (deployment.model_info?.blocked) return "paused";
  if (account) return account.status;
  return deployment.model_info?.id?.startsWith("codex-") ? null : "active";
}

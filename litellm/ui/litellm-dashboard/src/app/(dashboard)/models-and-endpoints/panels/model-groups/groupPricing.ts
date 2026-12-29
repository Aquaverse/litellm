import type { AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";
import { BASE_PRICING_PARAMS } from "@/components/model-edit/customPricing";
import { perMillionToPerToken } from "@/components/model-edit/schema";
import type { ModelGroup } from "./modelGroups";

const tokenFields = [BASE_PRICING_PARAMS.input_cost, BASE_PRICING_PARAMS.output_cost] as const;

function tokenPrice(deployment: AutoRouterDeployment, field: (typeof tokenFields)[number]) {
  const pricing = deployment.runtime_pricing;
  const price = pricing?.prices.find((p) => p.field === field);
  const configured = deployment.litellm_params?.[field];
  const value = pricing ? price?.value : configured ?? deployment.model_info?.[field];
  const custom = price
    ? price.source !== "cost_map"
    : configured != null || Boolean(deployment.model_info?.pricing_overrides?.includes(field));
  return {
    amount:
      typeof value === "number" && Number.isFinite(value) && !pricing?.ptu?.bills_flat_cost
        ? Number((value * 1_000_000).toPrecision(12))
        : null,
    custom,
  };
}

function deploymentPrice(deployment: AutoRouterDeployment) {
  const input = tokenPrice(deployment, tokenFields[0]);
  const output = tokenPrice(deployment, tokenFields[1]);
  const source = input.custom ? "custom" : "default";
  return {
    input: input.amount,
    output: output.amount,
    base:
      deployment.runtime_pricing?.base_model ??
      deployment.model_info?.base_model ??
      deployment.litellm_params?.base_model ??
      null,
    source: input.custom !== output.custom ? "partial" : source,
  };
}

export function groupPrice(group: ModelGroup) {
  const rows = group.deployments.map(deploymentPrice);
  const first = rows[0];
  const sameInput = rows.every((p) => p.input === first.input);
  const sameOutput = rows.every((p) => p.output === first.output);
  return {
    rows,
    input: sameInput ? first.input : null,
    output: sameOutput ? first.output : null,
    mixedPrices: !sameInput || !sameOutput,
    mixedSettings: rows.some((p) => p.base !== first.base || p.source !== first.source),
    hasOverrides: rows.some((p) => p.source !== "default"),
  };
}

export function tokenPricePatch(input: string, output: string, reset: boolean) {
  if (reset) return { litellm_params_to_remove: [...tokenFields] };
  const prompt = perMillionToPerToken.safeParse(input);
  const completion = perMillionToPerToken.safeParse(output);
  if (prompt.data == null || completion.data == null) return null;
  return { litellm_params: { input_cost_per_token: prompt.data, output_cost_per_token: completion.data } };
}

export function editableDeploymentIds(group: ModelGroup) {
  const ids = group.deployments.flatMap((d) => {
    const info = d.model_info;
    if (!info?.db_model || !info.id || d.runtime_pricing?.ptu?.bills_flat_cost) return [];
    if (info.mode && !["chat", "responses", "completion", "anthropic_messages"].includes(info.mode)) return [];
    return [info.id];
  });
  return new Set(ids).size === group.deployments.length ? ids : [];
}

export function samePricingGroup(group: ModelGroup, refreshed: ModelGroup | undefined) {
  if (!refreshed || group.key !== refreshed.key) return false;
  const current = new Map(refreshed.deployments.map((d) => [d.model_info?.id, d]));
  if (editableDeploymentIds(refreshed).length !== group.deployments.length) return false;
  return group.deployments.every((deployment) => {
    const latest = current.get(deployment.model_info?.id);
    if (!latest || latest.model_info?.updated_at !== deployment.model_info?.updated_at) return false;
    if (latest.litellm_params?.model !== deployment.litellm_params?.model) return false;
    const previous = deploymentPrice(deployment);
    const next = deploymentPrice(latest);
    if (previous.base !== next.base || previous.source !== next.source) return false;
    return previous.input === next.input && previous.output === next.output;
  });
}

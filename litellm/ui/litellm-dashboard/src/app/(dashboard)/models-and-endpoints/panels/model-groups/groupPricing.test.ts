import { expect, it } from "vitest";
import type { AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";
import { editableDeploymentIds, groupPrice, samePricingGroup, tokenPricePatch } from "./groupPricing";

const pool = (...deployments: AutoRouterDeployment[]) => ({ key: "chat", name: "chat", teamId: null, deployments });
const first = {
  model_info: {
    id: "first",
    db_model: true,
    base_model: "upstream",
    input_cost_per_token: 8e-6,
    output_cost_per_token: 4e-5,
  },
};
const second = {
  model_info: { id: "second", db_model: true, input_cost_per_token: 8e-6, output_cost_per_token: 4e-5 },
};

it("distinguishes inconsistent base models from inconsistent prices", () => {
  const expected = {
    input: 8,
    output: 40,
    mixedPrices: false,
    mixedSettings: true,
    hasOverrides: false,
  };
  expect(groupPrice(pool(first, second))).toMatchObject(expected);
});

it("uses actual billed prices, keeping free, missing, and partially overridden prices distinct", () => {
  const actual = {
    ...first,
    runtime_pricing: {
      billed_from: "deployment" as const,
      cost_map_key: null,
      inherits_from: null,
      base_model: "upstream",
      pricing_provider: null,
      request_dependent: false,
      provider_cost_beats_custom_price: false,
      custom_priced: true,
      prices: [{ field: "input_cost_per_token", value: 0, source: "litellm_params" as const }],
      ptu: null,
    },
  };
  const result = groupPrice(pool(actual, second));
  expect(result.rows[0]).toMatchObject({ input: 0, output: null, source: "partial" });
  expect(result.mixedPrices).toBe(true);
  expect(result.hasOverrides).toBe(true);
  expect([result.input, result.output]).toEqual([null, null]);
});

it("refuses a stale group when a deployment is moved, replaced, or edited before applying prices", () => {
  const group = pool(first, second);
  expect(samePricingGroup(group, pool(second, first))).toBe(true);
  expect(samePricingGroup(group, undefined)).toBe(false);
  expect(samePricingGroup(group, pool(first))).toBe(false);
  expect(samePricingGroup(group, pool(first, { model_info: { ...second.model_info, id: "other" } }))).toBe(false);
  expect(samePricingGroup(group, pool(first, { model_info: { ...second.model_info, updated_at: "newer" } }))).toBe(
    false,
  );
});

it("never partially edits a pool with config rows, missing or duplicate ids, or non-token deployments", () => {
  for (const row of [
    {},
    first,
    { model_info: { id: "yaml", db_model: false } },
    { model_info: { id: "image", db_model: true, mode: "image_generation" } },
  ]) {
    expect(editableDeploymentIds(pool(first, row))).toEqual([]);
  }
  expect(editableDeploymentIds(pool(first, second))).toEqual(["first", "second"]);
});

it("converts USD per million to USD per token without touching cache or tier prices", () => {
  expect(tokenPricePatch("0", "0.0005", false)).toEqual({
    litellm_params: { input_cost_per_token: 0, output_cost_per_token: 5e-10 },
  });
  expect(tokenPricePatch("", "", true)).toEqual({
    litellm_params_to_remove: ["input_cost_per_token", "output_cost_per_token"],
  });
});

it.each(["", " ", "-2", "NaN", "1e400"])("rejects an invalid input or output price (%s)", (value) => {
  expect(tokenPricePatch(value, "1", false)).toBeNull();
  expect(tokenPricePatch("2", value, false)).toBeNull();
});

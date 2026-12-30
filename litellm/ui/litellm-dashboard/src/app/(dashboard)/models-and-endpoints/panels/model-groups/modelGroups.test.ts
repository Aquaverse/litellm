import { expect, it } from "vitest";
import { deploymentStatus, groupDeployments } from "./modelGroups";

it("keeps same-name team pools separate and leaves auto-routers in their own tab", () => {
  const deployment = (team_id: string, id: string) => ({
    model_name: "public",
    model_info: { id, team_id },
    litellm_params: { model: "provider/model" },
  });
  const rows = groupDeployments([
    deployment("one", "a"),
    deployment("two", "b"),
    deployment("one", "c"),
    { model_name: "automatic", litellm_params: { model: "auto_router/example" } },
  ]);
  expect(rows.map((group) => [group.teamId, group.deployments.map((d) => d.model_info?.id)])).toEqual([
    ["one", ["a", "c"]],
    ["two", ["b"]],
  ]);
});

it("does not count an unlinked subscription or a paused deployment as enabled", () => {
  expect(deploymentStatus({ model_info: { id: "codex-unmapped" } })).toBeNull();
  expect(deploymentStatus({ model_info: { id: "codex-blocked", blocked: true } })).toBe("paused");
  expect(deploymentStatus({ model_info: { id: "regular" } })).toBe("active");
});

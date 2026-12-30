import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";
import ModelGroupsPanel from "./ModelGroupsPanel";

const session = vi.hoisted(() => ({ userRole: "Admin", userId: "admin", isViewOnly: false, accessToken: "test" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => session }));

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  session.isViewOnly = false;
});

const seats = ["alice", "beth", "carol"];
const groups = ["pool/small", "pool/large"];

function mockGateway({
  accountsUnavailable = false,
  teamIds = [] as (string | null)[],
  failOnce = "",
  patches = [] as [string, unknown][],
  prices = new Map<string, Record<string, number>>(),
  bases = new Map<string, string>(),
} = {}) {
  const requests: string[] = [];
  vi.stubGlobal("fetch", async (request: Request | string, init?: RequestInit) => {
    const url = new URL(typeof request === "string" ? request : request.url, "http://localhost");
    requests.push(url.pathname);
    if (init?.method === "PATCH") {
      const body = JSON.parse(String(init.body));
      const id = url.pathname.split("/")[2];
      const firstAttempt = !patches.some(([path]) => path === url.pathname);
      patches.push([url.pathname, body]);
      if (failOnce === id && firstAttempt) return Response.json({ detail: "Busy" }, { status: 409 });
      if (body.model_info) bases.set(id, body.model_info.base_model);
      if (body.litellm_params) prices.set(id, body.litellm_params);
      if (body.litellm_params_to_remove) prices.delete(id);
      return Response.json({});
    }
    if (url.pathname === "/public/litellm_model_cost_map" && url.searchParams.get("catalog_only") === "true") {
      return Response.json({
        "upstream-1": { input_cost_per_token: 1e-6, output_cost_per_token: 2e-6 },
        "another-model": { input_cost_per_token: 0, output_cost_per_token: 4e-6 },
      });
    }
    if (url.pathname === "/team/list") return Response.json([{ team_id: "ops", team_alias: "Operations" }]);
    if (url.pathname === "/v2/model/info") {
      teamIds.push(url.searchParams.get("teamId"));
      const page = Number(url.searchParams.get("page"));
      const data = groups.map((model_name, i) => {
        const id = "codex-" + seats[page - 1] + "-" + i;
        return {
          model_name,
          litellm_params: { model: "chatgpt/upstream-" + i, ...prices.get(id) },
          model_info: {
            id,
            db_model: true,
            mode: "responses",
            blocked: page === 2,
            base_model: bases.get(id) ?? (page === 1 ? "upstream-" + i : null),
            input_cost_per_token: 8e-6,
            output_cost_per_token: 4e-5,
          },
        };
      });
      return Response.json({ data, total_pages: 3 });
    }
    if (url.pathname === "/codex/accounts") {
      if (accountsUnavailable) return Response.json({ detail: "Unavailable" }, { status: 503 });
      return Response.json(
        [...seats].reverse().map((name) => ({
          id: name,
          email: name + "@example.com",
          groups,
          deployment_ids: groups.map((_, i) => "codex-" + name + "-" + i),
          status: name === "beth" ? "paused" : "active",
          weekly: { remaining_percent: 64, resets_at: null },
        })),
      );
    }
    throw new Error("Unexpected request " + url.pathname);
  });
  return requests;
}

it("collapses all pages into two groups and opens the exact deployment for a shared account", async () => {
  const user = userEvent.setup();
  const onUrlUpdate = vi.fn();
  mockGateway();
  renderWithProviders(<ModelGroupsPanel />, { onUrlUpdate, searchParams: { tab: "model-groups" } });
  const trigger = await screen.findByRole("button", { name: "pool/small" });
  expect(trigger).toHaveAttribute("aria-expanded", "false");
  expect(screen.getByText("2 models · 6 deployments")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "pool/large" })).toHaveAttribute("aria-expanded", "false");
  expect(screen.queryByText("alice@example.com")).not.toBeInTheDocument();
  expect(await screen.findAllByText("2 / 3")).toHaveLength(2);
  await user.click(trigger);
  const table = within(screen.getByRole("table", { name: "pool/small" }));
  expect(table.getAllByText(/@example.com/)).toHaveLength(3);
  const beth = within(table.getByRole("row", { name: /beth@example.com/ }));
  expect(beth.getByText("Paused")).toBeInTheDocument();
  expect(beth.getByText("64%")).toBeInTheDocument();
  await user.click(beth.getByRole("button", { name: "codex-beth-0" }));
  await waitFor(() =>
    expect(onUrlUpdate).toHaveBeenCalledWith(
      expect.objectContaining({ queryString: expect.stringContaining("model=codex-beth-0") }),
    ),
  );
  await user.click(trigger);
  expect(screen.queryByRole("table", { name: "pool/small" })).not.toBeInTheDocument();
  fireEvent.change(screen.getByPlaceholderText("Search model names…"), { target: { value: "large" } });
  expect(screen.queryByRole("button", { name: "pool/small" })).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "pool/large" })).toBeInTheDocument();
  expect(screen.getByText("1 model · 3 deployments")).toBeInTheDocument();
});

it("applies the shared search and requests every page for the selected team", async () => {
  const teamIds: (string | null)[] = [];
  mockGateway({ teamIds });
  const user = userEvent.setup();
  const onUrlUpdate = vi.fn();
  renderWithProviders(<ModelGroupsPanel />, { searchParams: "?model_search=small&filter_team=ops", onUrlUpdate });
  expect(await screen.findByRole("button", { name: "pool/small" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "pool/large" })).not.toBeInTheDocument();
  expect(teamIds).toEqual(["ops", "ops", "ops"]);
  expect(screen.getByTestId("models-team-select")).toHaveTextContent("Operations");
  await user.click(screen.getByTestId("models-team-select"));
  await user.click(await screen.findByRole("option", { name: "Personal" }));
  await waitFor(() => expect(teamIds).toEqual(["ops", "ops", "ops", null, null, null]));
  expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("model_search")).toBe("small");
});

it("keeps deployment details usable without requesting or showing account data for a viewer", async () => {
  session.isViewOnly = true;
  const requests = mockGateway();
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "pool/large" }));
  expect(screen.getByRole("button", { name: "codex-alice-1" })).toBeInTheDocument();
  expect(screen.queryByText(/@example.com/)).not.toBeInTheDocument();
  expect(requests).not.toContain("/codex/accounts");
  await user.click(screen.getByRole("button", { name: "Pricing for pool/large" }));
  expect(screen.getByRole("dialog")).toHaveTextContent("Automatic");
  expect(screen.queryByRole("spinbutton")).not.toBeInTheDocument();
  expect(screen.queryByRole("tab", { name: "Set base model" })).not.toBeInTheDocument();
  expect(requests).not.toContain("/public/litellm_model_cost_map");
  expect(screen.queryByRole("button", { name: /Apply to/ })).not.toBeInTheDocument();
});

it("fills only missing base models, keeps custom prices and retries just the failed deployment", async () => {
  const patches: [string, unknown][] = [];
  const prices = new Map(
    seats.map((seat) => [`codex-${seat}-1`, { input_cost_per_token: 3e-6, output_cost_per_token: 7e-6 }]),
  );
  mockGateway({ patches, prices, failOnce: "codex-beth-1" });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "Pricing for pool/large" }));
  await user.click(screen.getByRole("tab", { name: "Set base model" }));
  const field = await screen.findByRole("combobox", { name: "Base model for chatgpt/upstream-1" });
  expect(field).toHaveValue("upstream-1");
  expect(screen.getByText("Catalog input $1 / output $2")).toBeInTheDocument();
  expect(screen.getByRole("checkbox", { name: /Remove input and output overrides/ })).not.toBeChecked();
  await user.click(screen.getByRole("button", { name: "Apply to 2 deployments" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("1 of 2 deployments failed");
  await user.click(screen.getByRole("button", { name: "Retry failed deployments" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  expect(patches).toEqual(
    ["codex-beth-1", "codex-carol-1", "codex-beth-1"].map((id) => [
      `/model/${id}/update`,
      { model_info: { id, db_model: true, base_model: "upstream-1" } },
    ]),
  );
  await user.click(screen.getByRole("button", { name: "Pricing for pool/large" }));
  expect(screen.getAllByText("upstream-1")).toHaveLength(3);
  expect(screen.getAllByText("Custom pricing")).toHaveLength(3);
  await user.click(screen.getByRole("tab", { name: "Set base model" }));
  expect(screen.getByText("All deployments already use the selected base models.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Set base model" })).toBeDisabled();
});

it("requires a priced catalog selection for an unknown upstream and only clears overrides on request", async () => {
  const patches: [string, unknown][] = [];
  const prices = new Map([["codex-alice-0", { input_cost_per_token: 0 }]]);
  mockGateway({ patches, prices });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "Pricing for pool/small" }));
  await user.click(screen.getByRole("tab", { name: "Set base model" }));
  const field = await screen.findByRole("combobox", { name: "Base model for chatgpt/upstream-0" });
  expect(field).toHaveValue("");
  expect(screen.getByRole("button", { name: "Set base model" })).toBeDisabled();
  await user.click(field);
  await user.click(await screen.findByRole("option", { name: "another-model" }));
  await user.click(screen.getByRole("checkbox", { name: /use the selected base model prices/ }));
  await user.click(screen.getByRole("button", { name: "Apply to 3 deployments" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  expect(patches).toEqual(
    seats.map((seat, index) => {
      const id = "codex-" + seat + "-0";
      return [
        `/model/${id}/update`,
        {
          model_info: { id, db_model: true, base_model: "another-model" },
          ...(index === 0 && { litellm_params_to_remove: ["input_cost_per_token", "output_cost_per_token"] }),
        },
      ];
    }),
  );
});

it("still opens deployments when the account service is unavailable", async () => {
  mockGateway({ accountsUnavailable: true });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not load accounts");
  await user.click(screen.getByRole("button", { name: "pool/small" }));
  expect(screen.getByRole("button", { name: "codex-beth-0" })).toBeInTheDocument();
  expect(screen.queryByText("Active")).not.toBeInTheDocument();
});

it("shows named credentials without quota columns or an account request for ordinary models", async () => {
  const fetch = vi.fn(async (request: Request | string) => {
    const url = new URL(typeof request === "string" ? request : request.url, "http://localhost");
    if (url.pathname === "/team/list") return Response.json([]);
    if (url.pathname !== "/v2/model/info") throw new Error("Unexpected request " + url.pathname);
    return Response.json({
      data: [
        {
          model_name: "shared-chat",
          model_info: { id: "ordinary" },
          litellm_params: { model: "provider/chat", litellm_credential_name: "Shared credential" },
        },
      ],
    });
  });
  vi.stubGlobal("fetch", fetch);
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "shared-chat" }));
  expect(screen.getByText("Shared credential")).toBeInTheDocument();
  expect(screen.queryByText("Weekly quota left")).not.toBeInTheDocument();
  expect(fetch).toHaveBeenCalledTimes(2);
});

it("sets and clears only the selected group's token rates across all pages, including a paused deployment", async () => {
  const patches: [string, unknown][] = [];
  mockGateway({ patches });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  const open = await screen.findByRole("button", { name: "Pricing for pool/large" });
  expect(screen.getAllByText("Settings differ")).toHaveLength(2);
  await user.click(open);
  const dialog = within(screen.getByRole("dialog"));
  expect(dialog.getByText("upstream-1")).toBeInTheDocument();
  expect(dialog.getAllByText("Automatic")).toHaveLength(2);
  const input = dialog.getByRole("spinbutton", { name: "Input Cost (per 1M tokens)" });
  const output = dialog.getByRole("spinbutton", { name: "Output Cost (per 1M tokens)" });
  expect(input).toHaveValue(8);
  expect(output).toHaveValue(40);
  fireEvent.change(input, { target: { value: "-1" } });
  const apply = dialog.getByRole("button", { name: "Apply to 3 deployments" });
  expect(apply).toBeDisabled();
  fireEvent.change(input, { target: { value: "0" } });
  fireEvent.change(output, { target: { value: "2.5" } });
  await user.click(apply);
  expect(await screen.findByText("$0 / $2.5")).toBeInTheDocument();
  expect(patches).toEqual(
    seats.map((seat) => [
      "/model/codex-" + seat + "-1/update",
      {
        litellm_params: { input_cost_per_token: 0, output_cost_per_token: 0.0000025 },
      },
    ]),
  );
  await user.click(screen.getByRole("button", { name: "Pricing for pool/large" }));
  await user.click(screen.getByRole("checkbox", { name: /Remove input and output overrides/ }));
  await user.click(screen.getByRole("button", { name: "Apply to 3 deployments" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  expect(patches.slice(3)).toEqual(
    seats.map((seat) => [
      "/model/codex-" + seat + "-1/update",
      {
        litellm_params_to_remove: ["input_cost_per_token", "output_cost_per_token"],
      },
    ]),
  );
});

it("stops before the first write when another admin changed a deployment price", async () => {
  const patches: [string, unknown][] = [];
  const prices = new Map<string, Record<string, number>>();
  mockGateway({ patches, prices });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "Pricing for pool/small" }));
  prices.set("codex-carol-0", { input_cost_per_token: 0 });
  await user.click(screen.getByRole("button", { name: "Apply to 3 deployments" }));
  expect(await screen.findByText("Prices vary")).toBeInTheDocument();
  expect(patches).toHaveLength(0);
});

it("identifies a failed price update and retries only that deployment", async () => {
  const patches: [string, unknown][] = [];
  mockGateway({ patches, failOnce: "codex-beth-0" });
  const user = userEvent.setup();
  renderWithProviders(<ModelGroupsPanel />);
  await user.click(await screen.findByRole("button", { name: "Pricing for pool/small" }));
  fireEvent.change(screen.getByRole("spinbutton", { name: /Input Cost/ }), { target: { value: "3" } });
  await user.click(screen.getByRole("button", { name: "Apply to 3 deployments" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("1 of 3 deployments failed to update");
  expect(screen.getByRole("row", { name: /beth@example.com/ })).toHaveTextContent("Update failed");
  expect(screen.getByText("Prices vary")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Retry failed deployments" }));
  expect(await screen.findByText("$3 / $40")).toBeInTheDocument();
  expect(patches.map(([path]) => path)).toEqual(
    ["alice", "beth", "carol", "beth"].map((seat) => "/model/codex-" + seat + "-0/update"),
  );
});

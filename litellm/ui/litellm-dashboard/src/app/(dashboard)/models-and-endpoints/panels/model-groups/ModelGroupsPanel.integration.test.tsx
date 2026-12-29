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

function mockGateway({ accountsUnavailable = false, teamIds = [] as (string | null)[] } = {}) {
  const requests: string[] = [];
  vi.stubGlobal("fetch", async (request: Request | string) => {
    const url = new URL(typeof request === "string" ? request : request.url, "http://localhost");
    requests.push(url.pathname);
    if (url.pathname === "/team/list") return Response.json([{ team_id: "ops", team_alias: "Operations" }]);
    if (url.pathname === "/v2/model/info") {
      teamIds.push(url.searchParams.get("teamId"));
      const page = Number(url.searchParams.get("page"));
      const data = groups.map((model_name, i) => ({
        model_name,
        litellm_params: { model: "chatgpt/upstream-" + i },
        model_info: { id: "codex-" + seats[page - 1] + "-" + i },
      }));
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

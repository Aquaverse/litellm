import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import CodexAccountsPage from "./page";

const session = vi.hoisted(() => ({ userRole: "Admin", userId: "admin", isViewOnly: false, accessToken: "test" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => session }));

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  session.isViewOnly = false;
});

const account = {
  id: "row-1",
  email: "alice@example.com",
  groups: ["pool", "backup"],
  status: "active",
  five_hour: { remaining_percent: 63.5, resets_at: 1846000000 },
  weekly: { remaining_percent: 10, resets_at: null },
};

describe("Codex account management", () => {
  it("does not request account data in read-only sessions", () => {
    session.isViewOnly = true;
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    renderWithProviders(<CodexAccountsPage />);
    expect(screen.getByRole("alert")).toHaveTextContent("Only proxy administrators");
    expect(fetch).not.toHaveBeenCalled();
  });

  it("shows remaining quotas and refreshes the row after pausing and enabling", async () => {
    const user = userEvent.setup();
    const updates: unknown[] = [];
    let status = account.status;
    vi.stubGlobal("fetch", async (request: Request) => {
      if (request.method === "GET") return Response.json([{ ...account, status }]);
      const body = await request.json();
      updates.push([request.method, new URL(request.url).pathname, body]);
      status = body.paused ? "paused" : "active";
      return new Response(null, { status: 204 });
    });
    renderWithProviders(<CodexAccountsPage />);
    const row = within(await screen.findByRole("listitem", { name: account.email }));
    expect(row.getByRole("meter", { name: "5-hour quota left" })).toHaveAttribute("aria-valuenow", "63.5");
    expect(row.getByRole("meter", { name: "Weekly quota left" })).toHaveAttribute("aria-valuenow", "10");
    expect(row.getByText(/^Resets /)).toHaveAttribute(
      "datetime",
      new Date(account.five_hour.resets_at * 1000).toISOString(),
    );
    expect(row.getByText("Reset time unavailable")).toBeInTheDocument();
    await user.click(row.getByRole("button", { name: "Pause" }));
    await user.click(await row.findByRole("button", { name: "Enable" }));
    expect(await row.findByText("Active")).toBeInTheDocument();
    expect(updates).toEqual([
      ["PATCH", "/codex/accounts/row-1", { paused: true }],
      ["PATCH", "/codex/accounts/row-1", { paused: false }],
    ]);
  });

  it("edits and clears an account cap and shows token-weighted cache windows", async () => {
    const user = userEvent.setup();
    let maximum: number | null = 2;
    const writes: unknown[] = [];
    const windows = [
      { minutes: 5, samples: 0, input_tokens: 0, cached_tokens: 0 },
      { minutes: 60, samples: 2, input_tokens: 1000, cached_tokens: 800 },
      { minutes: 1440, samples: 3, input_tokens: 1200, cached_tokens: 800 },
    ];
    vi.stubGlobal("fetch", async (request: Request) => {
      const path = new URL(request.url).pathname;
      if (path === "/codex/accounts") {
        return Response.json([{ ...account, active_requests: 1, max_concurrency: maximum, prompt_cache: windows }]);
      }
      if (path !== "/codex/accounts/row-1/concurrency") return new Response(null, { status: 404 });
      if (request.method === "PUT") {
        const body = await request.json();
        writes.push(body);
        maximum = body.max_concurrency;
        return new Response(null, { status: 204 });
      }
      const report = { active: 1, peak: 1, models: [], levels: [] };
      return Response.json(report);
    });
    renderWithProviders(<CodexAccountsPage />);
    expect(await screen.findByText("1 / 2")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Concurrency" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText("80%")).toBeInTheDocument();
    expect(dialog.getByText("200")).toBeInTheDocument();
    await user.click(dialog.getByRole("button", { name: "5 min" }));
    expect(dialog.getByText("No data")).toBeInTheDocument();
    await user.click(dialog.getByRole("button", { name: "24 hours" }));
    expect(dialog.getByText("66.7%")).toBeInTheDocument();
    const input = dialog.getByRole("textbox", { name: "Max concurrent requests" });
    const save = dialog.getByRole("button", { name: "Save limit" });
    for (const invalid of ["0", "-1", "1.2"]) {
      await user.clear(input);
      await user.type(input, invalid);
      expect(save).toBeDisabled();
    }
    await user.clear(input);
    await user.type(input, "4");
    await user.click(save);
    await waitFor(() => expect(input).toHaveValue("4"));
    await user.click(dialog.getByRole("button", { name: "Clear limit" }));
    await waitFor(() => expect(input).toHaveValue(""));
    expect(writes).toEqual([{ max_concurrency: 4 }, { max_concurrency: null }]);
  });

  it("loads concurrency on demand and filters account outcomes by upstream", async () => {
    const user = userEvent.setup();
    const requests: (string | null)[] = [];
    const models = ["chatgpt/first", "chatgpt/second"];
    const level = {
      concurrency: 4,
      succeeded: 8,
      limited: 2,
      timeouts: 0,
      server_errors: 0,
      other_errors: 0,
      cancelled: 1,
      p95_ms: 2450,
    };
    vi.stubGlobal("fetch", async (request: Request) => {
      const url = new URL(request.url);
      if (url.pathname === "/codex/accounts") return Response.json([account]);
      if (url.pathname !== "/codex/accounts/row-1/concurrency") return new Response(null, { status: 404 });
      const model = url.searchParams.get("model");
      requests.push(model);
      const report = { active: 2, peak: 4, models, levels: model ? [] : [level] };
      return Response.json(report);
    });
    renderWithProviders(<CodexAccountsPage />);
    const row = within(await screen.findByRole("listitem", { name: account.email }));
    expect(requests).toEqual([]);
    await user.click(row.getByRole("button", { name: "Concurrency" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(await dialog.findByText("Repeated issues at 4 concurrent requests")).toBeInTheDocument();
    expect(dialog.getByRole("cell", { name: "2.45" })).toBeInTheDocument();
    expect(dialog.getByRole("cell", { name: "20%" })).toBeInTheDocument();
    await user.click(dialog.getByRole("combobox", { name: "Upstream model" }));
    await user.click(await screen.findByRole("option", { name: models[1] }));
    expect(await dialog.findByText(/No completed attempts yet/)).toBeInTheDocument();
    expect(requests).toEqual([null, models[1]]);
  });

  it("links another upstream to the selected account without a device flow", async () => {
    const user = userEvent.setup();
    const writes: unknown[] = [];
    const groups = [...account.groups];
    vi.stubGlobal("fetch", async (request: Request) => {
      const path = new URL(request.url).pathname;
      if (request.method === "GET" && path.endsWith("/groups")) {
        return Response.json([{ model_name: "pool", model: "chatgpt/first" }]);
      }
      if (request.method === "GET") return Response.json([{ ...account, groups }]);
      const body = await request.json();
      writes.push([path, body]);
      groups.push(body.model_name);
      return new Response(null, { status: 204 });
    });
    renderWithProviders(<CodexAccountsPage />);
    const row = within(await screen.findByRole("listitem", { name: account.email }));
    await user.click(row.getByRole("button", { name: "Add model" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText(/existing login for alice/)).toBeInTheDocument();
    const name = await dialog.findByLabelText("Model group");
    const add = dialog.getByRole("button", { name: "Add model" });
    expect(name).toHaveValue("");
    await user.type(name, "pool");
    expect(dialog.getByRole("alert")).toHaveTextContent("already belongs");
    expect(add).toBeDisabled();
    await user.clear(name);
    await user.type(name, "second");
    await user.tab();
    const upstream = dialog.getByLabelText("Upstream model");
    expect(upstream).toHaveValue("chatgpt/gpt-6.3-astra");
    await user.clear(upstream);
    await user.type(upstream, "chatgpt/another");
    await user.click(add);
    expect(await row.findByText("pool · backup · second")).toBeInTheDocument();
    expect(writes).toEqual([["/codex/accounts/row-1/groups", { model_name: "second", model: "chatgpt/another" }]]);
  });

  it("locks the upstream of a shared group and keeps the form open on a conflict", async () => {
    const user = userEvent.setup();
    const group = { model_name: "shared", model: "chatgpt/another" };
    vi.stubGlobal("fetch", async (request: Request) => {
      if (request.method === "POST") return Response.json({ detail: "Group conflict" }, { status: 409 });
      return Response.json(new URL(request.url).pathname.endsWith("/groups") ? [group] : [account]);
    });
    renderWithProviders(<CodexAccountsPage />);
    await user.click(await screen.findByRole("button", { name: "Add model" }));
    const dialog = within(await screen.findByRole("dialog"));
    await user.type(await dialog.findByLabelText("Model group"), "shared");
    expect(dialog.getByDisplayValue(group.model)).toBeDisabled();
    await user.click(dialog.getByRole("button", { name: "Add model" }));
    expect(await dialog.findByRole("alert")).toHaveTextContent("Group conflict");
    expect(dialog.getByDisplayValue("shared")).toBeInTheDocument();
  });

  it("shows affected groups and waits for confirmation before removing the account", async () => {
    const user = userEvent.setup();
    const deleted: string[] = [];
    vi.stubGlobal("fetch", async (request: Request) => {
      if (request.method !== "DELETE") return Response.json(deleted.length ? [] : [account]);
      deleted.push(new URL(request.url).pathname);
      return new Response(null, { status: 204 });
    });
    renderWithProviders(<CodexAccountsPage />);
    const trigger = await screen.findByRole("button", { name: "Delete account" });
    await user.click(trigger);
    const dialog = within(await screen.findByRole("alertdialog"));
    expect(dialog.getByText(/pool, backup/)).toBeInTheDocument();
    await user.click(dialog.getByRole("button", { name: "Cancel" }));
    expect(deleted).toEqual([]);
    await user.click(trigger);
    const confirm = within(await screen.findByRole("alertdialog"));
    await user.click(confirm.getByRole("button", { name: "Delete account" }));
    expect(await screen.findByText("No Codex accounts yet")).toBeInTheDocument();
    expect(deleted).toEqual(["/codex/accounts/row-1"]);
  });

  it("binds device login to the selected row and reports a different subscription", async () => {
    const user = userEvent.setup();
    const posts: string[] = [];
    vi.stubGlobal("fetch", async (request: Request) => {
      if (request.method === "GET") return Response.json([account]);
      posts.push(new URL(request.url).pathname);
      if (posts.length === 1) {
        const challenge = { session: "session", user_code: "code", interval: 0.01, expires_in: 900 };
        return Response.json(challenge);
      }
      return Response.json({ detail: "different account" }, { status: 409 });
    });
    renderWithProviders(<CodexAccountsPage />);
    await user.click(await screen.findByRole("button", { name: "Reauthorize" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText(/Sign in as alice/)).toBeInTheDocument();
    await user.click(dialog.getByRole("button", { name: "Generate device code" }));
    expect(await dialog.findByRole("alert")).toHaveTextContent("original subscription");
    expect(posts).toEqual(["/codex/accounts/row-1/reauthorize", "/codex/accounts/poll"]);
  });
});

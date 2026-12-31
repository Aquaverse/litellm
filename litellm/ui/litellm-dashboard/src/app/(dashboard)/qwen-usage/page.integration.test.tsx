import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import QwenUsagePage from "./page";

const { authorized } = vi.hoisted(() => ({ authorized: vi.fn() }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: authorized }));
const fetchMock = vi.fn();
const report = {
  rows: [
    {
      day: "2026-01-02",
      channel: "llm",
      calls: 8,
      failures: 1,
      cache_hits: 4,
      coalesced: 3,
      latency_ms: 1600,
      prompt_tokens: 400000,
      completion_tokens: 30000,
      total_tokens: 430000,
    },
    {
      day: "2026-01-02",
      channel: "vision",
      calls: 2,
      failures: 0,
      cache_hits: 1,
      coalesced: 0,
      latency_ms: 1400,
      prompt_tokens: 100000,
      completion_tokens: 20000,
      total_tokens: 120000,
    },
  ],
};
const usageRequests = () =>
  fetchMock.mock.calls
    .map(([input]) => (input instanceof Request ? input.url : String(input)))
    .filter((url) => url.includes("/guardrails/usage/qwen"));
const dates = { from: "2026-01-01", to: "2026-01-02" };
const renderPage = (userRole = "Admin", searchParams = dates) => {
  authorized.mockReturnValue({ userRole, userId: "u1", accessToken: "test-session" });
  return renderWithProviders(<QwenUsagePage />, { searchParams });
};

describe("Qwen PII usage", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = input instanceof Request ? input.url : String(input);
      return Response.json(url.includes("/guardrails/usage/qwen") ? report : []);
    });
  });

  it("shows the selected dates, weighted latency and editable local estimates to a viewer", async () => {
    const user = userEvent.setup();
    renderPage("Admin Viewer");
    expect(await screen.findByRole("group", { name: "Detector calls" })).toHaveTextContent("10");
    expect(usageRequests()[0]).toContain("start_date=2026-01-01&end_date=2026-01-02");
    expect(screen.getByRole("group", { name: "Calls saved" })).toHaveTextContent("8");
    const day = screen.getByRole("row", { name: /2026-01-02/ });
    expect(within(day).getByText("300 ms")).toBeInTheDocument();
    const cost = screen.getByRole("group", { name: "Estimated cost" });
    expect(cost).toHaveTextContent("Not set");
    await user.click(screen.getByRole("button", { name: "Set rates" }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Input tokens" }), { target: { value: "2" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Output tokens" }), { target: { value: "5" } });
    expect(cost).toHaveTextContent("¥1.25");
    expect(day).toHaveTextContent("¥1.25");
    expect(usageRequests()).toHaveLength(1);
  });

  it("distinguishes unavailable data from empty logs and allows a retry", async () => {
    fetchMock.mockImplementation(async () => new Response(null, { status: 503 }));
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load Qwen usage");
    fetchMock.mockImplementation(async () => Response.json({ rows: [] }));
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No Qwen detections found")).toBeInTheDocument();
  });

  it.each(["Internal User", "Org Admin"])("does not request proxy-wide data for %s", async (role) => {
    renderPage(role);
    expect(await screen.findByText(/only available to admin users/)).toBeInTheDocument();
    expect(usageRequests()).toHaveLength(0);
  });

  it("avoids a request for an oversized window and accepts a new range", async () => {
    const user = userEvent.setup();
    renderPage("Admin", { from: "2026-01-01", to: "2026-02-01" });
    expect(await screen.findByRole("alert")).toHaveTextContent("31");
    expect(usageRequests()).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: /2026 - / }));
    await user.click(screen.getByRole("button", { name: /Last 7 days/ }));
    await user.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(usageRequests()).toHaveLength(1));
  });
});

import { fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import ConnectCodex from "./ConnectCodex";

afterEach(() => vi.unstubAllGlobals());

const challenge = { session: "session", user_code: "device-code", interval: 0.01, expires_in: 900 };

describe("Codex connection", () => {
  it.each([
    { role: "Admin", readOnly: true, controlPlane: false },
    { role: "Internal User", readOnly: false, controlPlane: false },
    { role: "Admin", readOnly: false, controlPlane: true },
  ])("hides enrollment for %o", (props) => {
    renderWithProviders(<ConnectCodex {...props} />);
    expect(screen.queryByRole("button", { name: "Connect Codex" })).not.toBeInTheDocument();
  });

  it("reuses the selected model group and exchanges only the session handle", async () => {
    const user = userEvent.setup();
    const group = { model_name: "existing", model: "chatgpt/model" };
    const requests: unknown[] = [];
    vi.stubGlobal("fetch", async (request: Request) => {
      const url = new URL(request.url);
      if (url.pathname.endsWith("/groups")) return Response.json([group]);
      requests.push(await request.json());
      if (url.pathname.endsWith("/start")) return Response.json(challenge);
      return Response.json({ status: "connected" });
    });
    renderWithProviders(<ConnectCodex role="Admin" readOnly={false} controlPlane={false} />);
    await user.click(screen.getByRole("button", { name: "Connect Codex" }));
    expect(await screen.findByDisplayValue("chatgpt/model")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Generate device code" }));
    expect(await screen.findByText("Account connected")).toBeInTheDocument();
    expect(requests).toEqual([group, { session: "session" }]);
  });

  it("fills and submits the suggested upstream model when leaving a new group with Tab", async () => {
    const user = userEvent.setup();
    const requests: unknown[] = [];
    vi.stubGlobal("fetch", async (request: Request) => {
      if (request.method === "GET") return Response.json([]);
      requests.push(await request.json());
      return Response.json({ ...challenge, interval: 60 });
    });
    renderWithProviders(<ConnectCodex role="Admin" readOnly={false} controlPlane={false} />);
    await user.click(screen.getByRole("button", { name: "Connect Codex" }));
    const name = await screen.findByLabelText("Model group");
    const model = screen.getByLabelText("Upstream model");
    await user.click(name);
    fireEvent.change(name, { target: { value: "andrew-codex" } });
    await user.tab();
    expect(model).toHaveFocus();
    expect(model).toHaveValue("chatgpt/gpt-6.3-astra");
    const generate = screen.getByRole("button", { name: "Generate device code" });
    expect(generate).toBeEnabled();
    await user.click(generate);
    expect(await screen.findByText(challenge.user_code)).toBeInTheDocument();
    expect(requests).toEqual([{ model_name: "andrew-codex", model: "chatgpt/gpt-6.3-astra" }]);
  });

  it("keeps custom input separate from the locked model of an existing group", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("fetch", async () => Response.json([{ model_name: "existing", model: "chatgpt/existing" }]));
    renderWithProviders(<ConnectCodex role="Admin" readOnly={false} controlPlane={false} />);
    await user.click(screen.getByRole("button", { name: "Connect Codex" }));
    const name = await screen.findByDisplayValue("existing");
    const model = screen.getByLabelText("Upstream model");
    await user.click(name);
    fireEvent.change(name, { target: { value: "new" } });
    await user.tab();
    expect(model).toHaveValue("chatgpt/gpt-6.3-astra");
    fireEvent.change(model, { target: { value: "chatgpt/custom" } });
    await user.tab({ shift: true });
    fireEvent.change(name, { target: { value: "existing" } });
    expect(model).toHaveValue("chatgpt/existing");
    expect(model).toBeDisabled();
    fireEvent.change(name, { target: { value: "another" } });
    await user.tab();
    expect(model).toHaveValue("chatgpt/custom");
  });

  it("offers a fresh code after an expired device login", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("fetch", async (request: Request) => {
      const url = new URL(request.url);
      if (url.pathname.endsWith("/groups")) return Response.json([]);
      if (url.pathname.endsWith("/start")) return Response.json(challenge);
      return Response.json({ detail: "expired" }, { status: 410 });
    });
    renderWithProviders(<ConnectCodex role="proxy_admin" readOnly={false} controlPlane={false} />);
    await user.click(screen.getByRole("button", { name: "Connect Codex" }));
    fireEvent.change(await screen.findByLabelText("Model group"), { target: { value: "new-group" } });
    fireEvent.change(screen.getByLabelText("Upstream model"), { target: { value: "chatgpt/model" } });
    await user.click(screen.getByRole("button", { name: "Generate device code" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Device code expired");
    expect(screen.getByRole("button", { name: "Generate device code" })).toBeEnabled();
  });
});

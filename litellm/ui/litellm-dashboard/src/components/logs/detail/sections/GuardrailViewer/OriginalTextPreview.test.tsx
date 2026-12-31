import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen } from "../../../../../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import { OriginalTextPreview } from "./OriginalTextPreview";

const auth = vi.hoisted(() => ({ userRole: "Admin", isViewOnly: false, accessToken: "<API_KEY>" }));
const request = vi.hoisted(() => vi.fn());
const remove = vi.hoisted(() => vi.fn());
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => auth }));
vi.mock("@/components/networking", () => ({ apiClient: { get: request, delete: remove } }));

const identifier = "80bb8b7f-b14c-4769-a3dc-1bc4815fd877";

describe("OriginalTextPreview", () => {
  afterEach(() => {
    request.mockReset();
    remove.mockReset();
    auth.userRole = "Admin";
    auth.isViewOnly = false;
  });

  it("fetches only on demand, displays literal text and clears it on hide", async () => {
    const user = userEvent.setup();
    request.mockResolvedValue({ parts: ["<b>example</b>", "next part"] });
    renderWithProviders(<OriginalTextPreview identifier={identifier} />);
    expect(request).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /View original text/ }));
    expect(request).toHaveBeenCalledWith(`/spend/logs/original-text/${identifier}`, {
      accessToken: auth.accessToken,
      headers: { "Cache-Control": "no-store" },
      redirect: "error",
    });
    expect(await screen.findByText("<b>example</b>")).toBeInTheDocument();
    expect(screen.getByText("next part")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Hide original text" }));
    expect(screen.queryByText("next part")).not.toBeInTheDocument();
  });

  it("requires confirmation and can delete text without first revealing it", async () => {
    const user = userEvent.setup();
    renderWithProviders(<OriginalTextPreview identifier={identifier} />);
    await user.click(screen.getByRole("button", { name: "Delete original text" }));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(remove).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Delete original text" }));
    await user.click(screen.getByRole("button", { name: "Delete permanently" }));
    expect(remove).toHaveBeenCalledWith(`/spend/logs/pii-preview/text/${identifier}`, {
      accessToken: auth.accessToken,
      redirect: "error",
    });
    expect(request).not.toHaveBeenCalled();
    expect(await screen.findByRole("status")).toHaveTextContent("Saved content deleted.");
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it.each([
    ["Admin", true, identifier],
    ["Internal User", false, identifier],
    ["Admin", false, "invalid"],
  ] as const)("hides unavailable controls for %s (read-only: %s, ID: %s)", (role, viewOnly, reference) => {
    auth.userRole = role;
    auth.isViewOnly = viewOnly;
    renderWithProviders(<OriginalTextPreview identifier={reference} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(request).not.toHaveBeenCalled();
  });

  it("does not display the backend error body on expiry", async () => {
    const user = userEvent.setup();
    request.mockRejectedValue(new ApiError("private diagnostic", 404, null));
    renderWithProviders(<OriginalTextPreview identifier={identifier} />);
    await user.click(screen.getByRole("button", { name: /View original text/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Original text has expired or is unavailable.");
    expect(screen.queryByText(/private diagnostic/)).not.toBeInTheDocument();
  });
});

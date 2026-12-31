import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen } from "../../../../../../tests/test-utils";
import ImageComparison from "./ImageComparison";
import { ApiError } from "@/lib/http/client";

const auth = vi.hoisted(() => ({ userRole: "Admin", isViewOnly: false, accessToken: "<API_KEY>" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => auth }));
const request = vi.hoisted(() => vi.fn());
const requestImage = vi.hoisted(() => vi.fn());
const remove = vi.hoisted(() => vi.fn());
vi.mock("@/components/networking", () => ({ apiClient: { get: request, getBlob: requestImage, delete: remove } }));

const identifier = "96735427-c86c-4e48-b345-88c50bbef976";

describe("ImageComparison", () => {
  afterEach(() => {
    request.mockReset();
    requestImage.mockReset();
    remove.mockReset();
    vi.unstubAllGlobals();
    auth.userRole = "Admin";
    auth.isViewOnly = false;
  });

  it("fetches only on demand and discards the pair when hidden", async () => {
    const user = userEvent.setup();
    request.mockResolvedValue({ pages: [{ original: "YQ==", processed: "Yg==" }] });
    renderWithProviders(<ImageComparison identifier={identifier} />);
    expect(request).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /compare images/i }));
    expect(request).toHaveBeenCalledWith(
      `/spend/logs/image-comparison/${identifier}`,
      expect.objectContaining({ accessToken: auth.accessToken, headers: { "Cache-Control": "no-store" } }),
    );
    expect(await screen.findByRole("img", { name: "Original" })).toHaveAttribute("src", "data:image/png;base64,YQ==");
    expect(screen.getByRole("img", { name: "Processed" })).toHaveAttribute("src", "data:image/png;base64,Yg==");
    await user.click(screen.getByRole("button", { name: "Hide images" }));
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("fetches a blocked page as PNG only on demand and releases the URL when hidden", async () => {
    const user = userEvent.setup();
    const image = new Blob(["page"], { type: "image/png" });
    requestImage.mockResolvedValue(image);
    const createObjectURL = vi.fn(() => "blob:blocked");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal(
      "URL",
      class extends URL {
        static createObjectURL = createObjectURL;
        static revokeObjectURL = revokeObjectURL;
      },
    );
    renderWithProviders(<ImageComparison identifier={identifier} blocked />);
    expect(requestImage).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /view blocked image/i }));
    expect(request).not.toHaveBeenCalled();
    expect(requestImage).toHaveBeenCalledWith(
      `/spend/logs/image-comparison/${identifier}`,
      expect.objectContaining({ accessToken: auth.accessToken, redirect: "error" }),
    );
    expect(await screen.findByRole("img", { name: "Blocked image before redaction" })).toHaveAttribute(
      "src",
      "blob:blocked",
    );
    expect(createObjectURL).toHaveBeenCalledWith(image);
    await user.click(screen.getByRole("button", { name: "Hide images" }));
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:blocked");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("clears both pictures after deletion and lets an admin retry a failed delete", async () => {
    const user = userEvent.setup();
    request.mockResolvedValue({ pages: [{ original: "YQ==", processed: "Yg==" }] });
    remove.mockRejectedValueOnce(new ApiError("private diagnostic", 503, null)).mockResolvedValueOnce(undefined);
    renderWithProviders(<ImageComparison identifier={identifier} />);
    await user.click(screen.getByRole("button", { name: /compare images/i }));
    await user.click(screen.getByRole("button", { name: "Delete saved images" }));
    await user.click(screen.getByRole("button", { name: "Delete permanently" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/could not delete/i);
    expect(screen.queryByText("private diagnostic")).not.toBeInTheDocument();
    expect(screen.getAllByRole("img")).toHaveLength(2);
    await user.click(screen.getByRole("button", { name: "Delete permanently" }));
    expect(remove).toHaveBeenCalledWith(`/spend/logs/pii-preview/images/${identifier}`, {
      accessToken: auth.accessToken,
      redirect: "error",
    });
    expect(await screen.findByRole("status")).toHaveTextContent("Saved content deleted.");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("keeps previews unavailable to read-only admins", () => {
    auth.userRole = "Admin Viewer";
    auth.isViewOnly = true;
    renderWithProviders(<ImageComparison identifier={identifier} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("reports expiration without showing images", async () => {
    const user = userEvent.setup();
    request.mockRejectedValue(new ApiError("Expired", 404, null));
    renderWithProviders(<ImageComparison identifier={identifier} />);
    await user.click(screen.getByRole("button", { name: /compare images/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Images have expired or are unavailable.");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });
});

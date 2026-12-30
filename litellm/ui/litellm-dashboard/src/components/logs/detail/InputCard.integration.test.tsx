import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { copyToClipboard } from "@/utils/dataUtils";
import { InputCard } from "./InputCard";
import { PrettyMessagesView } from "./PrettyMessagesView";

vi.mock("@/utils/dataUtils", () => ({ copyToClipboard: vi.fn() }));

const context = (text: string) => `OpenClaw runtime context:\n${text}\nEnd OpenClaw runtime context.`;

describe("OpenClaw log inputs", () => {
  it("shows and copies the actual input and keeps each turn's context independently expandable", async () => {
    const user = userEvent.setup();
    const messages = [
      { role: "system", content: "System instructions" },
      { role: "user", content: "Earlier request" },
      { role: "user", content: context("Earlier context") },
      { role: "assistant", content: "Earlier reply" },
      { role: "user", content: "hello" },
      { role: "user", content: context("Current context") },
    ];
    render(<PrettyMessagesView request={{ messages }} response={null} />);

    expect(screen.getByText("hello")).toBeVisible();
    expect(screen.getByText(/Current context/)).not.toBeVisible();
    await user.click(screen.getByRole("button", { name: /copy input/i }));
    expect(copyToClipboard).toHaveBeenCalledWith("hello", "Input copied");
    await user.click(screen.getByRole("button", { name: /OpenClaw runtime context/i }));
    expect(screen.getByText(/Current context/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: /history \(3 messages\)/i }));
    expect(screen.getByText("Earlier request")).toBeVisible();
    expect(screen.getByText(/Earlier context/)).not.toBeVisible();
    await user.click(screen.getByRole("button", { name: /OpenClaw runtime context/i, expanded: false }));
    expect(screen.getByText(/Earlier context/)).toBeVisible();
    expect(screen.getByText("hello")).toBeVisible();
  });

  it("keeps the end of a long conversation accessible when history is expanded", async () => {
    const user = userEvent.setup();
    const history = Array.from({ length: 101 }, (_, i) => ({ role: "user" as const, content: `Turn ${i}` }));
    render(<InputCard messages={[...history, { role: "user", content: "Latest request" }]} />);
    await user.click(screen.getByRole("button", { name: /history \(101 messages\)/i }));
    expect(screen.getByText("Turn 100")).toBeVisible();
    expect(screen.getByText("Latest request")).toBeVisible();
  });
});

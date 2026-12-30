import { describe, expect, it } from "vitest";
import { groupInputMessages, isRuntimeContext } from "./inputMessages";
import type { ParsedMessage } from "./prettyMessagesTypes";

const input: ParsedMessage = { role: "user", content: "hello" };
const context: ParsedMessage = {
  role: "user",
  content: "OpenClaw runtime context:\r\nConversation data\r\nEnd OpenClaw runtime context.\r\n",
};

describe("groupInputMessages", () => {
  it("separates consecutive trailing context blocks without reordering history", () => {
    const system: ParsedMessage = { role: "system", content: "Instructions" };
    const earlier: ParsedMessage = { role: "user", content: "Earlier" };
    const next = { ...context, content: context.content.replace("Conversation data", "More data") };
    const expected = {
      system,
      history: [earlier, context],
      current: input,
      contexts: [context, next],
    };
    expect(groupInputMessages([system, earlier, context, input, context, next])).toEqual(expected);
  });

  it("does not present a context-only request as user-authored text", () => {
    expect(groupInputMessages([context])).toMatchObject({ history: [], current: undefined, contexts: [context] });
  });

  it("preserves an ordinary trailing tool result", () => {
    const result: ParsedMessage = { role: "tool", content: context.content };
    expect(groupInputMessages([input, result])).toMatchObject({ history: [input], current: result, contexts: [] });
  });

  it.each([
    "OpenClaw runtime context:\nMissing closing marker",
    `Explain this:\n${context.content}`,
    `${context.content}My actual request`,
  ])("keeps partial markers and mixed user text visible: %s", (content) => {
    expect(isRuntimeContext({ role: "user", content })).toBe(false);
  });
});

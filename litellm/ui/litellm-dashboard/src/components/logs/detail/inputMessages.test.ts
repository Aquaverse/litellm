import { describe, expect, it } from "vitest";
import { groupInputMessages, isRuntimeContext, splitSenderMetadata } from "./inputMessages";
import type { ParsedMessage } from "./prettyMessagesTypes";

const input: ParsedMessage = { role: "user", content: "hello" };
const context: ParsedMessage = {
  role: "user",
  content: "OpenClaw runtime context:\r\nConversation data\r\nEnd OpenClaw runtime context.\r\n",
};

describe("splitSenderMetadata", () => {
  const sender = 'Sender (untrusted metadata):\n```json\n{"id":"test"}\n```';
  const info = 'Conversation info (untrusted metadata):\n```json\n{"chat_id":"test"}\n```';
  const time = "[Wed 2026-12-30 11:25 GMT+8]";

  it("preserves multiline bodies, indentation, code fences and quoted sender blocks verbatim", () => {
    const prefix = [info, sender, time].join("\n\n").replaceAll("\n", "\r\n");
    const body = "  tell me about this\r\n" + sender + "\n\n```js\nrun()\n```\n";
    expect(splitSenderMetadata({ ...input, content: prefix + " " + body })).toEqual({
      senderMetadata: prefix,
      content: body,
    });
  });

  it("keeps the sender accessible even when no body follows", () => {
    expect(splitSenderMetadata({ ...input, content: sender })).toEqual({ senderMetadata: sender, content: "" });
  });

  it.each([
    "Explain this:\n" + sender,
    sender.replace('{"id":"test"}', "not JSON"),
    sender.replace('{"id":"test"}', "[]"),
    sender.slice(0, -3) + "missing fence",
    info + "\n\nhello",
    time + " Just a date",
  ])("keeps incomplete, quoted or unrelated input unchanged: %s", (content) => {
    expect(splitSenderMetadata({ ...input, content })).toEqual({ content });
  });

  it.each(["system", "assistant", "tool"] as const)("ignores metadata-like content in %s messages", (role) => {
    expect(splitSenderMetadata({ role, content: sender })).toEqual({ content: sender });
  });
});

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

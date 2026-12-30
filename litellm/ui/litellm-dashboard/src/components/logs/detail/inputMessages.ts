import type { ParsedMessage } from "./prettyMessagesTypes";

export const runtimeContextLabel = "OpenClaw runtime context";

export function isRuntimeContext(message: ParsedMessage) {
  if (message.role !== "user" || message.toolCalls?.length || message.toolCallId) return false;
  const text = message.content.trim();
  return /^OpenClaw runtime context:[ \t]*\r?\n/.test(text) && /\nEnd OpenClaw runtime context\.$/.test(text);
}

export function groupInputMessages(messages: readonly ParsedMessage[]) {
  const system = messages.find((message) => message.role === "system");
  const turns = messages.filter((message) => message.role !== "system");
  // OpenClaw appends context as a separate user message after the actual request.
  const currentIndex = turns.findLastIndex((message) => !isRuntimeContext(message));
  return {
    system,
    history: turns.slice(0, Math.max(0, currentIndex)),
    current: currentIndex === -1 ? undefined : turns[currentIndex],
    contexts: turns.slice(currentIndex + 1),
  };
}

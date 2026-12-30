import type { ParsedMessage } from "./prettyMessagesTypes";

export const runtimeContextLabel = "OpenClaw runtime context";
export const senderLabel = "Sender (untrusted metadata)";

const timestamp = /^\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]\r\n]*\](?:[ \t]|\r?\n|$)/;
const metadataBlock =
  /^(Sender|Conversation info)(?: \(untrusted metadata\):|: ⟦openclaw:ctx⟧)[ \t]*\r?\n```json[ \t]*\r?\n([\s\S]*?)\r?\n```[ \t]*(?:\r?\n(?:\r?\n)?|$)/;

function readMetadata(text: string) {
  const match = metadataBlock.exec(text);
  if (!match) return;
  try {
    const data: unknown = JSON.parse(match[2]);
    if (!data || typeof data !== "object" || Array.isArray(data)) return;
    return { length: match[0].length, kind: match[1], hasSender: "sender" in data };
  } catch {
    return;
  }
}

export function splitSenderMetadata({ role, content, toolCalls, toolCallId }: ParsedMessage) {
  if (role !== "user" || toolCalls?.length || toolCallId) return { content };
  const start = timestamp.exec(content)?.[0].length ?? 0;
  const first = readMetadata(content.slice(start));
  if (!first) return { content };
  const end = start + first.length;
  const needsSender = first.kind === "Conversation info" && !first.hasSender;
  const next = needsSender ? readMetadata(content.slice(end)) : undefined;
  if (needsSender && next?.kind !== "Sender") return { content };
  const metadataEnd = end + (next?.length ?? 0);
  const trailingTime = start ? undefined : timestamp.exec(content.slice(metadataEnd));
  const bodyStart = metadataEnd + (trailingTime?.[0].length ?? 0);
  return { senderMetadata: content.slice(0, bodyStart).trimEnd(), content: content.slice(bodyStart) };
}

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

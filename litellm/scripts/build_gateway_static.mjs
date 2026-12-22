// Run inside a reviewed OpenClaw checkout with an empty HOME, no credentials, and no plugins.
// node --import tsx --input-type=module < ../litellm/litellm/scripts/build_gateway_static.mjs
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { createOpenClawCodingToolsAsync } from "./src/agents/agent-tools.ts";
import { buildAgentSystemPrompt } from "./src/agents/system-prompt.ts";
import { projectOpenAITools } from "./packages/ai/src/providers/openai-tool-projection.ts";
import { prepareOpenAIFunctionTool } from "./packages/ai/src/providers/openai-function-tool.ts";
import { normalizeOpenAIStrictToolParameters } from "./packages/ai/src/providers/openai-tool-schema.ts";
const workspaceDir = "/workspace/STATIC_PLACEHOLDER";
const tools = (
  await createOpenClawCodingToolsAsync({
    workspaceDir,
    config: { plugins: { enabled: false } },
    agentSessionKey: "agent:main:STATIC_PLACEHOLDER",
    sandbox: undefined,
    senderIsOwner: true,
  })
).map(({ name, description, parameters }) => ({ name, description, parameters }));
const system = buildAgentSystemPrompt({
  workspaceDir,
  toolNames: tools.map((t) => t.name),
  runtimeInfo: { agentId: "main", sessionKey: "agent:main:STATIC_PLACEHOLDER" },
  runtimeChannel: "webchat",
});
const definitions = projectOpenAITools(tools).tools.map(
  (t) =>
    prepareOpenAIFunctionTool(
      t.name,
      t.description,
      normalizeOpenAIStrictToolParameters(t.parameters, false, {}),
      false,
    ).completions.function,
);
function digest(text) {
  if (text.includes("STATIC_PLACEHOLDER") || text.includes(process.env.HOME))
    throw Error("Dynamic value in catalog");
  return createHash("sha256").update(text).digest("hex");
}
function sortedKeys(_, value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return value;
  return Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
}
const instructions = system
  .split("\n")
  .filter((line) => line.trim() && !line.includes("STATIC_PLACEHOLDER"));
console.log(
  JSON.stringify(
    {
      revision: execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim(),
      instructions: [...new Set(instructions.map(digest))],
      tools: Object.fromEntries(
        definitions.map((fn) => [
          fn.name,
          digest(JSON.stringify([fn.description, fn.parameters], sortedKeys)),
        ]),
      ),
    },
    null,
    2,
  ),
);

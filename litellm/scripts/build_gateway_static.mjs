// From a clean, reviewed OpenClaw checkout with dependencies installed:
// env -i HOME="$(mktemp -d)" PATH="$PATH" node --import tsx --input-type=module < ../litellm/litellm/scripts/build_gateway_static.mjs
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import * as transfer from "./extensions/file-transfer/src/tools/descriptors.ts";
import github from "./extensions/github/index.ts";
import google from "./extensions/google-workspace/index.ts";
import imap from "./extensions/imap/index.ts";
import { buildMemoryPromptSection } from "./extensions/memory-core/src/memory-tool-contract.ts";
import nexus from "./extensions/nexus-agent-core/index.ts";
import * as commitment from "./extensions/nexus-agent-core/src/commitment/commitment-prompt.ts";
import * as goal from "./extensions/nexus-agent-core/src/goal/goal-prompt.ts";
import * as task from "./extensions/nexus-agent-core/src/prompt.ts";
import * as vault from "./extensions/nexus-agent-core/src/vault/vault-prompt.ts";
import * as work from "./extensions/nexus-agent-core/src/work/work-prompt.ts";
import { buildSkillWorkshopPromptSection } from "./extensions/skill-workshop/src/prompt.ts";
import { prepareOpenAIFunctionTool } from "./packages/ai/src/providers/openai-function-tool.ts";
import { projectOpenAITools } from "./packages/ai/src/providers/openai-tool-projection.ts";
import { normalizeOpenAIStrictToolParameters } from "./packages/ai/src/providers/openai-tool-schema.ts";
import { createOpenClawCodingToolsAsync } from "./src/agents/agent-tools.ts";
import {
  GPT5_BEHAVIOR_CONTRACT,
  GPT5_FRIENDLY_CHAT_PROMPT_OVERLAY,
} from "./src/agents/gpt5-prompt-overlay.ts";
import { buildAgentSystemPrompt } from "./src/agents/system-prompt.ts";
import { registerHeadlessToolSearchCatalog } from "./src/agents/tool-search-catalog.ts";
import { buildToolSchemaDirectoryPrompt } from "./src/agents/tool-search-directory.ts";
import { setPluginToolMeta } from "./src/plugins/tool-metadata.ts";
import { loadSingleSkillDirectory } from "./src/skills/loading/local-loader.ts";
import { formatSkillsForPromptCore } from "./src/skills/loading/skill-contract.ts";

const git = (...args) => execFileSync("git", args, { encoding: "utf8" }).trim();
const revision = git("rev-parse", "HEAD");
git("diff", "--quiet", revision, "--");
const placeholder = "STATIC_PLACEHOLDER";
const workspaceDir = "/workspace/" + placeholder;
const runtimeInfo = { agentId: "main", sessionKey: "agent:main:" + placeholder };
const context = { agentId: "main", senderIsOwner: true };
const noop = () => {};
const preset = readFileSync("scripts/mac-nexus-preset.sh", "utf8");
const switches = preset.match(/SWITCHES="\$\{SWITCHES:-([\w,]+)\}"/)[1].split(",");
const presetNames = new Set(preset.match(/^NEXUS_TOOLS="([\w ]+)"/m)[1].split(" "));

function discover(plugin) {
  const tools = [];
  plugin.register({
    config: {},
    registrationMode: "tool-discovery",
    runtimeSource: resolve("extensions", plugin.id, "index.ts"),
    pluginConfig: plugin === nexus ? Object.fromEntries(switches.map((key) => [key, true])) : {},
    session: { controls: { registerControlUiDescriptor: noop } },
    logger: { info: noop, warn: noop, error: console.error },
    on: noop,
    registerGatewayMethod: noop,
    registerHttpRoute: noop,
    registerService: noop,
    registerCli: noop,
    registerTool(def, options) {
      // Exclude account-bound factories outside the reviewed desktop preset.
      if (
        plugin === nexus &&
        (!options?.optional || !options.names.every((name) => presetNames.has(name)))
      )
        return;
      const result =
        def.contextVersion === 2 ? def.create({}) : typeof def === "function" ? def(context) : def;
      tools.push(...[result].flat().filter(Boolean));
    },
  });
  for (const tool of tools) setPluginToolMeta(tool, { pluginId: plugin.id, optional: false });
  return tools;
}

const presetTools = discover(nexus);
if (
  presetTools.length !== presetNames.size ||
  !presetTools.every((t) => presetNames.delete(t.name))
)
  throw Error("Unexpected desktop tool definitions");
const swift = readFileSync("apps/macos/Sources/OpenClaw/ComputerControlProvider.swift", "utf8");
const actions = [...swift.match(/"actions": \[([^\]]+)\]/)[1].matchAll(/"([a-z_]+)"/g)].map(
  (m) => m[1],
);
const plugins = { enabled: false };
const standard = await createOpenClawCodingToolsAsync({
  workspaceDir,
  config: { plugins },
  agentSessionKey: runtimeInfo.sessionKey,
  senderIsOwner: true,
});
const desktop = await createOpenClawCodingToolsAsync({
  ...context,
  workspaceDir,
  agentDir: resolve(process.env.HOME, "agent"),
  config: { plugins, tools: { toolSearch: true } },
  sessionKey: "agent:main:dashboard:" + placeholder,
  messageProvider: "webchat",
  messageChannel: "webchat",
  modelHasVision: true,
  modelProvider: "custom",
  modelApi: "openai-completions",
  includeToolSearchControls: true,
  githubPublicationAvailable: true,
  clientCaps: ["ui-commands", "inline-widgets"],
  pairedNodeComputerUse: {
    actions,
    gateway: { configured: false },
    guidanceCapabilities: {
      actions,
      observations: ["image", "accessibility"],
      targets: ["screen", "window", "element"],
      deliveryModes: ["foreground", "background"],
    },
  },
});
const direct = [...desktop, ...presetTools];
const files = Object.values(transfer).filter((tool) => tool?.name);
for (const tool of files) setPluginToolMeta(tool, { pluginId: "file-transfer", optional: false });
const deferred = [...[google, imap, github].flatMap(discover), ...files];
const catalogRef = {};
registerHeadlessToolSearchCatalog({ catalogRef, tools: [...direct, ...deferred] });
const directory = buildToolSchemaDirectoryPrompt({ catalogRef });

const skills = git(
  "ls-files",
  "skills/*/SKILL.md",
  "custodian-skills/*/SKILL.md",
  "extensions/browser/skills/*/SKILL.md",
  "extensions/canvas/skills/*/SKILL.md",
  "extensions/nexus-agent-core/skills/*/SKILL.md",
)
  .split("\n")
  .map((path) => {
    const skillDir = dirname(resolve(path));
    const { skill } = loadSingleSkillDirectory({
      source: "openclaw-bundled",
      skillDir,
      rootRealPath: dirname(skillDir),
    });
    return { ...skill, filePath: workspaceDir + "/SKILL.md" };
  });
const protocols = [task, goal, work, vault, commitment].flatMap((module) =>
  Object.entries(module)
    .filter(([key]) => /^NEXUS_[A-Z_]+_PROTOCOL$/.test(key))
    .map(([, text]) => text),
);
const toolNames = direct.map((t) => t.name);
const capabilityToolNames = [
  ...toolNames,
  "memory_search",
  "memory_get",
  "sessions_search",
  "sessions_history",
  "skills_search",
  "skills_read",
  "dashboard",
  "show_widget",
  "portal",
];
const common = { workspaceDir, runtimeInfo, runtimeChannel: "webchat" };
const sections = [
  ...protocols,
  GPT5_BEHAVIOR_CONTRACT,
  GPT5_FRIENDLY_CHAT_PROMPT_OVERLAY,
  ...buildSkillWorkshopPromptSection(),
  ...buildMemoryPromptSection({ availableTools: new Set(capabilityToolNames) }),
  buildAgentSystemPrompt({ ...common, toolNames: standard.map((t) => t.name) }),
  buildAgentSystemPrompt({
    ...common,
    toolNames,
    capabilityToolNames,
    skillsPrompt: formatSkillsForPromptCore(skills),
    runtimeInfo: { ...runtimeInfo, channel: "webchat", capabilities: ["markdownDetails"] },
    toolSchemaDirectoryPrompt: directory,
    docsPath: workspaceDir,
    sourcePath: workspaceDir,
    contextFiles: ["USER", "SOUL", "MEMORY"].map((name) => ({
      path: workspaceDir + "/" + name + ".md",
      content: placeholder,
    })),
    messageTool: direct.find((t) => t.name === "message"),
  }),
];

function digest(text) {
  if ([placeholder, process.env.HOME, process.cwd()].some((marker) => text.includes(marker)))
    throw Error("Dynamic value in catalog");
  return createHash("sha256").update(text).digest("hex");
}
function sortedKeys(_, value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return value;
  return Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
}

const instructions = sections
  .flatMap((text) => text.split(/\r?\n/))
  .filter((line) => line.trim() && !line.includes(placeholder))
  .map(digest);
const tools = Object.create(null);
for (const group of [standard, direct, deferred]) {
  for (const t of projectOpenAITools(group).tools) {
    const fn = prepareOpenAIFunctionTool(
      t.name,
      t.description,
      normalizeOpenAIStrictToolParameters(t.parameters, false, {}),
      false,
    ).completions.function;
    const signature = digest(JSON.stringify([fn.description, fn.parameters], sortedKeys));
    const variants = (tools[fn.name] ??= []);
    if (!variants.includes(signature)) variants.push(signature);
  }
}
console.log(JSON.stringify({ revision, instructions: [...new Set(instructions)], tools }, null, 2));

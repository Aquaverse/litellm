import { HeartPulse, ShieldEllipsis } from "lucide-react";
import { rolesWithCapability } from "@/utils/capabilities";

export const guardrailUsageNav = [
  {
    key: "guardrails-monitor",
    page: "guardrails-monitor",
    label: "shell.nav.items.guardrailsMonitor",
    icon: <HeartPulse strokeWidth={1.75} />,
    roles: rolesWithCapability("viewGuardrailUsage"),
  },
  {
    key: "qwen-usage",
    page: "qwen-usage",
    label: "shell.nav.items.qwenUsage",
    icon: <ShieldEllipsis strokeWidth={1.75} />,
    roles: rolesWithCapability("viewGuardrailUsage"),
  },
];

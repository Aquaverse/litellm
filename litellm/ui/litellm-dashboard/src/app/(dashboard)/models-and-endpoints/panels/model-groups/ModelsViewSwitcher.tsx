"use client";

import { Layers, List } from "lucide-react";
import { useTranslation } from "react-i18next";
import { cn } from "@/lib/cva.config";
import AllModelsPanel from "../AllModelsPanel";
import ModelGroupsPanel from "./ModelGroupsPanel";
import { useModelsView } from "./useModelsView";

const views = [
  { id: "models", icon: Layers, label: "modelsAndEndpoints.page.tabs.models" },
  { id: "deployments", icon: List, label: "modelsAndEndpoints.groups.deploymentView" },
] as const;

export default function ModelsViewSwitcher() {
  const { t } = useTranslation();
  const { view, switchView } = useModelsView();
  const grouped = view === "models";
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="group"
          aria-label={t("modelsAndEndpoints.groups.view")}
          className="inline-flex rounded-lg bg-muted p-1"
        >
          {views.map(({ id, icon: Icon, label }) => (
            <button
              key={id}
              type="button"
              aria-pressed={view === id}
              onClick={() => switchView(id)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:ring-2 focus-visible:ring-ring",
                view === id ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
              )}
            >
              <Icon aria-hidden className="size-4" />
              {t(label)}
            </button>
          ))}
        </div>
        <p className="text-sm text-muted-foreground">
          {grouped ? t("modelsAndEndpoints.groups.modelHint") : t("modelsAndEndpoints.groups.deploymentHint")}
        </p>
      </div>
      {grouped ? <ModelGroupsPanel /> : <AllModelsPanel />}
    </div>
  );
}

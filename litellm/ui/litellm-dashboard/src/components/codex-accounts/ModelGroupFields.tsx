import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import { Input } from "@/components/ui/input";
import type { components } from "@/lib/http/schema";

type Group = components["schemas"]["CodexGroup"];

const DEFAULT_UPSTREAM_MODEL = "chatgpt/gpt-6.3-astra";

export function useModelGroup(groups: Group[] | undefined) {
  const [groupName, setGroupName] = useState("");
  const [model, setModel] = useState("");
  const existing = groups?.find((group) => group.model_name === groupName.trim());
  const group = existing ?? { model_name: groupName.trim(), model };

  function fillDefaultModel() {
    if (!existing && group.model_name && !model.trim()) setModel(DEFAULT_UPSTREAM_MODEL);
  }

  return { group, groupName, setGroupName, setModel, locked: Boolean(existing), fillDefaultModel };
}

type Props = {
  fields: ReturnType<typeof useModelGroup>;
  groups: Group[];
  linked?: string[];
  disabled: boolean;
};

export function ModelGroupFields({ fields, groups, linked = [], disabled }: Props) {
  const { t } = useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });
  const listId = useId();
  const { group, groupName, setGroupName, setModel, locked, fillDefaultModel } = fields;
  return (
    <div className="grid gap-4">
      <label className="grid gap-1.5 font-medium">
        {t("group")}
        <Input
          list={listId}
          autoComplete="off"
          placeholder="my-codex"
          disabled={disabled}
          value={groupName}
          onChange={(event) => setGroupName(event.target.value)}
          onBlur={fillDefaultModel}
        />
      </label>
      <datalist id={listId}>
        {groups
          .filter((g) => !linked.includes(g.model_name))
          .map((g) => (
            <option key={g.model_name + g.model} value={g.model_name}>
              {g.model}
            </option>
          ))}
      </datalist>
      <label className="grid gap-1.5 font-medium">
        {t("model")}
        <Input
          placeholder={DEFAULT_UPSTREAM_MODEL}
          value={group.model}
          disabled={disabled || locked}
          onChange={(event) => setModel(event.target.value)}
        />
      </label>
      <p className="text-muted-foreground">{t("hint")}</p>
    </div>
  );
}

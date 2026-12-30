import { parseAsInteger, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useEffect } from "react";
import { useLocalStorage } from "usehooks-ts";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

const viewNames = ["models", "deployments"] as const;
type View = (typeof viewNames)[number];

export const PERSONAL_TEAM_VALUE = "personal";
export const sharedFilters = {
  model_search: parseAsString.withDefault(""),
  filter_team: parseAsString.withDefault(PERSONAL_TEAM_VALUE),
};

const viewParams = {
  model_view: parseAsStringLiteral(viewNames),
  tab: parseAsString,
  group_search: parseAsString,
  model_search: sharedFilters.model_search,
  model_group: parseAsString,
  access_group: parseAsString,
  status: parseAsString,
  sort_by: parseAsString,
  page: parseAsInteger,
};

export function useModelsView() {
  const { userId } = useAuthorized();
  const [preferred, setPreferred] = useLocalStorage<View>(`litellm:models:view:${userId}`, "models");
  const [params, setParams] = useQueryStates(viewParams);
  const legacyGroup = params.tab === "model-groups" || params.group_search !== null;
  const deploymentLink = [params.model_group, params.access_group, params.status, params.sort_by, params.page].some(
    Boolean,
  );
  const defaultView = deploymentLink || preferred === "deployments" ? "deployments" : "models";
  const view = legacyGroup ? "models" : params.model_view ?? defaultView;

  useEffect(() => {
    if (!legacyGroup) {
      if (deploymentLink && !params.model_view) void setParams({ model_view: "deployments" });
      return;
    }
    const migrated = {
      tab: null,
      group_search: null,
      model_search: params.group_search ?? params.model_search,
      model_view: "models" as const,
      page: null,
    };
    void setParams(migrated);
  }, [legacyGroup, deploymentLink, params.group_search, params.model_search, params.model_view, setParams]);

  function switchView(next: View) {
    if (next === view) return;
    setPreferred(next);
    void setParams({ model_view: next, page: null });
  }

  return { view, switchView };
}

import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { PERSONAL_TEAM_VALUE } from "./useModelsView";

export interface ModelsTableTeamOption {
  value: string;
  label: string;
}

export function useModelsTeams() {
  const { t } = useTranslation();
  const { data: teams, isLoading: isLoadingTeams } = useTeams();
  const teamOptions = useMemo(
    () => [
      { value: PERSONAL_TEAM_VALUE, label: t("modelsAndEndpoints.allModelsTab.personalTeam") },
      ...(teams ?? [])
        .filter((team) => team.team_id)
        .map((team) => ({ value: team.team_id, label: team.team_alias || team.team_id })),
    ],
    [teams, t],
  );
  return { teams, teamOptions, isLoadingTeams };
}

interface ModelsTeamSelectProps {
  selectedTeamValue: string;
  teamOptions: ModelsTableTeamOption[];
  onTeamChange: (value: string) => void;
  isLoadingTeams: boolean;
}

export function ModelsTeamSelect({
  selectedTeamValue,
  teamOptions,
  onTeamChange,
  isLoadingTeams,
}: ModelsTeamSelectProps) {
  const { t } = useTranslation();
  const selectedTeamLabel =
    teamOptions.find((option) => option.value === selectedTeamValue)?.label ?? teamOptions[0]?.label ?? "";

  return (
    <Select value={selectedTeamValue} onValueChange={(value) => onTeamChange(String(value))}>
      <SelectTrigger
        size="sm"
        aria-label={t("modelsAndEndpoints.allModelsTable.currentTeam")}
        data-testid="models-team-select"
        className="max-w-64 gap-2"
      >
        <span className="text-muted-foreground">{t("modelsAndEndpoints.allModelsTable.team")}</span>
        <span className="truncate font-medium">{selectedTeamLabel}</span>
      </SelectTrigger>
      <SelectContent>
        {teamOptions.map((option) => (
          <SelectItem key={option.value} value={option.value} disabled={isLoadingTeams} className="[&>div]:min-w-0">
            <span data-slot="select-item-label" className="min-w-0 truncate" title={option.label}>
              {option.label}
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

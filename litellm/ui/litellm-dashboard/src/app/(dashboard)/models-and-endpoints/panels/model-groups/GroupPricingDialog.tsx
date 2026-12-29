import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { modelKeys } from "@/app/(dashboard)/hooks/models/useModels";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { modelPatchUpdateCall, type Team } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { toast } from "@/lib/toast";
import { canModifyModel } from "@/utils/modelPermissions";
import { editableDeploymentIds, groupPrice, samePricingGroup, tokenPricePatch } from "./groupPricing";
import type { ModelGroup } from "./modelGroups";

const money = (amount: number | null) => (amount == null ? "–" : "$" + amount);

export function GroupPricingButton({ group, onOpen }: { group: ModelGroup; onOpen: (key: string) => void }) {
  const { t } = useTranslation();
  const price = groupPrice(group);
  return (
    <div className="flex items-center justify-between gap-3">
      <div className="tabular-nums">
        {price.mixedPrices
          ? t("modelsAndEndpoints.groups.pricing.mixed")
          : `${money(price.input)} / ${money(price.output)}`}
        {price.mixedSettings && (
          <div className="text-xs text-amber-700 dark:text-amber-400">
            {t("modelsAndEndpoints.groups.pricing.different")}
          </div>
        )}
      </div>
      <Button
        type="button"
        variant="outline"
        size="xs"
        onClick={() => onOpen(group.key)}
        aria-label={t("modelsAndEndpoints.groups.pricing.title", { name: group.name })}
      >
        {t("modelsAndEndpoints.groups.pricing.action")} <ChevronRight aria-hidden />
      </Button>
    </div>
  );
}

interface Props {
  group: ModelGroup;
  teams: Team[] | null;
  labels: ReadonlyMap<string, string>;
  refreshGroup: () => Promise<ModelGroup | undefined>;
  onClose: () => void;
}

function DeploymentPrices({
  group,
  labels,
  price,
  failed,
}: Pick<Props, "group" | "labels"> & {
  price: ReturnType<typeof groupPrice>;
  failed: string[];
}) {
  const { t } = useTranslation();
  const sources: Record<string, string> = {
    custom: t("modelPricingSummary.customPricing"),
    partial: t("modelsAndEndpoints.groups.pricing.partial"),
    default: t("modelsAndEndpoints.groups.pricing.default"),
  };
  return (
    <div className="max-h-[38dvh] min-w-0 overflow-auto rounded-md border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>{t("modelsAndEndpoints.groups.pricing.deployment")}</TableHead>
            <TableHead>{t("modelsAndEndpoints.groups.pricing.base")}</TableHead>
            <TableHead>{t("modelsAndEndpoints.groups.pricing.source")}</TableHead>
            <TableHead className="text-right">{t("modelsAndEndpoints.groups.pricing.input")}</TableHead>
            <TableHead className="text-right">{t("modelsAndEndpoints.groups.pricing.output")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {group.deployments.map((deployment, index) => {
            const id = deployment.model_info?.id ?? "";
            const account = labels.get(id) || deployment.litellm_params?.litellm_credential_name;
            const row = price.rows[index];
            return (
              <TableRow key={id || index}>
                <TableCell>
                  <div className="max-w-52 truncate" title={id}>
                    {account || id || "–"}
                  </div>
                  <div className="text-xs text-muted-foreground">{deployment.litellm_params?.model}</div>
                  {failed.includes(id) && (
                    <span className="text-xs text-destructive">{t("modelsAndEndpoints.groups.pricing.failed")}</span>
                  )}
                </TableCell>
                <TableCell>{row.base || t("modelsAndEndpoints.groups.pricing.auto")}</TableCell>
                <TableCell>{sources[row.source]}</TableCell>
                <TableCell className="text-right tabular-nums">{money(row.input)}</TableCell>
                <TableCell className="text-right tabular-nums">{money(row.output)}</TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}

function PricingHeader({ group, teams }: Pick<Props, "group" | "teams">) {
  const { t } = useTranslation();
  const team = teams?.find((item) => item.team_id === group.teamId);
  return (
    <DialogHeader>
      <DialogTitle className="mr-7 break-all">
        {t("modelsAndEndpoints.groups.pricing.title", { name: group.name })}
      </DialogTitle>
      <DialogDescription>
        {team?.team_alias ?? group.teamId ?? t("modelsAndEndpoints.allModelsTab.personalTeam")}
        {" · "}
        {t("modelsAndEndpoints.groups.deploymentCount", { count: group.deployments.length })}
        {" · "}
        {t("modelsAndEndpoints.groups.pricing.unit")}
      </DialogDescription>
    </DialogHeader>
  );
}

export function GroupPricingDialog({ group, teams, labels, refreshGroup, onClose }: Props) {
  const { t } = useTranslation();
  const { userId, userRole, isViewOnly, accessToken } = useAuthorized();
  const queryClient = useQueryClient();
  const price = groupPrice(group);
  const [input, setInput] = useState(String(price.input ?? ""));
  const [output, setOutput] = useState(String(price.output ?? ""));
  const [reset, setReset] = useState(false);
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState<string[]>([]);
  const ids = editableDeploymentIds(group);
  const canEdit = canModifyModel({ userID: userId, userRole, isViewOnly }, teams, {
    teamId: group.teamId,
    isDbModel: ids.length > 0,
  });
  const patch = tokenPricePatch(input, output, reset);
  const invalidPrices = !patch && Boolean(input && output);
  const targets = failed.length ? ids.filter((id) => failed.includes(id)) : ids;

  const applyLabel = failed.length
    ? t("modelsAndEndpoints.groups.pricing.retry")
    : t("modelsAndEndpoints.groups.pricing.apply", { count: targets.length });

  async function save() {
    if (!accessToken || !canEdit || !patch) return;
    if (saving || !targets.length) return;
    setSaving(true);
    try {
      if (!samePricingGroup(group, await refreshGroup())) {
        toast.warning(t("modelsAndEndpoints.groups.pricing.refresh"));
        onClose();
        return;
      }
      const errors: string[] = [];
      for (const id of targets) {
        try {
          await modelPatchUpdateCall(accessToken, patch, id);
        } catch {
          errors.push(id);
        }
      }
      await queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
      setFailed(errors);
      if (errors.length === 0) {
        toast.success(t("modelsAndEndpoints.groups.pricing.saved", { name: group.name }));
        onClose();
      }
    } finally {
      setSaving(false);
    }
  }

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !saving) onClose();
      }}
    >
      <DialogContent className="max-h-[90dvh] gap-4 overflow-y-auto sm:max-w-2xl" showCloseButton={!saving}>
        <PricingHeader group={group} teams={teams} />
        <DeploymentPrices group={group} labels={labels} price={price} failed={failed} />
        {canEdit ? (
          <fieldset className="space-y-3" disabled={saving || failed.length > 0}>
            <legend className="mb-1 font-medium">{t("modelsAndEndpoints.groups.pricing.set")}</legend>
            <p className="text-xs text-muted-foreground">{t("modelsAndEndpoints.groups.pricing.scope")}</p>
            <div className="grid grid-cols-2 gap-3">
              <Label className="grid gap-2">
                {t("modelInfoEditForm.fields.inputCost.label")}
                <Input
                  type="number"
                  min="0"
                  step="any"
                  required
                  disabled={reset}
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                />
              </Label>
              <Label className="grid gap-2">
                {t("modelInfoEditForm.fields.outputCost.label")}
                <Input
                  type="number"
                  min="0"
                  step="any"
                  required
                  disabled={reset}
                  value={output}
                  onChange={(e) => setOutput(e.target.value)}
                />
              </Label>
            </div>
            {invalidPrices && (
              <p role="alert" className="text-destructive">
                {t("modelInfoEditForm.validation.priceNonNegative")}
              </p>
            )}
            {(price.hasOverrides || reset) && (
              <Label>
                <Checkbox checked={reset} onCheckedChange={setReset} disabled={saving || failed.length > 0} />
                {t("modelsAndEndpoints.groups.pricing.reset")}
              </Label>
            )}
          </fieldset>
        ) : (
          <p className="text-muted-foreground">{t("modelsAndEndpoints.groups.pricing.readonly")}</p>
        )}
        {failed.length > 0 && (
          <p role="alert" className="text-destructive">
            {t("modelsAndEndpoints.groups.pricing.failure", { failed: failed.length, total: group.deployments.length })}
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" disabled={saving} onClick={onClose}>
            {t("ui.dialog.footerClose")}
          </Button>
          {canEdit && (
            <Button disabled={saving || !patch || !targets.length} onClick={save}>
              {saving ? t("modelsAndEndpoints.groups.pricing.saving") : applyLabel}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

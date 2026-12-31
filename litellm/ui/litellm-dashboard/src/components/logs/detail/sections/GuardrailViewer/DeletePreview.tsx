import { apiClient } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Trash2 } from "lucide-react";
import { type ReactNode, useState } from "react";
import { useTranslation } from "react-i18next";

type PreviewActionsProps = {
  kind: "text" | "images";
  identifier: string;
  accessToken: string;
  loading: boolean;
  onDeleted: () => void;
  children: ReactNode;
};

export function PreviewActions({ kind, identifier, accessToken, loading, onDeleted, children }: PreviewActionsProps) {
  const { t } = useTranslation();
  const [state, setState] = useState<"idle" | "confirm" | "pending" | "failed" | "deleted">("idle");
  const label = t(`logs.detail.guardrails.deletePreview.${kind}`);
  const remove = async () => {
    setState("pending");
    try {
      await apiClient.delete<void>(`/spend/logs/pii-preview/${kind}/${identifier}`, { accessToken, redirect: "error" });
      onDeleted();
      setState("deleted");
    } catch {
      setState("failed");
    }
  };

  if (state === "deleted") return <p role="status">{t("logs.detail.guardrails.deletePreview.done")}</p>;
  const pending = state === "pending";
  return (
    <div className="flex flex-wrap items-center gap-2">
      {state === "idle" ? (
        <>
          {children}
          <Button type="button" variant="ghost" size="sm" disabled={loading} onClick={() => setState("confirm")}>
            <Trash2 aria-hidden />
            {label}
          </Button>
        </>
      ) : (
        <>
          <span>{t(`logs.detail.guardrails.deletePreview.confirm.${kind}`)}</span>
          <Button type="button" variant="outline" size="sm" disabled={pending} onClick={() => setState("idle")}>
            {t("logs.detail.guardrails.deletePreview.cancel")}
          </Button>
          <Button type="button" variant="destructive" size="sm" disabled={pending} onClick={remove}>
            {t("logs.detail.guardrails.deletePreview.remove")}
          </Button>
          {state === "failed" && <p role="alert">{t("logs.detail.guardrails.deletePreview.failed")}</p>}
        </>
      )}
    </div>
  );
}

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button } from "@/components/ui/button";
import { apiClient } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { Eye, EyeOff } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import { PreviewActions } from "./DeletePreview";

const originalSchema = z.object({ parts: z.array(z.string()).min(1) });

export function OriginalTextForLog({ entries }: { entries: ReadonlyArray<Record<string, unknown>> }) {
  const identifier = entries.find(
    (entry) =>
      entry?.guardrail_provider === "local_presidio" && entry.guardrail_mode === "pre_call" && entry.original_text_id,
  )?.original_text_id;
  return typeof identifier === "string" ? <OriginalTextPreview key={identifier} identifier={identifier} /> : null;
}

export function OriginalTextPreview({ identifier }: { identifier: string }) {
  const { t } = useTranslation();
  const { userRole, isViewOnly, accessToken } = useAuthorized();
  const [parts, setParts] = useState<string[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<"denied" | "unavailable" | null>(null);
  if (userRole !== "Admin" || isViewOnly || !accessToken || !z.uuid().safeParse(identifier).success) return null;

  const toggle = async () => {
    if (parts) {
      setParts(null);
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const response = await apiClient.get<unknown>(`/spend/logs/original-text/${identifier}`, {
        accessToken,
        headers: { "Cache-Control": "no-store" },
        redirect: "error",
      });
      setParts(originalSchema.parse(response).parts);
    } catch (reason) {
      setError(reason instanceof ApiError && [401, 403].includes(reason.status) ? "denied" : "unavailable");
    } finally {
      setLoading(false);
    }
  };

  const action = parts ? t("logs.detail.guardrails.originalText.hide") : t("logs.detail.guardrails.originalText.show");
  return (
    <section className="mb-6 space-y-2 text-sm">
      <PreviewActions
        kind="text"
        identifier={identifier}
        accessToken={accessToken}
        loading={loading}
        onDeleted={() => {
          setParts(null);
          setError(null);
        }}
      >
        <Button type="button" variant="outline" size="sm" disabled={loading} aria-expanded={!!parts} onClick={toggle}>
          {parts ? <EyeOff aria-hidden /> : <Eye aria-hidden />}
          {loading ? t("logs.detail.guardrails.originalText.loading") : action}
        </Button>
      </PreviewActions>
      {error && <p role="alert">{t(`logs.detail.guardrails.originalText.${error}`)}</p>}
      {parts && (
        <div className="max-h-72 overflow-auto rounded-md border border-border bg-muted p-3">
          {parts.map((text, index) => (
            <pre className="whitespace-pre-wrap break-words font-mono text-sm" key={index}>
              {text}
            </pre>
          ))}
        </div>
      )}
    </section>
  );
}

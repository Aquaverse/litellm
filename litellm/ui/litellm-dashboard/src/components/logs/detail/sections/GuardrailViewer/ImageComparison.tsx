import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { apiClient } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import { PreviewActions } from "./DeletePreview";

const pagesSchema = z.array(z.object({ original: z.string(), processed: z.string() })).min(1);
const sides = ["original", "processed"] as const;
type Pages = z.infer<typeof pagesSchema>;

const BlockedImage = ({ image }: { image: Blob }) => {
  const { t } = useTranslation();
  const imageRef = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const element = imageRef.current;
    if (!element) return;
    const url = URL.createObjectURL(image);
    element.src = url;
    return () => URL.revokeObjectURL(url);
  }, [image]);
  return (
    <img
      ref={imageRef}
      className="mt-3 max-w-full rounded-md border border-border"
      alt={t("logs.detail.guardrails.comparison.blocked")}
    />
  );
};

const ImageComparison = ({ identifier, blocked = false }: { identifier: string; blocked?: boolean }) => {
  const { t } = useTranslation();
  const { userRole, isViewOnly, accessToken } = useAuthorized();
  const [preview, setPreview] = useState<Pages | Blob | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<"unavailable" | "denied" | null>(null);
  if (userRole !== "Admin" || isViewOnly || !accessToken || !z.uuid().safeParse(identifier).success) return null;

  const toggle = async () => {
    if (preview) {
      setPreview(null);
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const path = `/spend/logs/image-comparison/${identifier}`;
      const options = { accessToken, headers: { "Cache-Control": "no-store" }, redirect: "error" } as const;
      if (blocked) {
        const image = await apiClient.getBlob(path, options);
        if (image.type !== "image/png") throw new Error("Unexpected image format");
        setPreview(image);
      } else {
        const response = await apiClient.get<{ pages: unknown }>(path, options);
        setPreview(pagesSchema.parse(response.pages));
      }
    } catch (reason) {
      setError(reason instanceof ApiError && [401, 403].includes(reason.status) ? "denied" : "unavailable");
    } finally {
      setLoading(false);
    }
  };

  const open = blocked
    ? t("logs.detail.guardrails.comparison.openBlocked")
    : t("logs.detail.guardrails.comparison.open");
  const action = preview ? t("logs.detail.guardrails.comparison.close") : open;
  const pages = Array.isArray(preview) ? preview : null;
  return (
    <section className="mb-3 text-sm">
      <PreviewActions
        kind="images"
        identifier={identifier}
        accessToken={accessToken}
        loading={loading}
        onDeleted={() => {
          setPreview(null);
          setError(null);
        }}
      >
        <button
          type="button"
          disabled={loading}
          aria-expanded={!!preview}
          onClick={toggle}
          className="rounded-md border border-border bg-background px-3 py-2 font-medium text-foreground hover:bg-muted"
        >
          {loading ? t("logs.detail.guardrails.comparison.loading") : action}
        </button>
      </PreviewActions>
      {error && <p role="alert">{t(`logs.detail.guardrails.comparison.${error}`)}</p>}
      {preview instanceof Blob && <BlockedImage image={preview} />}
      {pages?.map((page, index) => (
        <div className="mt-3 grid gap-3 sm:grid-cols-2" key={index}>
          {sides.map((side) => {
            const label = t(`logs.detail.guardrails.comparison.${side}`);
            return (
              <figure key={side} className="min-w-0">
                <figcaption className="mb-1 font-medium">{label}</figcaption>
                <img
                  className="w-full rounded-md border border-border"
                  src={`data:image/png;base64,${page[side]}`}
                  alt={label}
                />
              </figure>
            );
          })}
        </div>
      ))}
    </section>
  );
};

export default ImageComparison;

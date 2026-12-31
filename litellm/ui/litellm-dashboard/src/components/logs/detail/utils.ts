import type { TFunction } from "i18next";
import type { LogEntry } from "../types";

export const readMetaString = (metadata: Record<string, unknown> | undefined, key: string): string | undefined => {
  const value = metadata?.[key];
  return typeof value === "string" && value !== "" ? value : undefined;
};

/**
 * Utility functions for LogDetailsDrawer component.
 * These functions handle data formatting, validation, and guardrail calculations.
 */

export type SessionLogSortMode = "duration" | "start_time";

type SortableSessionLog = { startTime: string; endTime: string; request_duration_ms?: number };

const durationMs = (row: SortableSessionLog): number =>
  row.request_duration_ms ?? Date.parse(row.endTime) - Date.parse(row.startTime);

export function sortSessionLogs<T extends SortableSessionLog>(rows: T[], mode: SessionLogSortMode): T[] {
  if (mode === "start_time") {
    return [...rows].sort((a, b) => new Date(a.startTime).getTime() - new Date(b.startTime).getTime());
  }
  return [...rows].sort((a, b) => durationMs(b) - durationMs(a));
}

/**
 * Formats data for display. If input is a string, attempts to parse as JSON.
 * @param input - Data to format (string or object)
 * @returns Parsed JSON object or original input
 */
export function formatData(input: any) {
  if (typeof input === "string") {
    try {
      return JSON.parse(input);
    } catch {
      return input;
    }
  }
  return input;
}

/**
 * Checks if messages array/object contains data.
 * @param messages - Messages to check
 * @returns True if messages exist and have content
 */
export function checkHasMessages(messages: any): boolean {
  if (!messages) return false;
  if (Array.isArray(messages)) return messages.length > 0;
  if (typeof messages === "object") return Object.keys(messages).length > 0;
  return false;
}

/**
 * Checks if response object contains data.
 * @param response - Response to check
 * @returns True if response exists and has content
 */
export function checkHasResponse(response: any): boolean {
  if (!response) return false;
  return Object.keys(formatData(response)).length > 0;
}

/**
 * Normalizes guardrail information into an array.
 * @param guardrailInfo - Guardrail data (may be array, object, or null)
 * @returns Array of guardrail entries
 */
export function normalizeGuardrailEntries(guardrailInfo: any): any[] {
  if (Array.isArray(guardrailInfo)) return guardrailInfo;
  if (guardrailInfo) return [guardrailInfo];
  return [];
}

const credentialCategories = new Set([
  "LOGIN_ACCOUNT",
  "PUBLIC_KEY",
  "PRIVATE_KEY",
  "PASSWORD",
  "API_KEY",
  "SECRET",
  "JWT",
  "OTP",
  "CVV_CVC",
  "PIN",
  "RECOVERY_CODE",
]);

export function getCredentialBlock(metadata: LogEntry["metadata"], status = readMetaString(metadata, "status")) {
  if (!metadata || (status !== "failure" && status !== "blocked")) return null;
  const error = metadata.error_information;
  if (error?.error_code !== "422" && error?.error_code !== 422) return null;
  if (error.error_message !== "422: attachment_credential" && error.error_message !== "attachment_credential")
    return null;

  const entries = normalizeGuardrailEntries(metadata.guardrail_information);
  const block = entries.find(
    (entry) =>
      entry?.guardrail_provider === "local_presidio" &&
      entry.guardrail_mode === "pre_call" &&
      entry.guardrail_status === "guardrail_intervened",
  );
  const legacy =
    entries.length === 0 &&
    error.error_class === "HTTPException" &&
    Array.isArray(metadata.applied_guardrails) &&
    metadata.applied_guardrails.includes("local-pii");
  if (!block && !legacy) return null;

  const categories: unknown[] = Array.isArray(block?.violation_categories) ? block.violation_categories : [];
  const method = readMetaString(block, "detection_method");
  return {
    localOcr: method?.split("+").includes("local_ocr") ?? false,
    categories: categories.filter(
      (value): value is string => typeof value === "string" && credentialCategories.has(value),
    ),
    imageId: readMetaString(block, "image_comparison_id"),
  };
}

export type CredentialBlock = NonNullable<ReturnType<typeof getCredentialBlock>>;

export function getRequestOutcome(log: Pick<LogEntry, "status" | "metadata">) {
  const status = (log.status || readMetaString(log.metadata, "status"))?.toLowerCase();
  if (status !== "failure" && status !== "blocked") return { status: "success", credentialBlock: null } as const;

  const credentialBlock = getCredentialBlock(log.metadata, status);
  const blocked =
    status === "blocked" ||
    credentialBlock !== null ||
    normalizeGuardrailEntries(log.metadata?.guardrail_information).some(
      (entry) => entry?.guardrail_status === "guardrail_intervened" && entry.guardrail_action === "BLOCK",
    );
  return { status: blocked ? "blocked" : "failure", credentialBlock } as const;
}

/**
 * Calculates total number of masked entities across all guardrail entries.
 * @param entries - Array of guardrail entries
 * @returns Total count of masked entities
 */
export function calculateTotalMaskedEntities(entries: any[]): number {
  return entries.reduce((sum, entry) => {
    const maskedCounts = entry?.masked_entity_count;
    if (!maskedCounts) return sum;
    return (
      sum +
      Object.values(maskedCounts).reduce<number>((acc, count) => (typeof count === "number" ? acc + count : acc), 0)
    );
  }, 0);
}

/**
 * Gets a display label for guardrail(s).
 * @param entries - Array of guardrail entries
 * @returns Display string for guardrail label
 */
export function getGuardrailLabel(entries: any[], t: TFunction): string {
  if (entries.length === 0) return "-";
  if (entries.length === 1) return entries[0]?.guardrail_name ?? "-";
  return t("logs.detail.guardrailLabel.count", { count: entries.length });
}

/**
 * Checks if vector store data exists in metadata.
 * @param metadata - Metadata object to check
 * @returns True if vector store data exists and is non-empty
 */
export function checkHasVectorStoreData(metadata: Record<string, any>): boolean {
  return (
    metadata.vector_store_request_metadata &&
    Array.isArray(metadata.vector_store_request_metadata) &&
    metadata.vector_store_request_metadata.length > 0
  );
}

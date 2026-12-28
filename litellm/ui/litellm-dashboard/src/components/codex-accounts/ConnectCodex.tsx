"use client";

import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Copy, ExternalLink, KeyRound } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { isProxyAdminRole } from "@/utils/roles";
import { Spinner } from "@/components/ui/spinner";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { ModelGroupFields, useModelGroup } from "./ModelGroupFields";

type Group = components["schemas"]["CodexGroup"];
type Challenge = components["schemas"]["CodexChallenge"];

type Target = Pick<components["schemas"]["CodexAccountView"], "id" | "email">;

function accountLabel(target: Target | undefined, group: Group) {
  return target?.email || target?.id.slice(0, 8) || group.model_name;
}

function canStartLogin(target: Target | undefined, group: Group, starting: boolean) {
  return !starting && Boolean(target || (group.model_name.trim() && group.model.trim()));
}

function DeviceCodeHelp({ expanded, generate }: { expanded: boolean; generate: string }) {
  const { t } = useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });
  return (
    <details open={expanded} className="rounded-lg border bg-muted/30 px-3 py-2">
      <summary className="cursor-pointer font-medium">{t("deviceHelp")}</summary>
      <ol className="mt-2 list-decimal space-y-2 pl-5 text-muted-foreground">
        <li>
          <Trans
            i18nKey="modelsAndEndpoints.codex.securitySettings"
            components={{
              settings: (
                <a
                  href="https://chatgpt.com/#settings/Security"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-foreground underline underline-offset-2"
                />
              ),
            }}
          />
        </li>
        <li>
          <Trans
            i18nKey="modelsAndEndpoints.codex.enableDeviceCode"
            components={{ setting: <strong className="font-medium text-foreground" /> }}
          />
        </li>
        <li>{t("retryLogin", { generate, verify: t("verify") })}</li>
      </ol>
    </details>
  );
}

function Enrollment({ target }: { target?: Target }) {
  const { t } = useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });
  const query = useQueryClient();
  const targetId = target?.id;
  const [groups, setGroups] = useState<Group[]>();
  const fields = useModelGroup(groups);
  const { group, setGroupName } = fields;
  const [challenge, setChallenge] = useState<Challenge>();
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [connected, setConnected] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (targetId) return;
    const controller = new AbortController();
    backgroundFetchClient
      .GET("/codex/accounts/groups", { signal: controller.signal })
      .then(({ data }) => {
        if (!data) return;
        setGroups(data);
        if (data.length === 1) setGroupName(data[0].model_name);
      })
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setError(e instanceof ApiError ? e.message : t("failed"));
      });
    return () => controller.abort();
  }, [t, targetId, setGroupName]);

  useEffect(() => {
    if (!challenge || starting) return;
    const controller = new AbortController();
    const { session, interval, expires_in } = challenge;
    const deadline = Date.now() + expires_in * 1000;
    async function poll() {
      try {
        if (Date.now() >= deadline) throw new Error(t("expired"));
        const { data } = await backgroundFetchClient.POST("/codex/accounts/poll", {
          body: { session },
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        if (data?.status === "connected") {
          setConnected(true);
          setChallenge(undefined);
          void query.invalidateQueries({ queryKey: ["models", "list"] });
          void query.invalidateQueries({ queryKey: ["codex-accounts"] });
        } else {
          timer = window.setTimeout(poll, interval * 1000);
        }
      } catch (e) {
        if (controller.signal.aborted) return;
        setChallenge(undefined);
        if (targetId && e instanceof ApiError && e.status === 409) {
          setError(t("mismatch"));
          return;
        }
        const message = e instanceof Error ? e.message : t("failed");
        setError(e instanceof ApiError && e.status === 410 ? t("expired") : message);
      }
    }
    let timer = window.setTimeout(poll, interval * 1000);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [challenge, query, starting, t, targetId]);

  const start = async () => {
    setStarting(true);
    setCopied(false);
    setError("");
    try {
      const { data } = target
        ? await backgroundFetchClient.POST("/codex/accounts/{account_id}/reauthorize", {
            params: { path: { account_id: target.id } },
          })
        : await backgroundFetchClient.POST("/codex/accounts/start", { body: group });
      if (data) setChallenge(data);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : t("failed"));
    } finally {
      setStarting(false);
    }
  };

  const name = accountLabel(target, group);
  const ready = Boolean(target || groups);
  const editing = !connected && !challenge;
  const showActions = ready && !connected;
  const action = challenge
    ? { label: t("regenerate"), variant: "outline" as const }
    : { label: t("generate"), variant: "default" as const };
  const description = () => {
    if (connected) return target ? t("renewed", { name }) : t("saved", { name });
    if (challenge) return t("instructions", { minutes: Math.ceil(challenge.expires_in / 60) });
    return target ? t("sameAccount", { name }) : t("summary");
  };

  return (
    <>
      <DialogHeader>
        <DialogTitle>{target ? t("renew") : t("title")}</DialogTitle>
        <DialogDescription>{description()}</DialogDescription>
      </DialogHeader>
      {connected && (
        <div role="status" className="flex items-center gap-2 rounded-lg bg-muted p-3">
          <CheckCircle2 className="size-5 text-emerald-600" />
          {t("success")}
        </div>
      )}
      {challenge && (
        <div className="grid gap-4">
          <div className="flex items-center justify-between gap-2 rounded-lg border bg-muted/50 px-4 py-3">
            <code className="select-all text-xl font-semibold tracking-widest">{challenge.user_code}</code>
            <Button
              variant="outline"
              size="sm"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(challenge.user_code);
                  setCopied(true);
                } catch {
                  setError(t("copyFailed"));
                }
              }}
            >
              <Copy />
              {copied ? t("copied") : t("copy")}
            </Button>
          </div>
          <a
            href="https://auth.openai.com/codex/device"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-center gap-2 rounded-md bg-primary px-3 py-2 font-medium text-primary-foreground hover:bg-primary/90"
          >
            {t("verify")} <ExternalLink className="size-4" />
          </a>
          <p className="text-muted-foreground">{t("warning")}</p>
          <div role="status" className="flex items-center gap-2">
            <Spinner />
            {t("waiting", { name })}
          </div>
        </div>
      )}
      {editing && groups && <ModelGroupFields fields={fields} groups={groups} disabled={starting} />}
      {showActions && <DeviceCodeHelp expanded={Boolean(challenge || error)} generate={action.label} />}
      {!ready && !error && <Spinner />}
      {error && (
        <p role="alert" className="text-destructive">
          {error}
        </p>
      )}
      <DialogFooter>
        <DialogClose render={<Button variant="outline" />}>{connected ? t("done") : t("cancel")}</DialogClose>
        {showActions && (
          <Button variant={action.variant} onClick={start} disabled={!canStartLogin(target, group, starting)}>
            {starting && <Spinner />}
            {action.label}
          </Button>
        )}
      </DialogFooter>
    </>
  );
}

type Props = { role: string; readOnly: boolean; controlPlane: boolean };
export default function ConnectCodex({ role, readOnly, controlPlane }: Props) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  if (readOnly || controlPlane || !isProxyAdminRole(role)) return null;
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger render={<Button variant="outline" />}>
        <KeyRound />
        {t("modelsAndEndpoints.codex.title")}
      </DialogTrigger>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto">{open && <Enrollment />}</DialogContent>
    </Dialog>
  );
}

export function ReauthorizeCodex({ target, disabled }: { target: Target; disabled: boolean }) {
  const { t } = useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger disabled={disabled} render={<Button variant="ghost" size="sm" />}>
        <KeyRound />
        {t("renew")}
      </DialogTrigger>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto">
        {open && <Enrollment target={target} />}
      </DialogContent>
    </Dialog>
  );
}

"use client";

import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Copy, ExternalLink, KeyRound } from "lucide-react";
import { useTranslation } from "react-i18next";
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
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";

type Group = components["schemas"]["CodexGroup"];
type Challenge = components["schemas"]["CodexChallenge"];

type Target = Pick<components["schemas"]["CodexAccountView"], "id" | "email">;

const DEFAULT_UPSTREAM_MODEL = "chatgpt/gpt-6.3-astra";

function useModelGroup(groups: Group[] | undefined) {
  const [groupName, setGroupName] = useState("");
  const [model, setModel] = useState("");
  const existing = groups?.find((group) => group.model_name === groupName.trim());
  const group = existing ?? { model_name: groupName.trim(), model };

  function fillDefaultModel() {
    if (!existing && group.model_name && !model.trim()) setModel(DEFAULT_UPSTREAM_MODEL);
  }

  return { group, groupName, setGroupName, setModel, locked: Boolean(existing), fillDefaultModel };
}

function accountLabel(target: Target | undefined, group: Group) {
  return target?.email || target?.id.slice(0, 8) || group.model_name;
}

function canStartLogin(target: Target | undefined, group: Group) {
  return Boolean(target || (group.model_name.trim() && group.model.trim()));
}

function Enrollment({ target }: { target?: Target }) {
  const { t } = useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });
  const query = useQueryClient();
  const targetId = target?.id;
  const [groups, setGroups] = useState<Group[]>();
  const { group, groupName, setGroupName, setModel, locked, fillDefaultModel } = useModelGroup(groups);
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
    if (!challenge) return;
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
  }, [challenge, query, t, targetId]);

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
      {editing && groups && (
        <div className="grid gap-4">
          <label className="grid gap-1.5 font-medium">
            {t("group")}
            <Input
              list="codex-groups"
              autoComplete="off"
              placeholder="my-codex"
              disabled={starting}
              value={groupName}
              onChange={(event) => setGroupName(event.target.value)}
              onBlur={fillDefaultModel}
            />
            <datalist id="codex-groups">
              {groups.map((g) => (
                <option key={g.model_name + g.model} value={g.model_name}>
                  {g.model}
                </option>
              ))}
            </datalist>
          </label>
          <label className="grid gap-1.5 font-medium">
            {t("model")}
            <Input
              placeholder={DEFAULT_UPSTREAM_MODEL}
              value={group.model}
              disabled={starting || locked}
              onChange={(event) => setModel(event.target.value)}
            />
          </label>
          <p className="text-muted-foreground">{t("hint")}</p>
        </div>
      )}
      {!ready && !error && <Spinner />}
      {error && (
        <p role="alert" className="text-destructive">
          {error}
        </p>
      )}
      <DialogFooter>
        <DialogClose render={<Button variant="outline" />}>{connected ? t("done") : t("cancel")}</DialogClose>
        {ready && editing && (
          <Button onClick={start} disabled={starting || !canStartLogin(target, group)}>
            {starting && <Spinner />}
            {t("generate")}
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
      <DialogContent>{open && <Enrollment />}</DialogContent>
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
      <DialogContent>{open && <Enrollment target={target} />}</DialogContent>
    </Dialog>
  );
}

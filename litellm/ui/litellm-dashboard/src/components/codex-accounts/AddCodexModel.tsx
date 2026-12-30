"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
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
import { Spinner } from "@/components/ui/spinner";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";
import { ModelGroupFields, useModelGroup } from "./ModelGroupFields";

type Account = components["schemas"]["CodexAccountView"];
const useLabels = () => useTranslation(undefined, { keyPrefix: "modelsAndEndpoints.codex" });

const groupOptions = {
  queryFn: async ({ signal }: { signal: AbortSignal }) =>
    (await backgroundFetchClient.GET("/codex/accounts/groups", { signal })).data ?? [],
  gcTime: 0,
  retry: false,
};

function AddModelForm({ account, close }: { account: Account; close: () => void }) {
  const { t } = useLabels();
  const client = useQueryClient();
  const groups = useQuery({
    queryKey: ["codex-accounts", "groups", account.id],
    ...groupOptions,
  });
  const fields = useModelGroup(groups.data);
  const { group } = fields;
  const duplicate = account.groups.includes(group.model_name);
  const add = useMutation({
    mutationFn: async () => {
      await backgroundFetchClient.POST("/codex/accounts/{account_id}/groups", {
        params: { path: { account_id: account.id } },
        body: group,
      });
    },
    onSuccess: () => {
      close();
      void client.invalidateQueries({ queryKey: ["models", "list"] });
      void client.invalidateQueries({ queryKey: ["codex-accounts"] });
    },
  });
  const error = groups.error || add.error;
  const ready = Boolean(groups.data && group.model_name && group.model.trim());
  return (
    <>
      <DialogHeader>
        <DialogTitle>{t("addModel")}</DialogTitle>
        <DialogDescription>{t("reuse", { name: account.email || account.id.slice(0, 8) })}</DialogDescription>
      </DialogHeader>
      {groups.isLoading && <Spinner />}
      {groups.data && (
        <ModelGroupFields fields={fields} groups={groups.data} linked={account.groups} disabled={add.isPending} />
      )}
      {duplicate && (
        <p role="alert" className="text-destructive">
          {t("alreadyLinked")}
        </p>
      )}
      {error && (
        <p role="alert" className="text-destructive">
          {error instanceof ApiError ? error.message : t("failed")}
        </p>
      )}
      <DialogFooter>
        <DialogClose render={<Button variant="outline" />}>{t("cancel")}</DialogClose>
        <Button onClick={() => add.mutate()} disabled={!ready || duplicate || add.isPending}>
          {add.isPending && <Spinner />}
          {t("addModel")}
        </Button>
      </DialogFooter>
    </>
  );
}

export default function AddCodexModel({ account }: { account: Account }) {
  const { t } = useLabels();
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger render={<Button size="xs" variant="link" className="px-0" />}>
        <Plus />
        {t("addModel")}
      </DialogTrigger>
      <DialogContent>{open && <AddModelForm account={account} close={() => setOpen(false)} />}</DialogContent>
    </Dialog>
  );
}

SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_CodexState" (
    "key" TEXT NOT NULL,
    "value" TEXT NOT NULL,
    "expires_at" TIMESTAMPTZ NOT NULL,
    CONSTRAINT "LiteLLM_CodexState_pkey" PRIMARY KEY ("key")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_CodexState_expires_at_idx" ON "LiteLLM_CodexState" ("expires_at");

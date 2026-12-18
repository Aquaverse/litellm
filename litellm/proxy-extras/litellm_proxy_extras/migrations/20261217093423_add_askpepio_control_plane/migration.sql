SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "AskPepio_AdminGrant" (
    "grant_id" TEXT NOT NULL,
    "issuer" TEXT NOT NULL,
    "subject" TEXT NOT NULL,
    "litellm_user_id" TEXT NOT NULL,
    "role" TEXT NOT NULL,
    "scopes" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    "status" TEXT NOT NULL DEFAULT 'active',
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AskPepio_AdminGrant_pkey" PRIMARY KEY ("grant_id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "AskPepio_AdminGrant_litellm_user_id_key" ON "AskPepio_AdminGrant" ("litellm_user_id");

CREATE UNIQUE INDEX IF NOT EXISTS "AskPepio_AdminGrant_issuer_subject_key" ON "AskPepio_AdminGrant" ("issuer", "subject");

CREATE TABLE IF NOT EXISTS "AskPepio_MgmtSession" (
    "token_hash" TEXT NOT NULL,
    "jti" TEXT NOT NULL,
    "client_id" TEXT NOT NULL,
    "issuer" TEXT NOT NULL,
    "subject" TEXT NOT NULL,
    "litellm_user_id" TEXT NOT NULL,
    "sid" TEXT NOT NULL,
    "org_id" TEXT,
    "target_type" TEXT,
    "target_org_id" TEXT,
    "member_id" TEXT,
    "instance_id" TEXT,
    "scopes" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    "is_revocation_marker" BOOLEAN NOT NULL DEFAULT false,
    "expires_at" TIMESTAMP(3) NOT NULL,
    "revoked_at" TIMESTAMP(3),
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AskPepio_MgmtSession_pkey" PRIMARY KEY ("token_hash")
);

CREATE INDEX IF NOT EXISTS "AskPepio_MgmtSession_issuer_subject_sid_idx" ON "AskPepio_MgmtSession" ("issuer", "subject", "sid");

CREATE INDEX IF NOT EXISTS "AskPepio_MgmtSession_expires_at_idx" ON "AskPepio_MgmtSession" ("expires_at");

CREATE TABLE IF NOT EXISTS "AskPepio_InstanceKeyBinding" (
    "binding_id" TEXT NOT NULL,
    "org_id" TEXT NOT NULL,
    "member_id" TEXT NOT NULL,
    "instance_id" TEXT NOT NULL,
    "key_id" TEXT NOT NULL,
    "binding_version" INTEGER NOT NULL,
    "is_current" BOOLEAN NOT NULL DEFAULT true,
    "status" TEXT NOT NULL DEFAULT 'active',
    "block_reason" TEXT,
    "team_id" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AskPepio_InstanceKeyBinding_pkey" PRIMARY KEY ("binding_id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "AskPepio_InstanceKeyBinding_key_id_key" ON "AskPepio_InstanceKeyBinding" ("key_id");

CREATE UNIQUE INDEX IF NOT EXISTS "AskPepio_InstanceKeyBinding_org_id_member_id_instance_id_bi_key" ON "AskPepio_InstanceKeyBinding" ("org_id", "member_id", "instance_id", "binding_version");

CREATE INDEX IF NOT EXISTS "AskPepio_InstanceKeyBinding_org_id_member_id_instance_id_is_idx" ON "AskPepio_InstanceKeyBinding" ("org_id", "member_id", "instance_id", "is_current");

CREATE INDEX IF NOT EXISTS "AskPepio_InstanceKeyBinding_org_id_key_id_idx" ON "AskPepio_InstanceKeyBinding" ("org_id", "key_id");

CREATE TABLE IF NOT EXISTS "AskPepio_Operation" (
    "id" TEXT NOT NULL,
    "caller" TEXT NOT NULL,
    "org_id" TEXT NOT NULL DEFAULT '',
    "action" TEXT NOT NULL,
    "operation_id" TEXT NOT NULL,
    "request_digest" TEXT NOT NULL,
    "status" TEXT NOT NULL,
    "http_status" INTEGER,
    "response_summary" JSONB,
    "error_code" TEXT,
    "error_message" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "AskPepio_Operation_pkey" PRIMARY KEY ("id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "AskPepio_Operation_caller_org_id_action_operation_id_key" ON "AskPepio_Operation" ("caller", "org_id", "action", "operation_id");

CREATE INDEX IF NOT EXISTS "AskPepio_Operation_operation_id_idx" ON "AskPepio_Operation" ("operation_id");

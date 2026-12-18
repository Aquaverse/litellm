SET LOCAL lock_timeout = '10s';
CREATE TABLE "AskPepio_GatewayRevision" (
    org_id TEXT NOT NULL, resource TEXT NOT NULL, version INTEGER NOT NULL,
    operation_id TEXT NOT NULL, actor TEXT NOT NULL, payload JSONB NOT NULL,
    created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (org_id, resource, version)
);
CREATE UNIQUE INDEX "AskPepio_GatewayRevision_org_id_operation_id_key"
ON "AskPepio_GatewayRevision"(org_id, operation_id);

CREATE TABLE "AskPepio_GatewayContext" (
    context_id TEXT PRIMARY KEY, org_id TEXT NOT NULL, member_id TEXT NOT NULL,
    instance_id TEXT NOT NULL, agent_id TEXT NOT NULL, request_id TEXT NOT NULL,
    run_id TEXT, source JSONB NOT NULL, expires_at TIMESTAMP(3) NOT NULL
);
CREATE UNIQUE INDEX "AskPepio_GatewayContext_org_id_request_id_key" ON "AskPepio_GatewayContext"(org_id, request_id);
CREATE INDEX "AskPepio_GatewayContext_org_id_run_id_idx" ON "AskPepio_GatewayContext"(org_id, run_id);

CREATE TABLE "AskPepio_GatewayCall" (
    call_id TEXT PRIMARY KEY, org_id TEXT NOT NULL, member_id TEXT NOT NULL,
    instance_id TEXT NOT NULL, agent_id TEXT, run_id TEXT, request_id TEXT NOT NULL,
    model TEXT NOT NULL, created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status TEXT NOT NULL, reserved BIGINT NOT NULL, amount BIGINT,
    snapshot JSONB NOT NULL, audit JSONB NOT NULL, usage JSONB
);
CREATE UNIQUE INDEX "AskPepio_GatewayCall_org_id_request_id_key" ON "AskPepio_GatewayCall"(org_id, request_id);
CREATE INDEX "AskPepio_GatewayCall_org_id_created_at_idx" ON "AskPepio_GatewayCall"(org_id, created_at);
CREATE INDEX "AskPepio_GatewayCall_org_id_run_id_idx" ON "AskPepio_GatewayCall"(org_id, run_id);
CREATE INDEX "AskPepio_GatewayCall_org_id_status_idx" ON "AskPepio_GatewayCall"(org_id, status);

SET LOCAL lock_timeout = '10s';

CREATE TABLE "AskPepio_ReportCoverage" (
    org_id TEXT PRIMARY KEY, started_at TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE "AskPepio_DailySummary" (
    org_id TEXT NOT NULL, day DATE NOT NULL, member_id TEXT NOT NULL, instance_id TEXT NOT NULL, model TEXT NOT NULL,
    calls BIGINT NOT NULL, input_tokens BIGINT NOT NULL, output_tokens BIGINT NOT NULL, total_tokens BIGINT NOT NULL,
    unknown_split BIGINT NOT NULL, charged BIGINT NOT NULL, pending BIGINT NOT NULL,
    settled_micros BIGINT NOT NULL, reserved_micros BIGINT NOT NULL,
    PRIMARY KEY (org_id, day, member_id, instance_id, model)
);

CREATE FUNCTION askpepio_tokens(s "LiteLLM_SpendLogs") RETURNS "AskPepio_DailySummary"
LANGUAGE sql STABLE AS $$
    SELECT s.organization_id, (s."startTime" + interval '8 hours')::date,
           coalesce(b.member_id, s."user", ''), coalesce(b.instance_id, ''), coalesce(nullif(s.model_group,''),s.model),
           1::bigint, s.prompt_tokens::bigint, s.completion_tokens::bigint, s.total_tokens::bigint,
           (s.total_tokens > 0 AND s.prompt_tokens = 0 AND s.completion_tokens = 0)::int::bigint,
           0::bigint, 0::bigint, 0::bigint, 0::bigint
    FROM (SELECT 1) t LEFT JOIN "AskPepio_InstanceKeyBinding" b ON b.org_id=s.organization_id AND b.key_id=s.api_key
$$;

CREATE FUNCTION askpepio_cost(c "AskPepio_GatewayCall") RETURNS "AskPepio_DailySummary"
LANGUAGE sql IMMUTABLE AS $$
    SELECT c.org_id, (c.created_at + interval '8 hours')::date, c.member_id, c.instance_id, c.model,
           0::bigint, 0::bigint, 0::bigint, 0::bigint, 0::bigint,
           (c.status='settled' AND c.amount IS NOT NULL)::int::bigint,
           (c.status IN ('pending','unpriced'))::int::bigint,
           CASE WHEN c.status='settled' THEN coalesce(c.amount,0) ELSE 0 END,
           CASE WHEN c.status IN ('pending','unpriced') THEN c.reserved ELSE 0 END
$$;

CREATE FUNCTION askpepio_change_day(d "AskPepio_DailySummary", direction int) RETURNS void
LANGUAGE sql AS $$
    INSERT INTO "AskPepio_DailySummary" AS a VALUES (
        d.org_id,d.day,d.member_id,d.instance_id,d.model,
        d.calls*direction,d.input_tokens*direction,d.output_tokens*direction,d.total_tokens*direction,
        d.unknown_split*direction,d.charged*direction,d.pending*direction,
        d.settled_micros*direction,d.reserved_micros*direction
    ) ON CONFLICT (org_id,day,member_id,instance_id,model) DO UPDATE SET
        calls=a.calls+excluded.calls, input_tokens=a.input_tokens+excluded.input_tokens,
        output_tokens=a.output_tokens+excluded.output_tokens, total_tokens=a.total_tokens+excluded.total_tokens,
        unknown_split=a.unknown_split+excluded.unknown_split, charged=a.charged+excluded.charged,
        pending=a.pending+excluded.pending, settled_micros=a.settled_micros+excluded.settled_micros,
        reserved_micros=a.reserved_micros+excluded.reserved_micros
$$;

CREATE FUNCTION askpepio_tracking(tenant text) RETURNS boolean LANGUAGE plpgsql AS $$
BEGIN
    IF tenant IS NULL OR tenant='' THEN RETURN false; END IF;
    IF EXISTS (SELECT 1 FROM "AskPepio_ReportCoverage" WHERE org_id=tenant) THEN RETURN true; END IF;
    -- Only initialization needs to serialize a snapshot with previously untracked writers.
    PERFORM pg_advisory_xact_lock_shared(185227, hashtext(tenant));
    RETURN EXISTS (SELECT 1 FROM "AskPepio_ReportCoverage" WHERE org_id=tenant);
END
$$;

CREATE FUNCTION askpepio_collect_usage() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' AND askpepio_tracking(OLD.organization_id) THEN
        PERFORM askpepio_change_day(askpepio_tokens(OLD),-1);
    END IF;
    IF askpepio_tracking(NEW.organization_id) THEN
        PERFORM askpepio_change_day(askpepio_tokens(NEW),1);
    END IF;
    RETURN NULL;
END
$$;

CREATE FUNCTION askpepio_collect_cost() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' AND askpepio_tracking(OLD.org_id) THEN
        PERFORM askpepio_change_day(askpepio_cost(OLD),-1);
    END IF;
    IF askpepio_tracking(NEW.org_id) THEN
        PERFORM askpepio_change_day(askpepio_cost(NEW),1);
    END IF;
    RETURN NULL;
END
$$;

CREATE TRIGGER askpepio_spend_daily AFTER INSERT OR UPDATE OF
    organization_id, "startTime", api_key, "user", model_group, model, total_tokens, prompt_tokens, completion_tokens
    ON "LiteLLM_SpendLogs" FOR EACH ROW EXECUTE PROCEDURE askpepio_collect_usage();

CREATE TRIGGER askpepio_cost_daily AFTER INSERT OR UPDATE OF
    org_id, created_at, member_id, instance_id, model, status, amount, reserved
    ON "AskPepio_GatewayCall" FOR EACH ROW EXECUTE PROCEDURE askpepio_collect_cost();

CREATE FUNCTION askpepio_start_reporting(tenant text) RETURNS timestamptz LANGUAGE plpgsql AS $$
DECLARE
    started timestamptz;
BEGIN
    SELECT started_at INTO started FROM "AskPepio_ReportCoverage" WHERE org_id=tenant;
    IF FOUND THEN RETURN started; END IF;
    PERFORM pg_advisory_xact_lock(185227, hashtext(tenant));
    SELECT started_at INTO started FROM "AskPepio_ReportCoverage" WHERE org_id=tenant;
    IF FOUND THEN RETURN started; END IF;
    INSERT INTO "AskPepio_DailySummary"
    SELECT d.org_id,d.day,d.member_id,d.instance_id,d.model,
           sum(d.calls), sum(d.input_tokens), sum(d.output_tokens), sum(d.total_tokens), sum(d.unknown_split),
           sum(d.charged), sum(d.pending), sum(d.settled_micros), sum(d.reserved_micros)
    FROM (
        SELECT t.* FROM "LiteLLM_SpendLogs" s CROSS JOIN LATERAL askpepio_tokens(s) t WHERE s.organization_id=tenant
        UNION ALL
        SELECT k.* FROM "AskPepio_GatewayCall" c CROSS JOIN LATERAL askpepio_cost(c) k WHERE c.org_id=tenant
    ) d GROUP BY 1,2,3,4,5;
    INSERT INTO "AskPepio_ReportCoverage"(org_id) VALUES(tenant) RETURNING started_at INTO started;
    RETURN started;
END
$$;

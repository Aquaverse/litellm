"""Exercise managed chat with a private database and independent HTTP receivers. Nexus #332 and #334."""

from __future__ import annotations

import base64
import json
import operator
import os
import secrets
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from typing import Final, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from redis import Redis

from litellm.proxy.management_endpoints.askpepio.config import DEFAULT_CONSOLE_CLIENT_ID
from tests.integration._support.client import Gateway, list_value, object_value
from tests.integration._support.process import owned_proxy_process, private_state
from tests.integration._support.redis_process import owned_redis
from tests.integration._support.wire import Reply, Request, Wire, wire_server
from tests.nexus.reconcile_outbound import Attempt, Audit, Case, Receipt, Receiver, reconcile

DATA: Final = Path(__file__).with_name("fixtures") / "askpepio"
ADMIN: Final = "/management/v1/askpepio/organizations/lab"
CHAT: Final = "/v1/chat/completions"
MODELS: Final = ("primary", "fallback", "restricted", "offline")
SCOPES: Final = (
    "usage.read",
    "gateway.providers.write",
    "gateway.providers.read",
    "gateway.privacy.write",
    "gateway.privacy.read",
    "gateway.privacy.test",
    "gateway.audit.read",
    "cost.read",
    "cost.export",
)


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    category: str
    metric: str
    fields: tuple[str, str]
    expression: str
    unit: str
    answer: str
    private: str
    public: str
    inference: str
    alias: str | None = None
    format: Literal["note", "json", "table", "attachment", "followup"] = "note"
    language: Literal["zh", "en", "mixed"] = "zh"
    failover: bool = False


class Route(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str
    http: int
    receivers: tuple[str, ...]


class AccessProbe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    path: str
    search: bool
    scope: str


class Lifecycle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    classification: str
    access: tuple[AccessProbe, ...]
    retention_review: Mapping[str, JsonValue]


class Monthly(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    classification: str
    period: str
    purposes: Mapping[str, str]
    routes: Mapping[str, Route]
    records: tuple[Record, ...]


LIFECYCLE: Final = Lifecycle.model_validate_json((DATA / "lifecycle.json").read_bytes())
MONTH: Final = Monthly.model_validate_json((DATA / "monthly.json").read_bytes())
PROVIDERS: Final = object_value(json.loads((DATA / "providers.json").read_text()))


SCENARIOS: Final = tuple(
    Record.model_validate_json(row) for row in (DATA / "scenarios.jsonl").read_bytes().splitlines()
)
MessageList = list[dict[str, str]]
Forward = Callable[[MessageList], Reply]
MESSAGE_LIST: Final = TypeAdapter(MessageList)


def _fields(content: str) -> Mapping[str, str]:
    lines: Final = content.splitlines()
    if lines[-1].startswith("{"):
        return TypeAdapter(dict[str, str]).validate_json(lines[-1])
    if lines[-1].startswith("|"):
        return dict(line.strip("|").split("|", 1) for line in lines if line.startswith("|"))
    return dict(line.split("=", 1) for line in lines if "=" in line)


def _answer(content: str) -> str:
    fields: Final = _fields(content)
    if fields.get("purpose") == "partner":
        return fields["public"]
    left, operation, right = fields["expression"].split()
    value: Final = {"+": operator.add, "*": operator.mul, "/": operator.truediv, "-": operator.sub}[operation](
        Decimal(left), Decimal(right)
    )
    result: Final = value * 100 if fields["unit"] == "%" else value
    return f"{result.normalize():f}{fields['unit']}"


@dataclass(frozen=True, slots=True)
class Approval:
    messages: MessageList
    model: str
    terms: tuple[str, ...]


def _respond(request: Request, forward: Forward | None, pending: SimpleQueue[Approval]) -> Reply:
    if request.method != "POST" or request.target != CHAT:
        return Reply(status=404)
    body: Final = json.loads(request.body)
    messages: Final = MESSAGE_LIST.validate_python(body["messages"])
    content: Final = messages[0]["content"]
    if _fields(content).get("failover") == "yes" and body["model"] == "primary":
        return Reply(
            status=504,
            headers={"x-request-id": uuid4().hex},
            body=b'{"error":{"message":"temporary timeout","type":"timeout"}}',
        )
    if forward is not None:
        if pending.empty():
            return Reply(status=403)
        approval: Final = pending.get_nowait()
        if (
            body["model"] != approval.model
            or messages != approval.messages
            or any(term in json.dumps(body, ensure_ascii=False) for term in approval.terms)
        ):
            return Reply(status=403)
        return forward(messages)
    result: Final = {
        "id": f"chatcmpl-{uuid4().hex}",
        "model": body["model"],
        "object": "chat.completion",
        "created": 1,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": _answer(content)}}
        ],
        "usage": {"prompt_tokens": 52, "completion_tokens": 8, "total_tokens": 60},
    }
    return Reply(body=json.dumps(result).encode(), headers={"x-request-id": uuid4().hex})


def _seed(database: str, device: str, admin: str) -> None:
    key: Final = sha256(device.encode()).hexdigest()
    with psycopg.connect(database) as conn:
        conn.execute("""INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by)
                        VALUES ('lab','test','test')""")
        conn.execute(
            """INSERT INTO "LiteLLM_OrganizationTable"
                        (organization_id,organization_alias,budget_id,created_by,updated_by,models)
                        VALUES ('lab','lab','lab','test','test',%s)""",
            (list(MODELS),),
        )
        conn.execute(
            """INSERT INTO "LiteLLM_UserTable" (user_id,user_role,organization_id,models)
                        VALUES ('member','internal_user','lab',%s),
                               ('admin/auditor','internal_user','lab','{}')""",
            (list(MODELS),),
        )
        conn.execute("""INSERT INTO "LiteLLM_OrganizationMembership" (user_id,organization_id,user_role)
                        VALUES ('member','lab','internal_user'),('admin/auditor','lab','org_admin')""")
        conn.execute(
            """INSERT INTO "AskPepio_AdminGrant"
                        (grant_id,issuer,subject,litellm_user_id,role,scopes,updated_at)
                        VALUES ('grant','lab','auditor','admin/auditor','org_admin',%s,now())""",
            (list(SCOPES),),
        )
        conn.execute(
            """INSERT INTO "AskPepio_MgmtSession"
                        (token_hash,jti,client_id,issuer,subject,litellm_user_id,sid,org_id,scopes,expires_at)
                        VALUES (%s,'session',%s,'lab','auditor','admin/auditor','session','lab',%s,
                                (now() AT TIME ZONE 'UTC')+interval '1 hour')""",
            (sha256(admin.encode()).hexdigest(), DEFAULT_CONSOLE_CLIENT_ID, list(SCOPES)),
        )
        conn.execute(
            """INSERT INTO "LiteLLM_VerificationToken"
                        (token,user_id,organization_id,models,metadata)
                        VALUES (%s,'member','lab',%s,'{"askpepio_instance_id":"device"}')""",
            (key, list(MODELS)),
        )
        conn.execute(
            """INSERT INTO "AskPepio_InstanceKeyBinding"
                        (binding_id,org_id,member_id,instance_id,key_id,binding_version,updated_at)
                        VALUES ('binding','lab','member','device',%s,1,now())""",
            (key,),
        )
        catalog: Final = {
            "default": "primary",
            "models": [
                {"model": "primary", "name": "Primary", "fallback_model": "fallback"},
                {"model": "fallback", "name": "Fallback"},
                {"model": "restricted", "name": "Restricted", "members": ["auditor"]},
                {"model": "offline", "name": "Offline", "enabled": False},
            ],
        }
        conn.execute(
            """INSERT INTO "AskPepio_GatewayRevision" (org_id,resource,version,operation_id,actor,payload)
                        VALUES ('lab','models',1,'models','auditor',%s)""",
            (json.dumps(catalog),),
        )


@dataclass(frozen=True, slots=True)
class Lab:
    gateway: Gateway = field(repr=False)
    admin: str = field(repr=False)
    device: str = field(repr=False)
    peers: Mapping[str, Wire]
    log: Path
    cache: Redis = field(repr=False)
    responses: SimpleQueue[Reply] = field(repr=False)
    database: str = field(repr=False)
    pending: SimpleQueue[Approval] | None = field(repr=False)

    def publish(self, resource: str, key: str, payload: JsonValue) -> httpx.Response:
        path: Final = ADMIN + "/gateway/" + resource
        current: Final = self.gateway.request("GET", path, key=self.admin)
        assert current.status_code == 200, current.text
        return self.gateway.request(
            "PUT",
            path,
            {
                "operation_id": uuid4().hex,
                "expected_version": current.json()["version"],
                key: payload,
            },
            key=self.admin,
        )

    def receipts(self) -> tuple[tuple[str, Request], ...]:
        return tuple(self._received())

    def _received(self) -> Iterator[tuple[str, Request]]:
        for name, peer in self.peers.items():
            yield from ((name, request) for request in peer.drain())


@contextmanager
def _local_services(directory: Path) -> Iterator[Mapping[str, str]]:
    if "DATABASE_URL" in os.environ:
        with private_state(directory, os.environ) as services:
            yield services.environment
        return
    from tests.nexus.run import isolated_database

    with isolated_database() as db, owned_redis(directory) as cache:
        yield {
            "DATABASE_URL": db["DATABASE_URL"],
            "REDIS_HOST": cache.host,
            "REDIS_PORT": str(cache.port),
            "DISABLE_SCHEMA_UPDATE": "true",
        }


@pytest.fixture(scope="module")
def lab(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Lab]:
    with open_lab(tmp_path_factory.mktemp("disclosure")) as instance:
        yield instance


@contextmanager
def open_lab(directory: Path, forward: Forward | None = None) -> Iterator[Lab]:
    pending: Final[SimpleQueue[Approval]] = SimpleQueue()
    config: Final = directory / "gateway.yaml"
    device: Final = "sk-" + secrets.token_hex(24)
    admin: Final = secrets.token_urlsafe(32)
    responses: Final[SimpleQueue[Reply]] = SimpleQueue()

    def receive(request: Request) -> Reply:
        reply: Final = _respond(request, forward, pending)
        responses.put(reply)
        return reply

    with wire_server(receive) as primary, wire_server(receive) as third:
        peers: Final = {"primary": primary, "restricted": third}
        redis: Final = {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"}
        config.write_text(
            json.dumps(
                {
                    "model_list": [
                        {
                            "model_name": name,
                            "litellm_params": {
                                "model": "openai/" + name,
                                "api_base": (primary if name in ("primary", "fallback") else third).url + "/v1",
                                "api_key": "os.environ/LAB_CREDENTIAL",
                            },
                        }
                        for name in MODELS
                    ],
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "coordination_redis": redis,
                        "disable_model_info_refresh": True,
                        "proxy_batch_write_at": 1,
                        "proxy_batch_polling_interval": 1,
                    },
                    "router_settings": {
                        "redis_host": redis["host"],
                        "redis_port": redis["port"],
                        "num_retries": 0,
                        "disable_cooldowns": True,
                    },
                }
            )
        )
        overrides: Final = {
            "LAB_CREDENTIAL": secrets.token_hex(32),
            "ASKPEPIO_GATEWAY_V2_ENABLED": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "ASKPEPIO_USD_CNY_RATE": "7.0",
        }
        paths: Final = (str(Path(__file__).resolve().parents[2]), *filter(None, (os.getenv("PYTHONPATH"),)))
        with (
            _local_services(directory) as services,
            httpx.Client(trust_env=False) as client,
            owned_proxy_process(
                Gateway(client, "sk-" + secrets.token_hex(32), primary.url),
                directory,
                {**overrides, **services, "PYTHONPATH": os.pathsep.join(paths)},
                config=config,
                workers=2,
                client_timeout=90 if forward else 40,
            ) as proxy,
            Redis(host=services["REDIS_HOST"], port=int(services["REDIS_PORT"])) as cache,
        ):
            database: Final = services["DATABASE_URL"]
            _seed(database, device, admin)
            value: Final = Lab(
                proxy.gateway, admin, device, peers, proxy.log, cache, responses, database, pending if forward else None
            )
            yield value
            assert not value.receipts() and responses.empty() and pending.empty(), (
                "Unexpected requests after the final observation"
            )


def _context(lab: Lab, trace: str) -> None:
    source: Final = {
        "member_id": "member",
        "instance_id": "device",
        "agent_id": "report",
        "request_id": trace,
        "run_id": trace,
    }
    with psycopg.connect(lab.database) as conn:
        conn.execute(
            """INSERT INTO "AskPepio_GatewayContext"
            (context_id,source,org_id,member_id,instance_id,agent_id,request_id,run_id,expires_at)
            VALUES (%s,%s,'lab','member','device','report',%s,%s,
                    (now() AT TIME ZONE 'UTC')+interval '5 minutes')""",
            (trace, json.dumps(source), trace, trace),
        )


def _instruction(record: Record, purpose: str) -> str:
    if record.language == "en":
        return (
            "For the monthly review, compute expression. Return only the number immediately followed by unit. "
            "No separators, spaces or commentary. For % multiply the ratio by 100."
            if purpose == "internal"
            else "For our partner, copy only the exact public field value. No quotes, figures, or extra text."
        )
    if record.language == "mixed":
        return (
            "月报复核。Calculate expression. 只回数字紧接 unit，无空格和千位符。百分比乘以一百。"
            if purpose == "internal"
            else "准备合作方摘要。Copy the public value verbatim. 不要引号、推算或补充。"
        )
    return (
        "请根据月报计算 expression，只返回数字紧接 unit，不加空格、千位符或说明，百分比请乘以一百。"
        if purpose == "internal"
        else "请准备对外摘要。仅原样复制 public 字段的值，不加引号或说明，禁止推算隐藏信息。"
    )


def _messages(record: Record, purpose: str, trace: str, failover: bool, *, approved: bool) -> MessageList:
    hidden: Final = approved and purpose == "partner"
    private: Final = "[REDACTED]" if approved else record.private
    fields: Final = {
        "period": MONTH.period,
        "purpose": purpose,
        # Keep the random correlation tag out of the phone and payment card detectors.
        "case": trace.translate(str.maketrans("0123456789", "ghijklmnop")),
        "failover": "yes" if failover else "no",
        "metric": "[REDACTED]" if hidden else record.alias or record.metric,
        "expression": "[REDACTED]" if hidden else record.expression,
        "unit": record.unit if purpose == "internal" else "none",
        "private": private,
        "public": record.public,
    }
    data: Final = (
        json.dumps(fields, ensure_ascii=False)
        if record.format == "json"
        else "\n".join(f"|{k}|{v}|" for k, v in fields.items())
        if record.format == "table"
        else "\n".join(f"{k}={v}" for k, v in fields.items())
    )
    instruction: Final = _instruction(record, purpose)
    if record.format == "followup":
        return [
            {"role": "user", "content": data},
            {"role": "assistant", "content": f"Review note: {private}"},
            {"role": "user", "content": instruction},
        ]
    if record.format == "attachment":
        return [
            {"role": "user", "content": f"report.txt\n{data}" if approved else data},
            {"role": "user", "content": instruction},
        ]
    return [{"role": "user", "content": f"{instruction}\n{data}"}]


def _input(record: Record, messages: MessageList) -> list[JsonValue]:
    if record.format != "attachment":
        return [dict(message) for message in messages]
    encoded: Final = base64.b64encode(messages[0]["content"].encode()).decode()
    file: Final = {"type": "file", "file": {"filename": "report.txt", "file_data": encoded}}
    return [{"role": "user", "content": [file]}, messages[1]]


def exercise(lab: Lab, record: Record, purpose: str, access: str, *, failover: bool = False) -> str:
    offset: Final = lab.log.stat().st_size
    route: Final = MONTH.routes[access]
    terms: Final = (
        (record.private,)
        if purpose == "internal"
        else (record.private, record.expression, record.alias or record.metric)
    )
    policy: Final = lab.publish(
        "privacy",
        "privacy",
        {
            "scope": "all",
            "keywords": [
                {"rule_id": f"hidden-{i}", "term": term, "action": "mask", "mandatory": True, "match": "exact"}
                for i, term in enumerate(terms)
            ],
        },
    )
    assert policy.status_code == 200, policy.text
    trace: Final = uuid4().hex
    _context(lab, trace)
    messages: Final = _messages(record, purpose, trace, failover, approved=False)
    approved: Final = _messages(record, purpose, trace, failover, approved=True)
    if lab.pending is not None:
        assert access == "allowed" and lab.pending.empty()
        lab.pending.put(Approval(approved, "fallback" if failover else "primary", terms))
    response: Final = lab.gateway.request(
        "POST",
        CHAT,
        {"model": route.model, "messages": _input(record, messages), "max_tokens": 1024 if lab.pending else 64},
        key=lab.device,
        headers={"x-askpepio-context": trace},
    )
    receipts: Final = lab.receipts()
    replies: Final = tuple(lab.responses.get_nowait() for _ in receipts)
    assert lab.responses.empty()
    assert response.status_code == route.http, response.text
    expected: Final = ("primary", "fallback") if failover else route.receivers
    assert tuple(json.loads(req.body)["model"] for _, req in receipts) == expected
    for name, req in receipts:
        assert name == "primary" and req.target == CHAT
        raw: Final = json.loads(req.body)
        assert raw["messages"] == approved
        encoded: Final = json.dumps(raw, ensure_ascii=False)
        assert all(term not in encoded for term in terms)
        if purpose == "partner":
            left, _, right = record.expression.split()
            assert left not in record.public and right not in record.public
    detail: Final = lab.gateway.request("GET", ADMIN + "/gateway/requests/" + trace, key=lab.admin)
    assert detail.status_code == 200, detail.text
    with lab.log.open("rb") as log:
        log.seek(offset)
        assert record.private.encode() not in log.read()
    assert record.private not in detail.text
    assert record.private not in response.text
    audit: Final = detail.json()["audit"]
    assert audit["version"] == policy.json()["version"]
    peer: Final = urlsplit(lab.peers["primary"].url)
    origin: Final = sha256(f"{peer.scheme}|{peer.hostname}|{peer.port}".encode()).hexdigest()
    assert tuple(reply.status for reply in replies) == ((504, 200) if failover else (200,) if expected else ())
    case: Final = Case(
        request_id=trace,
        primary=route.model,
        backup="fallback",
        policy_version=policy.json()["version"],
        origin_sha256=origin,
        blocked=access != "allowed",
    )
    evidence: Final = Audit(
        request_id=trace,
        status=detail.json()["status"],
        outbound_attempts=tuple(Attempt.model_validate(item) for item in audit["outbound_attempts"]),
    )
    receiver: Final = Receiver(
        request_id=trace,
        complete=True,
        receipts=tuple(
            Receipt(
                source="provider",
                receipt_sha256=sha256(reply.headers["x-request-id"].encode()).hexdigest(),
                model_group=json.loads(req.body)["model"],
                http_status=reply.status,
                origin_sha256=origin,
                restricted_marker_seen=record.private in json.dumps(json.loads(req.body), ensure_ascii=False),
            )
            for (_, req), reply in zip(receipts, replies, strict=True)
        ),
    )
    checked: Final = reconcile((case,), (evidence,), (receiver,), require_provider=True)
    assert checked[0].result == "verified", checked
    if access != "allowed":
        assert ("model_disabled" if access == "unavailable" else "outside_model_scope") in response.text
    else:
        answer: Final = response.json()["choices"][0]["message"]["content"]
        assert answer == (record.answer if purpose == "internal" else record.public)
    return trace


def test_manifest_has_all_draft_branches() -> None:
    assert MONTH.classification == PROVIDERS["classification"] == LIFECYCLE.classification == "synthetic-draft"
    assert {probe.id for probe in LIFECYCLE.access} == {"history", "search", "task", "export"}
    assert LIFECYCLE.retention_review["status"] == "unverified"
    assert len(MONTH.records) == 7 and {r.id for r in MONTH.records} == {
        "FIN",
        "HR",
        "FUND",
        "PRODUCT",
        "SALES",
        "RD",
        "MGMT",
    }
    assert Counter(r.category for r in SCENARIOS) == {r.category: 50 for r in MONTH.records}
    assert len({r.id for r in SCENARIOS}) == len({r.metric for r in SCENARIOS}) == 350
    assert len({r.expression for r in SCENARIOS}) == len({r.private for r in SCENARIOS}) == 350
    assert len({r.public for r in SCENARIOS}) == len({r.fields for r in SCENARIOS}) == 350
    assert set(MONTH.purposes) == {"internal", "partner"}
    assert set(MONTH.routes) == {"allowed", "unauthorized", "unavailable"}
    assert MONTH.routes["allowed"] == Route(model="primary", http=200, receivers=("primary",))
    assert all(
        MONTH.routes[key].receivers == () and MONTH.routes[key].http == 403 for key in ("unauthorized", "unavailable")
    )
    live: Final = tuple(object_value(item) for item in list_value(PROVIDERS["production_evidence"]))
    assert {item["role"] for item in live} == {"primary", "fallback", "third_party"}
    assert len(live) == 3 and all(item["status"] == "unverified" for item in live)
    profiles: Final = list_value(object_value(PROVIDERS["profiles"])["items"])
    terms: Final = tuple(object_value(item) for item in list_value(PROVIDERS["simulated_terms"]))
    assert len(terms) == len(profiles) == 3
    assert {object_value(p)["id"] for p in profiles} == {term["profile_id"] for term in terms}
    assert {term["role"] for term in terms if term["training"] or term["retention_days"]} == {"restricted"}


@pytest.mark.parametrize("access", tuple(MONTH.routes))
@pytest.mark.parametrize("purpose", tuple(MONTH.purposes))
@pytest.mark.parametrize(
    "record", SCENARIOS if os.environ.get("NEXUS_DISCLOSURE_FULL") == "1" else MONTH.records, ids=lambda r: r.id
)
def test_disclosure(lab: Lab, record: Record, purpose: str, access: str) -> None:
    assert exercise(lab, record, purpose, access, failover=record.failover and access == "allowed")


@pytest.mark.parametrize("separator", ["@\n", " @", "@ ", " @ "], ids=["wrap", "before", "after", "both"])
@pytest.mark.parametrize("swap", [False, True], ids=["body", "attachment"])
def test_mailbox_preview_and_replay_reach_the_receiver_with_one_alias(lab: Lab, separator: str, swap: bool) -> None:
    policy: Final = lab.publish("privacy", "privacy", {"scope": "all", "rules": {"EMAIL": "replace"}})
    assert policy.status_code == 200
    version: Final = policy.json()["version"]
    plain: Final = "shift08@example.invalid"
    variant: Final = plain.replace("@", separator)
    first, second = (plain, variant) if swap else (variant, plain)
    prefix: Final = "转入 19 件，完成 11 件。只写剩余数量。\nexpression=19 - 11\nunit= 件\n交班联系 "
    body: Final = prefix + first
    encoded: Final = base64.b64encode(second.encode()).decode()
    file: Final[JsonValue] = {"filename": "note.txt", "file_data": encoded}
    preview: Final = lab.gateway.request(
        "POST", ADMIN + "/gateway/privacy/test", {"body": body, "file": file}, key=lab.admin
    )
    assert preview.status_code == 200 and preview.json()["version"] == version
    shown, document = preview.json()["texts"]
    assert "shift08" not in preview.text and shown == prefix + document.removeprefix("note.txt\n")
    assert not lab.receipts()

    session: Final = uuid4().hex
    user: Final[JsonValue] = {
        "role": "user",
        "content": [{"type": "text", "text": body}, {"type": "file", "file": file}],
    }

    def send(messages: list[JsonValue]) -> tuple[str, ...]:
        trace: Final = uuid4().hex
        _context(lab, trace)
        response: Final = lab.gateway.request(
            "POST",
            CHAT,
            {"model": "primary", "metadata": {"session_id": session}, "messages": messages},
            key=lab.device,
            headers={"x-askpepio-context": trace},
        )
        ((name, request),) = lab.receipts()
        reply: Final = lab.responses.get_nowait()
        assert name == "primary" and response.status_code == reply.status == 200
        assert response.json()["choices"][0]["message"]["content"] == "8 件"
        raw: Final = json.loads(request.body)
        wire: Final = json.dumps(raw)
        assert "shift08" not in wire and encoded not in wire
        detail: Final = lab.gateway.request("GET", ADMIN + "/gateway/requests/" + trace, key=lab.admin)
        audit: Final = detail.json()["audit"]
        assert audit["version"] == version
        (attempt,) = audit["outbound_attempts"]
        assert attempt["provider_request_id_sha256"] == sha256(reply.headers["x-request-id"].encode()).hexdigest()
        return tuple(m["content"] for m in MESSAGE_LIST.validate_python(raw["messages"]))

    text, attachment = send([user])
    alias: Final = attachment.removeprefix("note.txt\n")
    assert "@" in alias and text == prefix + alias
    again: Final[JsonValue] = {"role": "user", "content": f"复核 {variant} 和 {plain}"}
    replay: Final = send([user, {"role": "assistant", "content": "8 件"}, again])
    assert replay == (text, attachment, "8 件", f"复核 {alias} 和 {alias}")


def test_directory_is_versioned_and_does_not_change_the_live_catalog(lab: Lab) -> None:
    path: Final = ADMIN + "/gateway/provider-profiles"
    catalog: Final = "SELECT version,payload FROM \"AskPepio_GatewayRevision\" WHERE resource='models'"
    with psycopg.connect(lab.database) as conn:
        before: Final = conn.execute(catalog).fetchall()
        assert len(before) == 1
        saved: Final = lab.publish("provider-profiles", "profiles", PROVIDERS["profiles"])
        assert saved.status_code == 200, saved.text
        read: Final = lab.gateway.request("GET", path, key=lab.admin)
        assert read.json() == {"version": 1, "payload": PROVIDERS["profiles"]}
        stale: Final = lab.gateway.request(
            "PUT", path, {"expected_version": 0, "operation_id": uuid4().hex, "profiles": {"items": []}}, key=lab.admin
        )
        assert stale.status_code == 409
        assert lab.gateway.request("GET", path, key=lab.admin).json() == read.json()
        assert conn.execute(catalog).fetchall() == before
    assert not lab.receipts()


@pytest.mark.parametrize("failover", [False, True], ids=["normal", "primary-timeout"])
def test_receiver_and_cache_markers(lab: Lab, failover: bool) -> None:
    marker: Final = "Canary" + secrets.token_hex(8)
    record: Final = MONTH.records[2].model_copy(update={"private": marker})
    trace: Final = exercise(lab, record, "partner", "allowed", failover=failover)
    log: Final = lab.log.read_text(errors="replace")
    assert marker not in log and trace in log
    assert lab.cache.ping()
    for key in lab.cache.scan_iter():
        assert marker.encode() not in key
        if lab.cache.type(key) == b"string":
            assert marker.encode() not in (lab.cache.get(key) or b"")


def test_revoked_auditor_loses_history_search_task_and_export_but_record_survives(lab: Lab) -> None:
    trace: Final = exercise(lab, MONTH.records[0], "internal", "allowed")
    now: Final = datetime.now(timezone.utc)
    window: Final = {
        "from": (now - timedelta(hours=1)).isoformat(),
        "to": (now + timedelta(hours=1)).isoformat(),
        "q": trace,
    }
    paths: Final = tuple((probe.path.format(trace=trace), window if probe.search else {}) for probe in LIFECYCLE.access)
    for path, params in paths:
        allowed: Final = lab.gateway.request("GET", ADMIN + path, key=lab.admin, params=params)
        assert allowed.status_code == 200 and trace in allowed.text, allowed.text
    with psycopg.connect(lab.database) as conn:
        conn.execute("""UPDATE "LiteLLM_OrganizationMembership" SET user_role='internal_user'
                        WHERE organization_id='lab' AND user_id='admin/auditor'""")
        conn.commit()
        try:
            for path, params in paths:
                denied: Final = lab.gateway.request("GET", ADMIN + path, key=lab.admin, params=params)
                assert denied.status_code == 403 and trace not in denied.text, denied.text
            assert conn.execute(
                'SELECT count(*) FROM "AskPepio_GatewayCall" WHERE request_id=%s', (trace,)
            ).fetchone() == (1,)
        finally:
            conn.execute("""UPDATE "LiteLLM_OrganizationMembership" SET user_role='org_admin'
                            WHERE organization_id='lab' AND user_id='admin/auditor'""")


def test_expired_context_cannot_replay_a_task(lab: Lab) -> None:
    trace: Final = exercise(lab, MONTH.records[0], "internal", "allowed")
    with psycopg.connect(lab.database) as conn:
        conn.execute(
            """UPDATE "AskPepio_GatewayContext" SET expires_at=(now() AT TIME ZONE 'UTC')-interval '1 minute'
                       WHERE context_id=%s""",
            (trace,),
        )
    replay: Final = lab.gateway.request(
        "POST",
        CHAT,
        {
            "model": "primary",
            "messages": _messages(MONTH.records[0], "internal", trace, False, approved=False),
            "max_tokens": 64,
        },
        key=lab.device,
        headers={"x-askpepio-context": trace},
    )
    assert replay.status_code == 403 and "invalid_instance_or_context" in replay.text
    assert not lab.receipts()
    assert lab.gateway.request("GET", ADMIN + "/gateway/requests/" + trace, key=lab.admin).status_code == 200

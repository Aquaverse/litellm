# Nexus 企业功能合并回归

在 LiteLLM 仓库根目录运行。平时先跑 `smoke`，合并上游 `main` 前后各跑一次 `all`。除显式指定的 `disclosure-live` 外，脚本只运行本地测试，不要求线上地址、企业账号或真实模型凭据。

```bash
.venv/bin/python tests/nexus/run.py smoke
.venv/bin/python tests/nexus/run.py all
```

| 命令参数 | 检查范围 | 清单 |
| --- | --- | --- |
| `smoke` | 快速检查企业生命周期、跨组织隔离、设备 Key、预算、隐私、日志、订阅与路由表 | [smoke.txt](smoke.txt) |
| `disclosure` | [合成月报、模拟供应商、网关撤权和导出](../integration/management/fixtures/askpepio/README.md)，独立预验收，单独运行 | [disclosure.txt](disclosure.txt) |
| `disclosure-full` | 在临时网关上运行 2,100 个披露用例及 6 项配套检查 | [合成样本](../integration/management/fixtures/askpepio/scenarios.jsonl) |
| `disclosure-live` | 对已通过完整本地回归的版本，选择 100 个高风险用例调用真实模型，产生推理费用 | [运行方法](../integration/management/fixtures/askpepio/README.md) |
| `unit`（默认） | 企业后端单测及与上游共享的路由、协议、模型元数据和运行时检查 | [unit.txt](unit.txt) |
| `integration` | 真实 PostgreSQL 和 Redis 上的事务、并发、审计与跨进程共享状态 | [integration.txt](integration.txt) |
| `ui` | 模型分组、定价、Codex 账号、日志正文与 Playground 的 Vitest 组件与交互测试 | [ui.txt](ui.txt) |
| `all` | 依次执行 `unit`、`integration`、`ui`。冒烟用例已包含在单测中 | [run.py](run.py) |

## 固定基线和合并前后对比

[企业基线](baseline.json) 来自 [7c7ef95edc3](https://github.com/Aquaverse/litellm/commit/7c7ef95edc38ac0d15112a761957b97e2bf83141) 的全绿报告，共 2,352 项，含单测 2,123 项、集成测试 63 项、前端测试 166 项。`all` 和各单组命令默认核对对应基线，`smoke` 只跑快速检查。参数化用例和前端标题以摘要区分，保留文件与测试函数或分组名。清空本地缓存不影响固定基线。

合并前后都核对固定基线。合并后再用 `--compare` 对比本次合并前的实际结果，覆盖基线建立后新增的用例。新增用例通过时允许总数增长，旧用例缺失时即使总数未变也会报错。日常合并和全绿复跑都不会改写基线。

先保存本次合并前的完整报告。即使已有用例失败，报告仍会写入。

```bash
mkdir -p .pytest_cache/nexus
reports=$(mktemp -d "$PWD/.pytest_cache/nexus/merge-XXXXXXXX")
.venv/bin/python tests/nexus/run.py all --out "$reports/before"
```

合并并解决冲突后，同步依赖并在最终版本执行以下检查。如果本地钩子已经在相同版本和依赖上生成完整的 `after` 报告，核对其结果即可。重跑时选用新的输出目录。

```bash
.venv/bin/python tests/nexus/run.py smoke --out "$reports/smoke"
.venv/bin/python tests/nexus/run.py all --compare "$reports/before" --out "$reports/after"
make check-light BASE_REF=origin/feat/nexus
```

每次执行写入独立目录，包含 `revision.txt`（HEAD 和工作区状态）和各组 JUnit XML。默认路径为 `.pytest_cache/nexus/` 下的随机子目录。`--out` 只能指定新目录。对比会匹配文件、类名、用例名和参数组合。

| 输出 | 如何处理 |
| --- | --- |
| `passed -> failure`、`new -> failure`、`error` | 优先排查新增失败，结合 XML 中的断言、异常栈和对应合并差异定位 |
| `failure -> failure` | 同一用例连续失败。对照两份 XML，确认原因是否变化 |
| `failure -> passed` | 当前复跑通过。若涉及并发或超时，单独复跑确认 |
| `missing`、`skipped` | 检查测试改名、删除、环境或依赖变化，确认原有行为仍有覆盖 |

任一组进程失败、用例失败、报错、跳过或相对任一参照缺失都会返回非零退出码。单组对比使用同名报告，例如 `integration --compare "$reports/before"`。勿提交含测试输入和诊断信息的原始报告。

## 本地 Git 自动检查

[合并钩子](after-merge.sh) 检查 `feat/nexus` 是否新包含了本机已抓取的 `BerriAI/litellm` 的 `main` 分支顶端提交。普通合并和快进由 `post-merge` 触发，解决冲突后的合并提交由 `post-commit` 触发。先抓取上游分支，确保远程跟踪引用已更新。默认执行 `all`。合并或提交时设置 `NEXUS_MERGE_REPORTS="$reports"`，还会读取 `before` 并写入 `after`。钩子在合并完成后报告结果，失败不会回滚 Git 提交。

Git 钩子仅在安装它的本地仓库生效。新克隆使用默认钩子目录且没有同名钩子时，可在仓库根目录安装。已有自定义钩子的仓库需保留原有流程。代理执行合并时始终遵循 [AGENTS.md](../../AGENTS.md) 中的完整流程。

```bash
cp -n tests/nexus/after-merge.sh "$(git rev-parse --git-path hooks/post-merge)"
cp -n tests/nexus/after-merge.sh "$(git rev-parse --git-path hooks/post-commit)"
```

## 企业验收重点

| 业务场景 | 核心预期 | 代表用例所在文件 |
| --- | --- | --- |
| 企业创建、成员授权与停用 | 重复操作保持幂等，撤权使旧会话失效，其他组织不能读取或操作 | [管理 API](../unit/proxy/management_endpoints/test_askpepio_endpoints.py)、[认证](../unit/proxy/management_endpoints/test_askpepio_auth.py) |
| 多设备及轮换 | 每台设备持有自己的 Key，同成员共享 RPM、TPM 和预算，轮换后旧 Key 失效 | [设备与配额](../unit/proxy/management_endpoints/test_askpepio_regression.py) |
| 企业模型目录 | 默认模型排首位，成员限制先于展示，别名与元数据不能扩大可见范围，Key 停用后沿用旧身份也被拒绝 | [真实数据库场景](../integration/management/test_askpepio_real_io.py) |
| 模型授权或隐私策略在请求期间收紧 | 待返回内容保留假名，下一次调用按新策略拒绝 | [策略切换](../integration/management/test_askpepio_real_io.py) |
| 正文、附件和日志 | 强制规则始终生效，正文与附件的选择独立，日志只保存允许记录的内容，禁留存时不保存正文 | [托管聊天](../unit/proxy/management_endpoints/test_askpepio_gateway.py) |
| 跨轮次及协议 | 假名不跨身份或会话复用，工具参数及流式文本按权限还原，Anthropic 和 Embeddings 出站数据符合策略 | [会话隔离](../unit/proxy/management_endpoints/test_askpepio_gateway_analysis.py)、[协议](../unit/proxy/test_extension_protocols_anthropic_embeddings.py) |
| 工作区、IAM 与 BYOK | 降权及时生效，凭据只写，跨工作区请求被拒，回退遵循部署策略 | [IAM](../unit/proxy/auth/test_enterprise_iam_governance.py)、[BYOK](../unit/proxy/credential_endpoints/test_byok_state_machine.py) |
| 预算与结算 | 并发不突破硬预算，重试结算幂等，未确认费用保留待核对状态，计费按准入时价格 | [预算](../unit/proxy/spend_tracking/test_budget_quarantine.py)、[结算](../unit/proxy/spend_tracking/test_cost_attribution_settlement.py) |
| 订阅池 | 跨工作进程共享配额和暂停状态，达到并发上限时切换账号，流式结束释放占用 | [Redis](../integration/routing/test_chatgpt_quota_real_io.py)、[PostgreSQL](../integration/routing/test_codex_postgres_real_io.py) |

## 环境与维护

- 首次准备 Python、Rust、Prisma 和控制台依赖时使用仓库的 `make bootstrap`。附件测试还需安装 `uv pip install -r litellm/proxy/management_endpoints/askpepio/requirements-attachments.txt`，并提供 TrueType 字体。合并后若锁文件、Prisma schema 或原生扩展有变更，重新同步依赖，确认加载本仓对应版本的 Rust 运行时。
- 集成组需要普通用户可运行的 PostgreSQL 服务端工具、`pgcrypto` 和 `redis-server`。可用 `PG_BIN` 指定 PostgreSQL 的 bin 目录。脚本随机分配本机端口，创建独立临时数据库，按本仓 schema 建表，结束后停止并清理。Redis 由仓库测试夹具单独启动。无需设置 `DATABASE_URL`，不复用现有数据库或 Redis。
- 这些检查覆盖本仓代码和本地组件。生产升级迁移、线上配置、真实供应商响应、独立账号服务与桌面客户端联调需要另外验收。
- 清单每行一个文件或 pytest 节点，前端路径相对 `litellm/ui/litellm-dashboard`。已有文件新增用例会自动收录。新增企业测试文件时加入对应清单，上游共享的大文件可以只选企业节点。不要为消除红灯删除失败用例。

## 受管聊天的逐次对账

管理员可通过现有的 `PUT /management/v1/askpepio/organizations/{org_id}/gateway/models` 发布模型目录，在主模型规则中设置可选的 `fallback_model`。值必须是同一目录中已启用、没有二次备用规则的精确组名。去掉该字段即可停用切换。目录更新仍需操作编号、预期版本及原有写权限。客户端不得自选备用或重试次数。

受管聊天保留已关闭的隐式切换设置。主模型最多重试一次，路由设置零次重试时跳过这一步。出现已观测的 429、502、503、504 或传输层超时和连接错误时，可再尝试一个显式备用。路由阶段上限 120 秒，更短的请求时限优先。返回流后不会再重放。备用仅适用于通过当前设备、成员、组织、模型和预算复核的文本聊天，要求 OpenAI 或 ChatGPT 同一供应商及相同目的地址，排除图片、工具和工具历史。备用组有独立护栏时拒绝切换。切换前再次检查访问权限、预算和速率限制。原调用预留与备用发送前审计在同一事务写入，失败则一起回滚。任何未能记录的发送前审计均须阻断对应的受管传输。

在隔离环境用合成样本测试。将客户端清单、受限审计导出及独立接收器导出分别归一为三个 JSON 数组。按同一测试批次内的唯一 `request_id` 关联，接收方编号从它自己的记录中提取。保留每次显式重发的独立编号。禁止用网关自身的记录生成接收方导出。保留原始文件在受限环境，输入中无需消息正文或密钥。

| 文件 | 每一条的字段 |
| --- | --- |
| cases.json | `request_id`、`primary`、可选的 `backup`、`policy_version`、`origin_sha256`、预期是否整笔拦截的布尔值 `blocked` |
| audits.json | `request_id`、`status`、从管理审计的 `audit.outbound_attempts` 原样提取的 `outbound_attempts`。保留缺失或未知状态 |
| receivers.json | `request_id`、`complete`、按实收先后排列的 `receipts`。只有本批所有出口的接收记录都完整时才能设置 `complete=true`。拦截用例须显式提供空数组 |

每条实收记录包含 `source`、`receipt_sha256`、`model_group`、`http_status`、`origin_sha256`、`restricted_marker_seen`。成功的流式 HTTP 响应还需记录布尔值 `stream_completed`。前两项分别是证据来源和对应编号的 SHA-256 小写十六进制摘要。供应商的 X-Request-ID 对应 `provider`，原始 Responses 事件中的 `response.id` 对应 `provider_response`。按实际来源选择一种回执，摘要分别匹配 `provider_request_id_sha256` 和 `provider_response_id_sha256`。下一跳独立网关使用 `gateway` 和 X-LiteLLM-Call-ID，只能证明该网关实收。地址摘要使用 UTF-8 编码的 `scheme|host|port`，省略默认端口但保留最后一个竖线。逐次实收的模型组须按接收方的部署清单核定。接收器独立核查合成受限标记是否残留。

```sh
.venv/bin/python tests/nexus/reconcile_outbound.py cases.json audits.json receivers.json
```

返回 0 表示清单内全部编号对上，且带 HTTP 回执的重发符合状态码和顺序限制。仅有超时或连接错误且没有接收方回执时，无法验证这次出站。返回 1 表示有缺证或不一致，返回 2 表示输入无效或编号重复。已收到响应头、缺少实收编号或流未完成等状态需分别判断。中断可以被核实，但不代表请求成功。分母为客户端请求数，不能用出站次数或消费行数替代。对账工具只读文件，不发送请求。

加上 `--details` 可按客户端清单顺序列出每笔的核对结果与首个缺口。清单行号 `case_index` 和尝试序号 `attempt_index` 从 1 开始。报告不输出请求标识、消息、目的地址或回执摘要。只有前一次 HTTP 状态属于可重试范围，后续重试和备用记录才可能通过。各次请求的流式设置必须一致，已记录的重试原因须与上次响应相符。

如果一条实收记录的来源、目的地址摘要和回执摘要同时匹配多次审计尝试，该条证据无法唯一关联。对应请求报告 `ambiguous_receipt`，不计入通过数，退出码为 1。接收方选择独立且唯一的供应商回执时，审计中共用的网关编号不影响核对。接收方清单自身重复使用同一个回执摘要仍属于输入错误，退出码为 2。

对于预期放行且接收方记录完整的请求，工具优先报告接收方发现的受限标记。若某次尝试缺少审计证据，`--details` 会指出该次尝试，即便双方记录数不一致。

| 结果 | 审计保留的证据 |
| --- | --- |
| `dispatch_unconfirmed` | 仅有发送前预留，无法确认是否发出 |
| `missing_headers` | 已进入发送阶段，未记录响应头 |
| `unknown_attempt_state` | 状态缺失或无法识别 |
| `missing_http_status` | 已记录收到响应头，但缺少 HTTP 状态码 |
| `missing_receipt_id` | 未记录可关联的供应商或网关编号摘要 |
| `unknown_stream_mode` | 缺少流式设置 |
| `unknown_stream_completion` | 流式请求已收到 HTTP 200，完成状态未知 |

若验收要求供应商回执，使用 `--require-provider`。只要一笔请求的任意一次尝试仅有下一跳回执，该请求就不计入此模式的通过数。整笔阻断仍须以完整的空接收记录和明确的空尝试列表核对。记录来源由独立导出方确认。模拟接收器返回的编号不能作为真实供应商的证明。

```sh
.venv/bin/python tests/nexus/reconcile_outbound.py cases.json audits.json receivers.json --details --require-provider
```

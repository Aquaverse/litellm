# 使用 Postman 管理企业、设备 Key 和用量费用

已有管理令牌可直接查询。首次开通企业请跳到 [06 企业初始化与管理](#06-企业初始化与管理)。要联调[五类网关管理接口](#模型动态供应商脱敏和预算)，请在首次分配管理员前确认所需权限。

## 首次查询

1. 将 [请求集合](./AskPepio-Gateway-Usage.postman_collection.json) 和 [环境模板](./AskPepio-Gateway-Local.postman_environment.json) 一起导入 Postman，选择「AskPepio Gateway · 本地联调」环境。使用支持 `pm.execution.skipRequest()` 的运行器。
2. 在当前环境的本地值填写 `base_url`、`org_id`、`management_token`。地址默认 `http://127.0.0.1:4000`，远端使用 HTTPS，末尾不加斜杠。令牌只填短期管理令牌本身，集合自动添加 Bearer 前缀。不要填设备 Key 或代理主密钥。不要导出、提交或共享带凭据的环境。
3. 发送「01 · 企业用量 / 近 90 天」。`totals.total_tokens` 是期间用量，`days` 是每日序列。管理员同时拥有 `cost.read` 时，`totals.cost.settled_micros` 除以 1,000,000 得到已结算人民币金额。预占金额另列，`no_ledger` 表示缺少账目。

实际请求如下。组织前缀之后的路径均相对于当前企业。

```http
GET {{base_url}}/management/v1/askpepio/organizations/{{org_id}}/usage/summary?range=90d
Authorization: Bearer {{management_token}}
```

首次查询会初始化本企业仍可追溯的历史数据。请先执行数据库迁移 `20261218030000_enterprise_daily_summary`。大企业建议在低峰期、清理原始日志之前完成初始化。仅同步 Prisma 表结构不会创建汇总函数和触发器。

## 请求目录

| 目录 | 用途 | 所需权限或输入 |
| --- | --- | --- |
| 00 可选鉴权 | 两份已签名的断言换取短期管理令牌 | 见下文。未填写断言时跳过 |
| 01 企业用量 | 默认区间、今天、7 天、30 天、90 天、本月、1 年、全部历史、指定起止、起始日至今和单日 | `usage.read`，费用另需 `cost.read` |
| 02 员工、设备和模型 | 员工跨设备、单台设备、模型或三者交集 | `usage.read`，填入相应的 `member_id`、`instance_id`、`model`。缺少对应值时跳过 |
| 03 费用日报 | 默认区间、90 天、1 年、全部、指定起止和起始日至今 | `cost.read` |
| 04 滚动窗口、交易和任务 | 组织趋势、员工与设备分组、按模型分析、交易明细、单次和批量任务 | 费用请求需 `cost.read`，其余需 `usage.read`。任务请求填写执行 ID `run_id` |
| 05 企业配置 | 读取、设置、清空企业默认统计起始日 | 读取需 `usage.read`，写入需 `usage.settings.write` 及 `ASKPEPIO_GATEWAY_V2_ENABLED=1` |
| 06 企业初始化与管理 | 32 个请求，包含企业开通和[五类网关管理请求](#模型动态供应商脱敏和预算) | 测试密钥与单次开关 `admin_action`，默认全部跳过 |

**可选令牌交换。** 仅在测试环境配置了令牌交换、可信签发方、公钥和 Redis 时使用。由账号服务签发当前企业的新 `client_assertion` 和 `subject_token`，分别对应 `ap-client+jwt` 与 `ap-admin+jwt`。将 `scope` 设为实际获准的权限，以空格分隔，默认 `usage.read cost.read`。成功后脚本保存 `management_token` 并清除断言。令牌过期后需要重新签发断言，集合不保存私钥。

## 06 企业初始化与管理

只在隔离测试环境使用 06。导入上面的两个 JSON 后，在 Postman 本地填写变量，按下表逐条发送。**每次先把 `admin_action` 设为请求名方括号内的英文动作**，例如填写 `org_create` 再发送「[org_create] 创建企业」。不匹配时跳过，匹配后先清空开关再准备请求。请保留请求名称中的动作。整套运行前清空 `admin_action` 和 `write_action`。只查询用量时不需要主密钥或签名私钥。

### 准备签名和网关

1. 使用已迁移的测试数据库、Redis 和[网关鉴权配置示例](../compose/askpepio-auth.env.example)。启用 `ASKPEPIO_TOKEN_EXCHANGE_ENABLED=true`。注册设备前，把 `ASKPEPIO_TEMPLATE_KEY_ID` 指向已存在且未绑定团队的模板 Key ID 或摘要。模板、企业、团队和员工的模型范围需要有交集。
2. 使用支持 Web Crypto、`await pm.sendRequest()` 和 `pm.execution.skipRequest()` 的 Postman。自动签名与网关管理已用 Postman Runtime 7.51.1、Sandbox 6.4.0 验证。Newman 6.2.1 缺少 Web Crypto，可继续运行 00–05，不能自动签名。
3. 使用两套独立的测试 RSA 密钥。已有对应私钥时跳过以下命令。新环境可在仓库外生成，再将 `public` 目录挂载到代理的 `ASKPEPIO_PUBLIC_KEY_DIR` 并重启代理。只挂载公钥目录。

```sh
umask 077
test_keys=$(mktemp -d)
mkdir "$test_keys/public"
for kid in console-v1 provision-v1; do
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out "$test_keys/$kid.key"
  openssl pkey -in "$test_keys/$kid.key" -pubout -out "$test_keys/public/$kid.pem"
done
printf '%s\n' "$test_keys"
```

| Postman 本地变量 | 填写方式 |
| --- | --- |
| `base_url` | 默认 `http://127.0.0.1:4000`。非本机地址使用可信的 HTTPS 网关，末尾不加斜杠。不要通过迭代数据覆盖 |
| `master_key` | 测试代理的主密钥，仅 `bootstrap` 使用。初始化完成后清空 |
| `console_private_key`、`provision_private_key` | 分别填上述两份 `.key` 的完整未加密 PKCS#8 PEM，含 `BEGIN PRIVATE KEY` 头尾。支持真实换行和字面量 `\n` |
| `console_client_id`、`console_kid`、`provision_client_id`、`provision_kid` | 与代理配置匹配。默认客户端为 `askpepio-console` 和 `askpepio-provision`，公钥文件名分别为 `console-v1.pem` 和 `provision-v1.pem` |
| `trusted_issuer`、`token_audience`、`exchange_audience`、`management_audience` | 与服务端同名的 `ASKPEPIO_*` 配置一致。使用自定义签发方时，初始化前就要配好 |
| `assertion_ttl_seconds` | 默认 60 秒，可填 1–60 的整数，不能超过服务端限制。确保本地与网关时钟同步 |
| `platform_admin_id`、`org_id`、`admin_id`、`member_id`、`instance_id` | 分别为平台管理员、企业、企业管理员、员工和设备的稳定 ID。首次联调建议用五个不同的 UUID。管理员 ID 不加 `admin/` 前缀 |
| `organization_alias`、`allowed_models` | 企业名称及允许的非空模型别名 JSON 数组，例如 `["demo"]`。创建或更新企业、团队、员工时按需调整列表 |
| `team_id`、`team_alias` | 团队可选。使用团队时先创建，随后为员工和设备使用相同的 `team_id` |
| `admin_scopes`、`scope` | 前者是新企业管理员的授权，默认 `usage.read cost.read member.manage instance.manage`。后者是报表令牌申请的权限，默认 `usage.read cost.read`。均用空格分隔 |

私钥只用于本地 RS256 签名。脚本每次生成新的 `jti`，按操作自动向 `POST /management/v1/askpepio/token` 换取短期令牌。创建企业时只申请 `org.create`，用 `target_type=platform` 和 `target_org_id` 绑定新企业。管理已有企业时改用 `org_id`。开通服务使用 `client_credentials` 绑定员工，设备操作还绑定 `instance_id`。除 `report_token` 外，06 不覆盖报表的 `management_token`。

### 从空环境开通第一台设备

| 顺序 | `admin_action` | 操作与预期结果 |
| --- | --- | --- |
| 1 | `bootstrap` | 首次部署时初始化平台管理员。重复执行会覆盖该账号的平台权限，已有授权可跳过 |
| 2 | `org_create` | 创建启用自动开通的企业，返回版本 1。已有企业改用 `org_update` 更新名称与模型范围 |
| 3 | `team_put` | 可选，创建或更新团队。不分团队时跳过并留空 `team_id` |
| 4 | `admin_assign` | 平台管理员授予 `admin_id` 本企业管理身份。`admin_scopes` 在首次建立授权时生效，已有授权会沿用 |
| 5 | `report_token` | 使用企业管理员生成报表令牌，随后可发送 01 的「近 90 天」。需要修改统计起始日时，首次授权和申请令牌都需包含 `usage.settings.write` |
| 6 | `member_put` | 用开通服务创建或更新员工，核对返回的 `user_id` 和 `team_id` |
| 7 | `key_issue` | 查询目标设备，仅当网关明确返回 `instance_key_not_found` 时首次注册。成功后立即安全保存本地 `device_api_key` |
| 8 | `key_inspect` | 查询当前绑定，核对 `key_id`、`binding_version`、可用模型和状态。服务端不会返回明文 Key |

### 维护、重试和撤销

- **每台设备一个 Key。** 脚本用 Web Crypto 生成 32 字节随机数，加上 `sk-` 前缀后对完整字符串计算 SHA-256，十六进制摘要即 `key_id`。环境只保存最近一把明文和对应的 `device_key_target`。切换设备前先安全保存原 Key，再清空 `device_api_key` 或使用独立的空白环境。查询其他设备只会更新 `binding_target`、`key_id` 和 `binding_version`。
- **超时重试。** 注册或轮换时，`pending_device_key` 暂存待确认的明文及目标。保持地址、企业、员工、设备、团队和动作不变，重新设置同一 `admin_action` 再发，脚本复用 Key 和幂等标识。成功后自动清空暂存。出现冲突先用 `key_inspect` 核对，避免丢失已生效的明文。同一设备请串行操作，首次查询与写入是两个独立请求。
- **设备管理。** 操作前先执行 `key_inspect`。`key_pause` 暂停，`key_resume` 恢复，`key_rotate` 签发新 Key 并撤销旧 Key。`key_revoke` 使用企业管理员的 `instance.manage` 永久撤销当前 Key。目标或版本变化时重新查询后再决定是否继续。
- **员工管理。** `member_disable` 会影响员工名下所有设备。恢复时将允许解锁的摘要填入 `unblock_key_ids` JSON 数组，再执行 `member_enable`。默认 `[]` 不解锁任何 Key。核对响应的 `affected_key_ids`。
- **撤销管理员。** `admin_revoke` 移除指定管理员在当前企业的身份并使相关会话失效。清除失效的 `management_token`。
- **清理。** 主密钥、签名私钥、管理令牌、设备 Key 和待确认 Key 均为敏感值。只填写本地值，不同步云端，不分享环境导出、控制台输出、请求历史或带正文的运行报告。测试结束后清理本地凭据。

### 模型、动态供应商、脱敏和预算

更新旧集合时请同时导入新版环境模板，在本地重新填写测试凭据。06 下的五个子目录共 16 个请求。每次发送前，把 `admin_action` 设为表中的一个动作。所有路径都接在 `{{base_url}}/management/v1/askpepio/organizations/{{org_id}}` 后。

| 子目录 | 读取或测试 | 发布 | 发布内容的本地变量 | 权限 |
| --- | --- | --- | --- | --- |
| 动态供应商 | `providers_get` | `providers_put` | `providers_json` | `gateway.providers.read`、`gateway.providers.write` |
| 模型管理 | `models_get` | `models_put` | `catalog_json` | `gateway.models.read`、`gateway.models.write` |
| 脱敏策略 | `privacy_get` | `privacy_put` | `privacy_json` | `gateway.privacy.read`、`gateway.privacy.write` |
| 脱敏策略 | `privacy_test`、`privacy_file` | 无 | 预览样例见下文 | `gateway.privacy.test` |
| 脱敏策略 | `preferences_get` | `preferences_put` | `preferences_json` | 开通服务的 `gateway.preferences` |
| 脱敏记录 | `privacy_events`、`requests_list`、`request_detail` | 无 | 筛选条件见下文 | `gateway.audit.read` |
| 预算管理 | `budgets_get`、`budgets_alerts` | `budgets_put` | `budgets_json` | `budget.read`、`budget.write` |

**授权。** `gateway_auth=sign` 时，脚本用 `admin_id` 和控制台私钥按动作申请单项权限。若已持有具备相应权限的企业管理令牌，可设 `gateway_auth=token` 并填写 `management_token`。这两个选项只影响上述子目录的企业管理员请求。Agent 偏好始终使用开通服务私钥，需填 `member_id`、`instance_id`、`agent_id`，避免将管理员令牌发到员工接口。

原有 `admin_scopes` 默认值不含新增管理权限。首次执行 `admin_assign` 前按需追加上表中的管理员权限。下面是一次测试全部功能的示例，供新建的隔离测试账号使用。已有管理员会沿用原授权，仅修改本地变量不会提升权限。

```text
usage.read cost.read member.manage instance.manage gateway.providers.read gateway.providers.write gateway.models.read gateway.models.write gateway.privacy.read gateway.privacy.write gateway.privacy.test gateway.audit.read budget.read budget.write
```

**先读后写。** 企业配置写入要求网关启用 `ASKPEPIO_GATEWAY_V2_ENABLED=1`。以模型为例，设置 `admin_action=models_get` 并发送对应请求。将响应中的 `payload` 复制到 `catalog_json`，编辑并核对完整目录，再设置 `admin_action=models_put` 并发送。最后重新读取核对。配置变量只填 JSON 对象，直接填写实际 ID，不嵌套 Postman 占位符。

每次 PUT 都会**完整替换**目标配置。示例仅用于空白测试企业。脚本在 `gateway_revision` 中保留最近一次配置读取的地址、企业、资源和版本。Agent 偏好还会核对员工、设备、Agent。发送时自动带上 `operation_id` 和 `expected_version`。切换资源、写入失败、超时或收到 409 后，重新读取并合并变更。预算告警列表不能作为预算写入依据。

#### 动态供应商与模型目录

先发布 `/gateway/providers`，再发布 `/gateway/models`。代理端需要配置 `ASKPEPIO_PROVIDER_APPROVALS`，例如下列测试映射。把 `test-org` 换成本次企业 ID，在代理进程中单独设置 `DEMO_PROVIDER_KEY`。Postman 中的 `credential` 只填写环境变量名，禁止粘贴供应商密钥。

```json
[{"org_id":"test-org","version":"v1","protocol":"openai","endpoint":"https://provider.example.com/v1","credential":"DEMO_PROVIDER_KEY","models":{"demo":"demo-chat"}}]
```

`providers_json` 对应供应商目录。可使用 `openai`、`anthropic` 或 `gemini`，协议、HTTPS 地址和凭据引用须与该企业的一条审批配置完全匹配。

```json
{"items":[{"provider_id":"office","name":"测试供应商","protocol":"openai","endpoint":"https://provider.example.com/v1","credential":"DEMO_PROVIDER_KEY","enabled":true}]}
```

`catalog_json` 对应已注册的 Router 别名。把 `demo` 换成实际别名，把 `test-member` 换成本企业已开通的员工 ID。省略 `members` 表示不限制员工，不能填空数组。默认模型必须启用。`daily_limit` 是北京时间自然日共享调用次数，0 表示不限。GET 响应中的 `today` 分别列出已用和预占次数。

```json
{"default":"demo","models":[{"model":"demo","name":"演示模型","enabled":true,"members":["test-member"],"daily_limit":100,"provider_id":"office","code":"demo-chat"}]}
```

沿用静态路由时同时省略 `provider_id` 和 `code`。动态路由需要同时提供这两个字段，且别名到上游编码的映射须获审批。已有别名的绑定不能直接修改，变更时用新别名迁移。遇到 `unknown_model` 先核对 Router，遇到 `provider_not_approved` 或 `provider_model_not_approved` 先核对服务端审批。

#### 企业策略、Agent 偏好与预览

`privacy_json` 对应 `/gateway/privacy`。`scope` 可选 `user`、`attachments`、`all`。规则支持 `replace`、`mask`、`block`、`off`。以下策略强制检查附件，要求始终匹配企业关键词，并阻止含凭据的请求。

```json
{"scope":"attachments","rules":{"EMAIL":"replace","SECRET":"block","TERM":"replace"},"keywords":[{"rule_id":"project","term":"星辰计划","match":"standard","mandatory":true}]}
```

在 `/gateway/instances/{instance_id}/agents/{agent_id}/preferences` 发布偏好。将 `preferences_json` 设为 `{"body_opt_in":true,"attachment_opt_in":false}`。用 `preferences_get` 比较员工选择的 `preferences` 和实际生效的 `effective`。上面的策略下，员工关闭附件选项后，附件仍受保护。

两种预览都调用 `POST /gateway/privacy/test`，使用已发布的策略和样例内的偏好。预览不调用模型、不计费、不写入脱敏记录。仅使用合成样例。

- `privacy_test` 读取 `text_sample_json`。默认正文含「星 辰 计 划」，附件含示例邮箱。发布上述策略后，可检查 `hits` 中的 `TERM` 与 `EMAIL`。`standard` 支持间隔空格，`exact` 要求字面匹配。改用 `{"body":"password=synthetic"}` 可验证 `blocked=true`。
- `privacy_file` 读取 `file_sample_json`，默认含 Base64 编码的 UTF-8 文本文件。替换时填写 `file.filename` 和 `file.file_data`，不要同时提交 `attachment`。文件解码后最多 8 MiB，PDF、Office 或图片需要网关安装相应解析或 OCR 依赖。

#### 脱敏记录与请求详情

`privacy_events` 和 `requests_list` 分别访问 `/gateway/privacy/events`、`/gateway/requests`。两个接口共用筛选逻辑，默认返回近 24 小时的请求。只看发生替换的记录可设 `audit_filters={"status":"replaced"}`。需要重放时设置带时区的 `from_utc`、`to_utc`，跨度不超过 31 天。

`audit_filters` 默认为 `{}`。可按 `member_id`、`instance_id`、`model`、`run_id`、`status`、`q` 筛选。`order` 可选 `time`、`duration_ms`、`input_tokens`、`output_tokens`，`limit` 为 1–500。以下示例按耗时降序排列。

```json
{"status":"replaced","order":"duration_ms","ascending":false,"limit":20,"offset":0}
```

将 `rows` 中的 `request_id` 复制到 `audit_request_id`，再发 `request_detail` 查看 `/gateway/requests/{request_id}` 返回的审计摘要、员工、设备、Agent 和用量。空列表时先核对时间范围和企业是否已有真实网关请求。

#### 预算规则和告警

`budgets_get` 查询 `/budgets`。只把规则配置放入 `budgets_json`，移除 GET 返回的 `spent`、`reserved`、`available`、`alert`。金额单位是微元，1 元等于 1,000,000 微元，预算必须是 10,000 微元的正整数倍。成员和模型目标必须已存在，企业规则省略 `target`。同一范围、目标与周期组合只能出现一次。

```json
{"rules":[
  {"scope":"organization","period":"monthly","amount_micros":100000000,"threshold":80,"mode":"warn"},
  {"scope":"member","target":"test-member","period":"daily","amount_micros":10000000,"threshold":80,"mode":"block"},
  {"scope":"model","target":"demo","period":"daily","amount_micros":20000000,"threshold":90,"mode":"warn"}
]}
```

`warn` 用于预警，`block` 用于预算限制。`budgets_alerts` 查询 `/budgets/alerts`，只返回已花费金额占预算比例达到阈值的规则。预占金额会减少可用余额。这里管理的是网关人民币预算，与企业初始化时的 LiteLLM `max_budget` 分开。

## 日期与筛选

- `start_date` 和 `end_date` 使用北京时间的 `YYYY-MM-DD`，例如 `2026-09-20` 至 `2026-12-18` 含首尾共 90 天。两个变量均留空时，自定义请求取近 7 个自然日。只传起始日请选「从指定起始日到今天」。单日使用 `end_date`，留空取今天。快捷周期覆盖企业默认值。
- 目录 04 的精确时间窗口默认过去 24 小时。需要重放时使用 UTC 时间戳填写 `from_utc`、`to_utc`，例如 `2026-12-16T16:00:00Z` 至 `2026-12-17T16:00:00Z`。滚动用量左开右闭，最多 30 天。费用明细左闭右开，最多 31 天。固定窗口后再做分页核对。
- `coverage=available_history` 提示需要确认历史完整性。结合 `tracking_since` 和 `earliest_available_date` 判断可查范围。超过 3,660 天时 `sparse=true`，只列有记录的日期。任务按执行 ID 独立计量，不能再叠加到企业总量。

## 手动更新默认日

先在测试企业发送「读取默认起始日和版本」。确认当前企业后，按以下步骤选择一次操作。整套运行前请保持 `write_action` 为空。

| 目的 | 本地变量 | 手动发送 |
| --- | --- | --- |
| 保存默认起始日 | 将 `default_start_date` 设为不晚于今天的日期，并设 `write_action=set` | 设置企业默认起始日 |
| 恢复近 30 天 | 设 `write_action=clear` | 清空企业默认起始日 |

脚本在发送前清空写入开关。写入成功后重新查询「企业默认区间」和「全部可查历史」，历史总量不受设置影响。遇到 409 或响应超时，先重新读取配置及版本，确认实际结果后再决定是否重试。

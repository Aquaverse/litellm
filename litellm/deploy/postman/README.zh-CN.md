# 使用 Postman 核对企业 Token 与费用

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

**可选令牌交换。** 仅在测试环境配置了令牌交换、可信签发方、公钥和 Redis 时使用。由账号服务签发当前企业的新 `client_assertion` 和 `subject_token`，分别对应 `ap-client+jwt` 与 `ap-admin+jwt`。将 `scope` 设为实际获准的权限，以空格分隔，默认 `usage.read cost.read`。成功后脚本保存 `management_token` 并清除断言。令牌过期后需要重新签发断言，集合不保存私钥。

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

# InterviewMate 校内版账号和额度

同学凭用户名和密码自助注册，账号立即生效，赠送和付费余额均为 0。管理员通过 `/admin/` 增减分钟、重置密码和处理注销。Windows 客户端通过 Business API 开场、发心跳、结束并查余额与流水。

## 身份和计费

- Django 的 `AUTH_USER_MODEL` 是 `accounts.User`，直接映射 `interviewmate.users.user_id`。SQL 迁移 `004_campus_login` 将手机号和微信 OpenID 改为可空，并加入唯一用户名、密码哈希、后台角色和最后登录时间。Django 的 `0001_initial` 登记映射，业务表结构由 `accounts.manage` 管理。
- 注册时在同一事务创建普通账号和零余额。Admin 使用会话 Cookie 和 CSRF。桌面端使用 `ims_` Bearer 令牌。登录会话暂定 12 小时，每账号最多绑定三台设备，同时保留一个有效会话。场次进行中可用原会话重连。
- 在后台选择用户，点击「赠送或扣减分钟」，填写正整数分钟和原因。一次操作同时更新余额、流水和审计。同一请求 UUID 和相同参数返回原回执。正在面试时先留足已用未结算的秒数，余下部分才可扣减，先扣可用赠送余额，再扣可用付费余额。超出可扣额度返回 409。
- 开场成功后连续计时。连续 30 秒收不到心跳时按最后确认在线的时间结算。开场以当时可用秒数确定初始截止时间。管理员赠送时长时，仍在授权期内的场次同时延长，客户端由心跳获取新截止时间。到期场次先结算，新增时长可用于下次开场。已出正文的 SSE 可以完成。结算先扣赠送秒数，再扣付费秒数，重复结束返回原结算。停用普通账号时结算进行中的场次并撤销登录会话。
- 扣减分钟会同步缩短当前场次截止时间。可用时长扣到零时，Django 在同一事务中结束场次、结算已用时长并登记管理扣减。心跳及新推理请求据此更新授权。在途 ASR、排队与等待首段正文的回答每 5 秒及原截止时刻复核授权。已开始输出正文的回答在额度用尽后可收尾；撤销登录或停用账号仍会中断。
- 管理员在用户详情中点击「设置临时密码」，核实身份、填写原因并重置。旧令牌立即撤销，正在进行的场次结算。新登录响应中的 `must_change_password` 为真时，客户端应展示改密表单。该令牌可调用改密和退出接口，调用其他业务接口得到 `403 password_change_required`。改密成功后当前设备继续使用原令牌。临时密码在成功替换或再次重置时失效，本版没有额外的临时密码到期计时。
- 「永久注销」需要再次确认。系统先结算、撤销授权，再清除账号及设备的识别信息、清理分析副本。计费记录以原用户 UUID 保留，同名重新注册获得新的 UUID。知识库文件、向量及离线备份不在本轮清理范围内。

## 校内版数据库

`005_campus_minute_only` 删除扫码表 `login_attempts`、价目表 `billing_prices`、订单表 `payment_orders`、退款表 `refund_records` 和包月及体验表 `unlimited_periods`。迁移会先检查扫码、订单、退款和权益表为空。流水只接受赠送和扣时，开场按余额授出秒数。

Django 初始化引入 `django_session`、`django_admin_log`、`django_content_type`、`auth_permission`、`auth_group`、`auth_group_permissions`、`django_migrations`。后台用户仍使用 `interviewmate.users` 的 UUID。

## 迁移、创建管理员与启动

用专用 PostgreSQL 数据库。在 `.env` 设置 `IM_ACCOUNTS_DATABASE_URL`、独立随机值 `IM_DJANGO_SECRET_KEY`，并把访问主机加入 `IM_DJANGO_ALLOWED_HOSTS`。正式入口使用 HTTPS 和 `IM_DJANGO_SECURE_COOKIES=1`，回环 HTTP 验收使用 `0`。

按当前部署方式构建镜像，然后执行下列命令。前两条分别应用业务 SQL 和 Django 自身迁移。第三条交互式设置首个管理员的用户名与密码。

```sh
docker compose -f compose.yaml run --rm --no-deps asr python -m accounts.manage migrate
docker compose -f compose.yaml run --rm --no-deps asr python -m django migrate --settings=accounts.settings --noinput
docker compose -f compose.yaml run --rm --no-deps asr python -m django createsuperuser --settings=accounts.settings
docker compose -f compose.yaml up -d
```

仓库的组合启动示例中，Nginx 监听容器 `8000`，默认映射宿主机 `127.0.0.1:18085`。配置账号数据库后，`serve.py` 在回环 `9200` 启动 Django，Nginx 转发 `/v1/account/`、`/v1/interviews/` 和 `/admin/`，并提供镜像构建时收集的 Admin 静态文件。ASR 的示例上游端口为 `8001`，Answer 为 `9100` 至 `9103`。实际部署以该环境的路由为准。桌面端通过 HTTPS 上传 WAV，并在同一业务入口接收 SSE 回答。

在 Windows 单独联调 Business API 时，设置相同的数据库和密钥环境变量、执行两个迁移命令后，用 Selector 事件循环启动。

```powershell
uv run --no-project --with-requirements requirements-accounts.txt python -c 'import asyncio, uvicorn; config = uvicorn.Config("accounts.service:create_app", factory=True, host="127.0.0.1", port=18189); asyncio.Runner(loop_factory=asyncio.SelectorEventLoop).run(uvicorn.Server(config).serve())'
```

## 桌面接口

| 方法和路由 | 用途 |
| --- | --- |
| `POST /v1/account/register` | 传 `username`、`password`，返回用户 UUID 和零余额 |
| `POST /v1/account/login` | 传 `username`、`password`、`device_credential`、`device_name`，返回会话令牌 |
| `POST /v1/account/password/change` | 已登录用户提交 `old_password`、`new_password` 和 `confirm_password`。成功返回 204。学生的新密码最多 16 个字符，并接受 Django 口令策略校验 |
| `GET /v1/account/me` | 查询当前账号和登录会话 |
| `GET /v1/account/devices` | 查询本人已绑定的设备 |
| `DELETE /v1/account/devices/{device_binding_id}` | 解绑本人的指定设备 |
| `POST /v1/account/logout` | 撤销当前会话 |
| `GET /v1/account/balance` | 查赠送和付费秒数 |
| `GET /v1/account/ledger` | 查流水，支持 `offset` |
| `POST /v1/interviews/start` | 用 UUID `start_request_id` 开场。余额为 0 时返回 `409 balance_exhausted` |
| `GET /v1/interviews/{interview_id}` | 查询本登录会话的场次 |
| `POST /v1/interviews/{interview_id}/heartbeat` | 用递增的 `sequence` 确认在线 |
| `POST /v1/interviews/{interview_id}/end` | 结束并返回结算结果 |

桌面端后续请求带 `Authorization: Bearer <会话令牌>`。开场后，`/v1/audio/transcriptions` 和 `/v1/answers/stream` 还需带 `X-Interview-Session-Id`。用同一个 `question_id` 对应转写与回答。Answer 用认证得到的 `user_id` 调用已配置的 RAG API。

## 后台分析与权限

1. 从 Django Admin 打开「面试分析与运营统计」，选择日期查看注册、开场、实际消耗、赠扣流水，以及 ASR 和 Answer 的质量与耗时。活跃用户按窗口内开过场的用户去重。场次按开场日期，流水按入账日期，推理按归档日期统计。界面默认显示最近七天，每次查询读取数据库。
2. 超级管理员在「面试分析授权」为指定后台人员分别勾选「查看原文及播放音频」和「清理分析副本」。获准查看者可按用户名、用户 ID 或场次筛选，在题目详情里对照转写、回答、重试及音频。原文访问、播放和清理均留审计。
3. 清理时选一个用户或一场面试，填写原因并确认。事务立即移除结构化数据和音频索引，同时登记待删除对象。Django 的后台任务在对象存储可用时清除录音并重试失败操作。已登记清理的场次会拒绝迟到的归档，用户后续新开的场次可以正常采集。

服务端按用户 ID、场次 ID、问题 ID 关联两个阶段，每次实际推理请求独立计数。原始 WAV 写入私有 MinIO，转写、回答、音频索引和链路指标写入 PostgreSQL。客户端可随请求带 `X-Client-Version`，ASR 可报 `source=microphone|system|file`。未提供的音源、客户端版本或上游 Token 用量显示为空。回答首段耗时计到服务端交付首段正文；流式中断时保留已交付部分。运营页的成功率以已归档的请求为分母。异步缓冲有容量和字节上限，写入失败、进程异常退出或满载时可能缺样。服务端分析数据和 Windows 本地历史各自保留。

## 启用独立分析存储

在目标环境先以迁移账号依次执行前述两条迁移命令。业务 SQL `006` 至 `008` 落实账号、额度和分析表，Django `0002` 登记 Admin 模型。将首次创建管理员与迁移操作留给管理账号。日常运行使用非表所有者、无继承权限的登录角色。下例中的变量表示已在目标库创建的角色名。

```sh
psql "$MIGRATION_DATABASE_URL" -v django_role="$DJANGO_ROLE" -v asr_role="$ASR_ROLE" \
  -v answer_role="$ANSWER_ROLE" -v archive_role="$ARCHIVE_ROLE" -f accounts/runtime_permissions.sql
```

- Django 的 `IM_ACCOUNTS_DATABASE_URL` 指向业务角色。独立运行的 ASR 和 Answer 各自用只读鉴权角色设置同名变量，另用 `IM_ARCHIVE_DATABASE_URL` 写入分析表。使用 `serve.py` 集中启动时，通过 `IM_AI_AUTH_DATABASE_URL` 给推理子进程选择只读凭据。
- 给录音预建私有桶。在需要存取音频的进程配置 `IM_ARCHIVE_S3_ENDPOINT`、`IM_ARCHIVE_S3_BUCKET`、`IM_ARCHIVE_S3_ACCESS_KEY` 和 `IM_ARCHIVE_S3_SECRET_KEY`。独立部署时给 ASR 授予写入权限，给 Django 授予读取和删除权限。开启桶版本控制时，清理角色还需要列举和删除对象版本的权限。
- 暂停采集时，在推理进程移除 `IM_ARCHIVE_DATABASE_URL` 后重新加载配置即可。现有分析记录及待删除任务保留，Django 可继续处理清理。迁移及发布应保留数据库备份以便恢复。

验收脚本使用 `IM_ACCOUNTS_TEST_DATABASE_URL` 指定的一次性数据库，新建测试账号和额度。对预建的独立 MinIO 桶，可运行 `python verify_campus_archive.py --users 8 --storage s3`，核对每场结算、每条归档和 WAV 的 SHA-256。默认使用确定性模型替身。要测真实推理，另传 `--asr-url`、`--answer-url`、`--worker-models real` 和 `--wav`，指向接入同一验收库的隔离服务及语音样本。输出分别标记模型类型、并发数、成功样本和耗时。

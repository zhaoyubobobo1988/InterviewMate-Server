# InterviewMate 校内版账号和额度

同学凭用户名和密码自助注册，账号立即生效，赠送和付费余额均为 0。管理员通过 `/admin/` 赠送分钟。Windows 客户端通过 Business API 开场、发心跳、结束并查余额与流水。

## 身份和计费

- Django 的 `AUTH_USER_MODEL` 是 `accounts.User`，直接映射 `interviewmate.users.user_id`。SQL 迁移 `004_campus_login` 将手机号和微信 OpenID 改为可空，并加入唯一用户名、密码哈希、后台角色和最后登录时间。Django 的 `0001_initial` 登记映射，业务表结构由 `accounts.manage` 管理。
- 注册时在同一事务创建普通账号和零余额。Admin 使用会话 Cookie 和 CSRF。桌面端使用 `ims_` Bearer 令牌。登录会话暂定 12 小时，每账号最多绑定三台设备，同时保留一个有效会话。场次进行中可用原会话重连。
- 在后台选择用户，填写正整数分钟和原因后确认。发放请求的 UUID 同时标识审计记录和赠送流水。用同一 UUID 和相同参数重试会返回原回执。赠送、开场和结算先锁定同一用户行，再变更场次或余额。
- 开场成功后连续计时。连续 30 秒收不到心跳时按最后确认在线的时间结算。开场以当时可用秒数确定初始截止时间。管理员赠送时长时，仍在授权期内的场次同时延长，客户端由心跳获取新截止时间。到期场次先结算，新增时长可用于下次开场。已出正文的 SSE 可以完成。结算先扣赠送秒数，再扣付费秒数，重复结束返回原结算。停用普通账号时结算进行中的场次并撤销登录会话。

## 校内版数据库

`005_campus_minute_only` 删除扫码表 `login_attempts`、价目表 `billing_prices`、订单表 `payment_orders`、退款表 `refund_records` 和包月及体验表 `unlimited_periods`。迁移会先检查扫码、订单、退款和权益表为空。流水只接受赠送和扣时，开场按余额授出秒数。

Django 初始化引入 `django_session`、`django_admin_log`、`django_content_type`、`auth_permission`、`auth_group`、`auth_group_permissions`、`django_migrations`。后台用户仍使用 `interviewmate.users` 的 UUID。

## 迁移、创建管理员与启动

用专用 PostgreSQL 数据库。在 `.env` 设置 `IM_ACCOUNTS_DATABASE_URL`、独立随机值 `IM_DJANGO_SECRET_KEY`，并把访问主机加入 `IM_DJANGO_ALLOWED_HOSTS`。正式入口使用 HTTPS 和 `IM_DJANGO_SECURE_COOKIES=1`，回环 HTTP 验收使用 `0`。

按当前部署方式构建镜像，然后执行下列命令。前两条分别应用业务 SQL 和 Django 自身迁移。第三条交互式设置首个管理员的用户名与密码。

```sh
docker compose run --rm --no-deps asr python -m accounts.manage migrate
docker compose run --rm --no-deps asr python -m django migrate --settings=accounts.settings --noinput
docker compose run --rm --no-deps asr python -m django createsuperuser --settings=accounts.settings
docker compose up -d
```

Nginx 监听容器 `8000`，默认映射宿主机 `127.0.0.1:18085`。配置账号数据库后，`serve.py` 在回环 `9200` 启动 Django，Nginx 转发 `/v1/account/`、`/v1/interviews/` 和 `/admin/`，并提供镜像构建时收集的 Admin 静态文件。ASR 的上游端口为 `8001`，Answer 为 `9100` 至 `9103`。校内版用 HTTP 上传 WAV，再通过 SSE 接收回答。

在 Windows 单独联调 Business API 时，设置相同的数据库和密钥环境变量、执行两个迁移命令后，用 Selector 事件循环启动。

```powershell
uv run --no-project --with-requirements requirements-accounts.txt python -c 'import asyncio, uvicorn; config = uvicorn.Config("accounts.service:create_app", factory=True, host="127.0.0.1", port=18189); asyncio.Runner(loop_factory=asyncio.SelectorEventLoop).run(uvicorn.Server(config).serve())'
```

## 桌面接口

| 方法和路由 | 用途 |
| --- | --- |
| `POST /v1/account/register` | 传 `username`、`password`，返回用户 UUID 和零余额 |
| `POST /v1/account/login` | 传 `username`、`password`、`device_credential`、`device_name`，返回会话令牌 |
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

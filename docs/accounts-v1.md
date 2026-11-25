# InterviewMate 用户系统 V1

Business API 管理 PostgreSQL 账号、设备、登录会话、面试场次、余额和流水。运维命令可以查用户、停用、恢复和代解绑。

业务路由和 PostgreSQL 查询使用异步 I/O。各进程在启动时创建 psycopg 异步连接池，等连接或数据库返回时，事件循环可以处理其他请求。涉及同一账号的开场、心跳、设备切换和结算仍由 PostgreSQL 行锁保护。

## 注册、登录和设备

- 首次注册使用已验证的微信 OpenID 和短信手机号创建固定的 UUID `user_id`。一套用户库对应一个微信应用。手机号按 E.164 格式传入，与 OpenID 分别唯一。
- 同一台电脑使用持久保存的 32 字节随机设备凭据。登录后最多占一个设备名额，每个账号最多三个有效绑定。绑定更新在锁定账号的事务内完成。
- 登录会话暂定 12 小时，数据库只保存会话令牌和设备凭据的摘要。空闲时，新登录撤销该账号的旧会话。面试期间保留当前登录，同一台电脑可用原会话重连。退出、解绑当前设备或停用账号时结算关联场次。
- 真实扫码回调、短信服务和桌面端登录入口待接。内部方法 `AccountStore.sign_in_verified()` 只接收认证提供方已经验证的身份。`test_accounts.py` 通过该方法构造验证成功的测试账号。

## 在本地启动

先为隔离测试建空的 PostgreSQL 数据库，将连接串放入当前进程的 `IM_ACCOUNTS_DATABASE_URL` 环境变量。账号迁移写入 `interviewmate` schema，每个版本保留一条迁移记录。`001_accounts` 建立账号、设备、登录会话和审计表。`002_membership` 增加扫码请求、会员权益、计费和面试场次表。`003_interviews` 增加开场幂等键、心跳序号、授权截止和预留秒数，并限制每个账号最多一个未撤销登录和一场进行中的面试。

知识库的文档、版本和向量片段由 `rag.migrate` 在 `interviewmate_rag` schema 管理。

```powershell
uv run --no-project --with-requirements requirements-accounts.txt python -m accounts.manage migrate
@'
import asyncio
import uvicorn

config = uvicorn.Config("accounts.service:create_app", factory=True, host="127.0.0.1", port=18189)
with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
    runner.run(uvicorn.Server(config).serve())
'@ | uv run --no-project --with-requirements requirements-accounts.txt python -
```

| 方法和路由 | 用途 |
| --- | --- |
| `GET /v1/account/me` | 查询当前登录账号和会话 |
| `GET /v1/account/devices` | 列出本人已绑定的设备 |
| `DELETE /v1/account/devices/{device_binding_id}` | 解绑本人的指定设备 |
| `POST /v1/account/logout` | 关闭当前会话 |
| `GET /v1/account/balance` | 查询赠送和付费秒数 |
| `GET /v1/account/ledger` | 查询余额流水 |
| `POST /v1/interviews/start` | 用 UUID `start_request_id` 开场或获取该次开场记录 |
| `GET /v1/interviews/{interview_id}` | 查询本登录会话的场次 |
| `POST /v1/interviews/{interview_id}/heartbeat` | 用递增的 `sequence` 确认在线 |
| `POST /v1/interviews/{interview_id}/end` | 结束并返回结算结果 |

请求使用 `Authorization: Bearer <会话令牌>`。管理命令通过受信任的运维终端和数据库凭据执行。正式管理入口建立后，操作者标识应来自经过认证的管理员。

```powershell
uv run --no-project --with-requirements requirements-accounts.txt python -m accounts.manage list-users --status active
uv run --no-project --with-requirements requirements-accounts.txt python -m accounts.manage set-status <USER_UUID> disabled --actor <ADMIN>
uv run --no-project --with-requirements requirements-accounts.txt python -m accounts.manage unbind-device <USER_UUID> <DEVICE_UUID> --actor <ADMIN>
```

将临时数据库的连接串设置为 `IM_ACCOUNTS_TEST_DATABASE_URL` 后运行账号测试。测试只模拟微信和短信核验成功，使用实际业务方法为测试账号签发会话令牌。HTTPX 携带令牌调用真实业务路由，直接检查 PostgreSQL 的设备、场次、余额和扣时流水。并发用例验证同一场重复结算只扣一次，以及一个账号等待行锁时其他账号仍可开场。

```powershell
uv run --no-project --with-requirements requirements-accounts.txt --with pytest --with httpx==0.28.1 python -m pytest -q test_accounts.py
```

## 转写与回答联调

迁移完成后，通过 `serve.py` 启动带 `IM_ACCOUNTS_DATABASE_URL` 的实例。Nginx 将账号与场次请求交给 Business API，转写和回答各走自己的进程。开场成功后，客户端以会话令牌和 `X-Interview-Session-Id` 分别请求 `/v1/audio/transcriptions` 和 `/v1/answers/stream`，以相同的 `question_id` 对应转写与回答。Answer 将认证得到的 `user_id` 交给 RAG。

服务端从开场开始连续计时。30 秒内未收到新心跳便按最后确认在线的时间结算。按分钟场次先扣赠送秒数，余下再扣付费秒数。到达授权截止时间后，新题被拒绝，尚未出正文的请求被取消。已经发送正文的 SSE 流可以发完。

Windows 登录和场次界面待接。旧访问密钥名下的数据需要明确原账号与新 UUID 的对应关系后再迁移。

# InterviewMate Server · 面试练习服务端

为 [InterviewMate 桌面端](https://github.com/zhaoyubobobo1988/InterviewMate) 提供语音转写、流式回答、账号和个人知识库功能。可以单独运行语音服务，或按需启用账号和文档检索。

| 模块 | 代码 | 职责 |
| --- | --- | --- |
| 语音 | [app.py](app.py)、[scheduler.py](scheduler.py) | 接收 WAV 或实时音频，按用户调度 Qwen3-ASR 推理 |
| 回答 | [answer_worker.py](answer_worker.py)、[answers.py](answers.py) | 按问题组织提示词与检索证据，通过 SSE 逐段返回回答 |
| 账号 | [accounts/](accounts/) | 处理登录、场次、心跳、时长结算和 Django 管理后台 |
| 知识库 | [rag/](rag/) | 解析文档，构建个人索引，执行向量检索、BM25、RRF 融合与重排 |

完整安装、升级和验收步骤见[服务端部署指南](DEPLOY.zh-CN.md)。

## 启动语音服务

准备 Linux、Python 3.11 或更新版本、Docker Compose、NVIDIA GPU 及 NVIDIA Container Toolkit。默认镜像使用 CUDA 12.8 和 PyTorch 2.8。模型由下载脚本从 ModelScope 获取，脚本校验文件大小和 SHA-256。

```sh
cp .env.example .env
```

在本地 `.env` 中填入独立随机生成的 `ASR_API_KEY`，并设置 `ASR_GPU_ID`。可用 `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` 生成密钥。启用流式回答还需设置 `AI_API_KEY`、`AI_API_BASE_URL` 和 `AI_MODEL`。上游模型密钥仅保存在服务端。

```sh
mkdir -p users
test -f users/registry.json || printf '{"users": []}\n' > users/registry.json
sh download.sh
sh build.sh
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers test_answer_worker
docker compose up -d
docker compose ps
curl http://127.0.0.1:18085/health
```

默认仅监听本机回环地址，采用 API 密钥鉴权。普通请求附带 `Authorization: Bearer <服务密钥>`。默认推理后端是 Transformers，可选配置见 [compose.vllm.yaml](compose.vllm.yaml)。

## 接入桌面端

桌面端需要登录账号和可用时长。请先按[账号与管理后台](docs/accounts-v1.md)准备独立 PostgreSQL 数据库，配置 Django 密钥、允许的主机名，执行迁移并创建管理员。账号模式使用 `docker compose -f compose.yaml`。为客户端配置受信任的 HTTPS 入口，确保反向代理支持流式响应和 WebSocket。

录音与回答归档默认关闭。需要采集时，请按[归档部署与验收](docs/accounts-v1.md#启用独立分析存储)配置私有存储、Redis 和数据库权限，并叠加 `compose.archive.yaml` 启动归档 Worker 与定时补偿。可先运行 `python tools/test_archive_compose.py` 在隔离的 Linux 容器中验收，无需 GPU。

| 接口 | 用途 |
| --- | --- |
| `GET /health` | 检查语音服务是否就绪 |
| `POST /v1/audio/transcriptions` | 提交 16 kHz、单声道、PCM16 WAV，最长 300 秒 |
| `WS /v1/audio/live` | 实时提交音频帧 |
| `POST /v1/answers/stream` | 流式回答 |
| `GET /v1/knowledge/documents` | 查询当前用户的文档和索引状态 |

个人知识库需要单独配置数据库、对象存储、任务队列和检索模型。详见[个人知识库部署](docs/personal-rag-v1.md)。默认语音服务不会自动创建这些资源。

## 数据与测试

模型权重、账号、密钥、上传文件、录音、运行日志和生产部署配置均不随源码提供。启用分析归档前请确认用户知情同意、存储权限和保留期限。使用外部模型时，请核对会发送给模型的音频、文本和图片范围。

基础测试命令见上文。开发环境可运行 `python -m pytest -q`。数据库和对象存储集成测试应连接一次性测试资源，避免使用业务库。

## 许可证

本项目的原创代码采用 [MIT 许可证](LICENSE)。第三方依赖、模型和相关资源保留各自的许可。分词器数据和重排模板的来源见 [NOTICE](rag/tokenizer_data/NOTICE.md)，许可见 [Apache License 2.0](rag/tokenizer_data/LICENSE)。

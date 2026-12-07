# InterviewMate Server

独立部署的 Python 服务，提供 Qwen3-ASR-1.7B GPU 转写、按用户调度和流式 AI 回答。Windows 桌面程序通过 HTTP 调用。 [InterviewMate 客户端](https://github.com/zhaoyubobobo1988/InterviewMate)

## 环境

需要 Linux、Docker Compose、NVIDIA GPU 和可用的 NVIDIA Container Toolkit。当前镜像采用 PyTorch 2.8.0 / CUDA 12.8、qwen-asr 0.0.6 和 Transformers 4.57.6；宿主机驱动需要支持相应 CUDA 运行时。

模型从 ModelScope 的固定 revision 下载到 `models/Qwen3-ASR-1.7B`，下载时校验大小和 SHA-256。模型不随 Git 仓库提交。

## 配置与启动

在本目录执行：

```sh
cp .env.example .env
# 编辑 .env：替换 ASR_API_KEY，选择要使用的 ASR_GPU_ID。
mkdir -p users
test -f users/registry.json || printf '{"users": []}\n' > users/registry.json
sh download.sh
sh build.sh
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers test_answer_worker
docker compose up -d
docker compose ps
docker compose logs --tail 60 asr
```

`.env` 中的 `ASR_API_KEY` 是本服务专用密钥，不是云平台的密钥。默认绑定 `127.0.0.1:18085`；若客户端在另一台电脑，按实际网络环境将 `ASR_BIND_HOST` 设置为服务器可访问的内网地址。`ASR_GPU_ID` 可使用 GPU 编号或 UUID，应先确认目标 GPU 的可用资源。

客户端填写的根地址形如 `http://<服务器地址>:18085/v1`，并填写同一服务密钥。`.env`、模型和日志均被 Git 忽略。

## API

- `GET /health` 返回就绪状态、推理后端和公共热词数量。
- `POST /v1/audio/transcriptions`：使用 `Authorization: Bearer <服务密钥>`。
- multipart 字段：`file`、`model=Qwen/Qwen3-ASR-1.7B`、`response_format=json`。
- 音频：16 kHz、单声道、PCM16 WAV，最多 300 秒（5 分钟）、15 MiB。支持客户端“长音频处理”整段上传，两条语音接口共用这个上限。时长与文件大小分别校验；5 分钟标准音频含 WAV 头约 9.16 MiB。
- 可选 `prompt`：本次音频的专业词汇上下文，最多 4000 字符。
- 返回 `text`，另附识别语言、接口处理耗时和本次上下文 SHA-256。
- 新增 `request_id`、`queue_ms`、`inference_ms`、`batch_size`，原有客户端仍读取 `text`。
- `GET /v1/asr/status`：同样需要 Bearer Key，返回当前负载、配置和累计计数；个人 Key 只显示自己的未完成数量，原服务 Key 可查看所有用户的未完成数量。

## 多用户调度与个人 Key

服务使用一个 Uvicorn worker 和一份 Qwen 模型，按用户轮转处理音频。Transformers 后端按固定批次推理，Compose 默认留 20 毫秒凑批，最多合并 32 条及 300 秒音频。单条有效录音最长 300 秒。超过合批时长的有效录音会单独执行，批次做完后继续取下一批。

2026-11-18 在 测试 GPU 上用当时的 Transformers 调度器做隔离测试。32 条各 3.75 秒的合成音频实际合成一批，模型推理用时 1.40 秒。12 条各 30 秒的音频同步入队，每个候选预算测两轮，当时排队期限为 3 秒。

| 单批音长预算 | 实际完成的批次 | 每轮完成／超时 |
| --- | --- | --- |
| 120 秒 | 4＋4 | 8／4 |
| 180 秒 | 6＋6 | 12／0 |
| 240 秒 | 8＋4 | 12／0 |

180 秒在本次测试中达到了 240 秒的成功数，并缩短了首批耗时。测试直接在进程内入队，耗时不含 HTTP 传输；未测试 32 条各 30 秒的 960 秒组合。

当前 Compose 配置允许每人同时保有 2 条已进入调度器的请求，全局允许 50 条和合计 1500 秒音频。容量用完时，请求保持连接，音频暂存在上传临时文件中，空出容量后再解码并调度。排队时间包含等待容量和进入调度器后的等待，可通过状态接口的 `waiting_for_capacity` 看到等待容量的请求数。客户端断开后取消等待中的请求，已开始的计算在模型返回前继续计入容量。

服务启动时用无声短音频预热，成功后进入 `ready`。`/v1/asr/status` 返回实际生效的调度配置。2026-11-18 的配置和结果见 [部署记录](docs/multiuser-asr-deployment.md) 与 [50 × 30 秒测试](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/docs/asr-50x30s-load-test-20261118.md)。

原来的 `ASR_API_KEY` 保持可用，身份为 `legacy`。所有使用同一 Key 的电脑共享这个身份及限额；需要按人管理时，每人必须使用独立 Key。不能通过提交一个 user_id 字段冒充其他用户。

在服务目录创建个人接入文件（明文只保存在指定文件，命令不打印 Key）：

```sh
python users.py --registry users/registry.json add colleague-1 --credential-file credentials/colleague-1.json
python users.py --registry users/registry.json list
python users.py --registry users/registry.json disable colleague-1
```

registry.json 只保存摘要与启用状态；通过临时文件原子替换，下一次个人 Key 请求会重新加载，不需要重载 GPU 模型。不要并行运行多个管理命令。明文接入文件按人私下交给对应使用者，不上传 Git；停用个人 Key 不影响其他用户。

用户在现有客户端填写相同根地址与模型名、各自的 Key 即可使用。多人同时录音与长时间使用仍需按实际语音节奏测试；只完成短突发测试不能推出持续可用人数。

`hotwords.txt` 每个非空行是一条公共术语。服务启动时将其组成模型 `context`；客户端个人热词以本次 `prompt` 追加，不修改公共词表。热词参与识别推理，不执行事后强制文字替换，也不保证所有术语一定正确。

修改公共词表后执行 `docker compose restart asr`。停止服务使用 `docker compose down`，该命令不删除模型。

桌面客户端配置服务地址和密钥后，在客户端仓库运行 `node scripts/verify-asr-client.cjs`，用两条合成音频验证鉴权和实际转写。
## 服务端回答

普通录音和实时音频由 ASR 返回最终转写，客户端随后向 Answer 服务发起 SSE 请求。部署时在私有 .env 填写 AI_API_KEY、AI_API_BASE_URL、AI_MODEL。留空供应商密钥时仍可调用 ASR。两条通道均使用用户自己的服务密钥。

容器通过 `python serve.py` 启动 Nginx、一个 ASR 进程和四个 Answer 进程。Nginx 将回答请求分给当前连接最少的 Answer 进程。API 进程监听容器回环地址，Answer 进程持有 DeepSeek 凭据并经 Nginx 返回 SSE。

Nginx 统一接入。ASR 进程提供 POST /v1/audio/transcriptions 和 WS /v1/audio/live，其内部只初始化一次 vLLM。实时上传每帧 100 ms，提交后返回一次最终转写。录音请求接受 question_id，响应同时携带 question_id 和 ASR request_id。

校园客户端先提交转写，然后将本题和回答设置一起 POST 到 `/v1/answers/stream`。`/v1/answers` 接受相同请求。每条 SSE 携带 question_id、answer_request_id 和已提交的 ASR request_id。个人资料开启时额外传 `knowledge_mode=server`。校园协议、发布顺序及回滚见 [校园 Answer 发布说明](docs/campus-stateless-answer.md)。

每个 Answer 进程默认允许 50 道题执行、75 道题等待及 50 条 DeepSeek HTTPX 连接。四进程合计最多 200 道题执行、300 道题等待及 200 条上游连接。新回答入口队满时返回 HTTP 503 和 answer_overloaded，已入队请求等待满 30 秒时通过 SSE 返回 answer_queue_timeout。容器内共用 8 CPU 配额。

API 密钥直连部署支持 `POST /v1/answer-context`、contextId 和 `POST /v1/audio/answers`。默认 `docker compose` 自动加载 `compose.override.yaml`，继续使用原有 answer-contexts 卷。显式选择直连配置文件时一并指定 `-f compose.override.yaml`。校园部署显式选择 `-f compose.yaml`，由请求提供设置。

## 校内版账号和管理员后台

配置 PostgreSQL 后，Django Business API 提供用户名密码注册、登录、场次和扣时。管理员通过 /admin/ 搜索用户、查看设备与流水、赠送分钟和停用账号。部署、初始化和验证步骤见 [校内版账号指南](docs/accounts-v1.md)。

## vLLM 连续批处理

默认启动使用 Transformers。叠加 `compose.vllm.yaml` 可选用 vLLM 0.14.0。该版本与 qwen-asr 0.0.6 配套，镜像沿用本地权重，包含 Triton 初始化所需的编译器。两个后端均支持音频转写和个人热词。

请求按用户轮转进入队列。vLLM 后端有空位时立即提交音频，每条识别完成后单独返回并释放位置。`ASR_VLLM_MAX_SEQS` 默认 32，同时限制应用放行的请求数和引擎序列数。`ASR_BATCH_AUDIO_SECONDS` 和 `ASR_BATCH_WAIT_MS` 用于 Transformers 固定批次。vLLM 依据引擎的计算和缓存预算安排音频。

在 测试 GPU 上同时提交 128 条各 18 秒录音时，推理峰值为 32 条，合计 576 秒音频。请求全部完成，其中 32 条等待识别超过 3 秒后仍成功转写。

vLLM 设 `ASR_VLLM_GPU_MEMORY_UTILIZATION=0.28`，用于模型、推理以及 KV 缓存的显存预算。引擎单步最多处理 4096 个 token，支持分段预填充。Compose 为 Triton 提供 128 MiB 的独立编译缓存，根文件系统以只读方式挂载。vLLM 转写响应的 `batch_size=1` 表示一次给引擎提交一条音频。使用 `/health.scheduler.running` 观察当前处理中的请求数。 [vLLM 调优文档](https://docs.vllm.ai/en/v0.14.0/configuration/optimization/)

准备好上文的模型与 `.env` 后，在服务目录构建镜像。切换部署时 `up` 会重建 `asr` 容器。

```sh
docker compose build asr
docker compose -f compose.yaml -f compose.override.yaml -f compose.vllm.yaml config --quiet
docker compose -f compose.yaml -f compose.override.yaml -f compose.vllm.yaml build asr
docker compose -f compose.yaml -f compose.override.yaml -f compose.vllm.yaml up -d --no-deps --no-build asr
```

就绪后 `GET /health` 返回 `backend: vllm`。直连部署切回固定批次时执行 `docker compose up -d --no-deps --no-build asr`。

### 复跑混合音长

将至少五条不同的 30 秒、16 kHz 单声道 PCM16 WAV 放到测试目录。脚本从五条录音分别截取 5、10、20、30、5 秒，先同时提交前四条，再在第一条 5 秒音频返回后补发第五条。每条的调度、首尾 token 和返回时间写入 JSON。 [合成音频准备](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/docs/asr-computer-50x30s-inputs.md)

```sh
AUDIO_DIR=/absolute/path/to/synthetic-wavs
mkdir -p logs
docker compose -f compose.yaml -f compose.override.yaml -f compose.vllm.yaml run -T --rm --no-deps \
  -v "$AUDIO_DIR:/audio:ro" asr sh -c '
    python /app/bench_vllm.py --model /models/Qwen3-ASR-1.7B \
      --input /audio --output /tmp/vllm-continuous.json >&2 &&
    cat /tmp/vllm-continuous.json
  ' > logs/vllm-continuous.json
```

2026-11-18 在 测试 GPU 上，从引擎内提交开始计时，三轮共 15 条均正常返回。第一轮依次在 282、488、574、881、1211 ms 返回，对应原始 5 秒、10 秒、补发 5 秒、20 秒、30 秒。补发 5 秒与原始 30 秒共享 21 次引擎迭代，先于原始 20 秒和 30 秒返回。该结果适用于这组预加载合成音频和 4 个并发位置。

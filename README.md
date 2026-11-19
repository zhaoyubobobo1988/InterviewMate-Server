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
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers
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

服务使用一个 Uvicorn worker 和一份 Qwen 模型。请求进入按用户轮转的有限队列，按批将独立音频和对应 context 送进模型。Compose 与 `.env.example` 的凑批窗口为 20 ms，每批同时受 `ASR_BATCH_SIZE=32` 条和 `ASR_BATCH_AUDIO_SECONDS=300` 秒限制。单条音频最多 300 秒，因此单批可以容纳一条 300 秒长音频、10 条各 30 秒的音频，或符合总时长的 32 条短音频。单条时长超过所配置批次预算会在入队前明确拒绝。当前 Transformers 调用结束后会分发整批结果，再执行下一批；长音频也受现有公平队列和排队超时策略约束。

升级已有部署以支持 5 分钟录音时，需将 `.env` 中的 `ASR_BATCH_AUDIO_SECONDS` 和 `ASR_MAX_AUDIO_SECONDS` 都设为至少 300；已有更大的在途预算可以保留。只更新代码不会覆盖已有 `.env`。

2026-11-18 在 测试 GPU 上用相同镜像和正式调度器做隔离测试。32 条各 3.75 秒的合成音频实际合成一批，模型推理用时 1.40 秒。12 条各 30 秒的音频同步入队，每个候选预算测两轮，排队上限为 3 秒。

| 单批音长预算 | 实际完成的批次 | 每轮完成／超时 |
| --- | --- | --- |
| 120 秒 | 4＋4 | 8／4 |
| 180 秒 | 6＋6 | 12／0 |
| 240 秒 | 8＋4 | 12／0 |

180 秒在本次测试中达到了 240 秒的成功数，并缩短了首批耗时。测试直接在进程内入队，耗时不含 HTTP 传输；未测试 32 条各 30 秒的 960 秒组合。

当前 Compose 部署参数为每人执行与排队合计最多 2 条，全局最多 50 条及 1500 秒音频。等待开始识别最多 3000 ms，超时返回 `503 / queue_deadline_exceeded`；个人超额返回 `429 / user_limit`，全局满载返回 `503 / server_busy`。这些值是部署配置，不构成端到端延迟或支持人数的承诺。已经开始的计算在客户端断开后仍计入容量，直到真实执行完成。

服务启动时会用无声短音频预热批量推理路径，成功后才进入 ready。2026-11-18 为对比 50 条 30 秒音频，部署配置从 1000 ms 排队、90 秒在途、30 秒每批预算调整为 3000 / 1500 / 120。支持 5 分钟长音频后，源码 `Limits` 的独立启动缺省值为 500 ms、300 秒在途与 300 秒每批预算；当前部署值由环境变量明确传入，应以运行时 `/v1/asr/status` 为准。之前的部署过程见 [部署记录](docs/multiuser-asr-deployment.md)，调整前结果见 [50 × 30 秒测试](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/docs/asr-50x30s-load-test-20261118.md)。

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

当前版本支持识别后直接调用 DeepSeek，以及手动文字提问的 SSE 回答。部署时在私有 `.env` 填写 `AI_API_KEY`、`AI_API_BASE_URL`、`AI_MODEL`；留空密钥可继续仅使用ASR。客户端使用个人服务密钥，供应商密钥留在服务器。

服务端回答使用 `/v1/answer-context`、`/v1/answers`、`/v1/audio/answers`。单个 Uvicorn worker 按鉴权身份隔离上下文和回答锁。 [接口协议与验收记录](docs/server-answers.md)

## vLLM 连续批处理

默认启动使用 Transformers。叠加 `compose.vllm.yaml` 可选用 vLLM 0.14.0。该版本与 qwen-asr 0.0.6 配套，镜像沿用本地权重，包含 Triton 初始化所需的编译器。两个后端都使用现有的转写、语音回答和个人热词接口。

请求按用户轮转进入队列。vLLM 后端有空位时立即提交音频，每条识别完成后单独返回并释放位置。`ASR_VLLM_MAX_SEQS` 默认 32，同时限制应用放行的请求数和引擎序列数。`ASR_BATCH_AUDIO_SECONDS` 默认 300 秒，限制正在识别的音频合计时长。`ASR_BATCH_WAIT_MS` 供 Transformers 的固定批次使用。

服务默认允许多个用户同时提交合计 32 条音频。32 条各 3.75 秒合计 120 秒，可以全部提交到引擎。32 条各 30 秒合计 960 秒，在全局待处理上限 50 条和 1500 秒内，首批最多放行 10 条，其余按用户轮转补位，适用 3000 ms 排队期限。每个用户默认最多有 2 条未完成请求。

vLLM 设 `ASR_VLLM_GPU_MEMORY_UTILIZATION=0.28`，用于模型、推理以及 KV 缓存的显存预算。按 A40 实测值，隔离引擎使整卡显存峰值从 5,691 MiB 增至 18,644 MiB。引擎单步最多处理 4096 个 token，长提示词可分段预填充。vLLM 转写响应的 `batch_size=1` 表示一次给引擎提交一条音频。使用 `/health.scheduler.running` 观察当前处理中的请求数。 [vLLM 调优文档](https://docs.vllm.ai/en/v0.14.0/configuration/optimization/)

准备好上文的模型与 `.env` 后，在服务目录构建镜像。切换部署时 `up` 会重建 `asr` 容器。

```sh
docker compose build asr
docker compose -f compose.yaml -f compose.vllm.yaml config --quiet
docker compose -f compose.yaml -f compose.vllm.yaml build asr
docker compose -f compose.yaml -f compose.vllm.yaml up -d --no-deps --no-build asr
```

就绪后 `GET /health` 返回 `backend: vllm`。需要切回固定批次时，用基础配置执行 `docker compose -f compose.yaml up -d --no-deps --no-build asr`。

### 复跑混合音长

将至少五条不同的 30 秒、16 kHz 单声道 PCM16 WAV 放到测试目录。脚本从五条录音分别截取 5、10、20、30、5 秒，先同时提交前四条，再在第一条 5 秒音频返回后补发第五条。每条的调度、首尾 token 和返回时间写入 JSON。 [合成音频准备](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/docs/asr-computer-50x30s-inputs.md)

```sh
AUDIO_DIR=/absolute/path/to/synthetic-wavs
mkdir -p logs
docker compose -f compose.yaml -f compose.vllm.yaml run -T --rm --no-deps \
  -v "$AUDIO_DIR:/audio:ro" asr sh -c '
    python /app/bench_vllm.py --model /models/Qwen3-ASR-1.7B \
      --input /audio --output /tmp/vllm-continuous.json >&2 &&
    cat /tmp/vllm-continuous.json
  ' > logs/vllm-continuous.json
```

2026-11-18 在 测试 GPU 上，从引擎内提交开始计时，三轮共 15 条均正常返回。第一轮依次在 282、488、574、881、1211 ms 返回，对应原始 5 秒、10 秒、补发 5 秒、20 秒、30 秒。补发 5 秒与原始 30 秒共享 21 次引擎迭代，先于原始 20 秒和 30 秒返回。该结果适用于这组预加载合成音频和 4 个并发位置。

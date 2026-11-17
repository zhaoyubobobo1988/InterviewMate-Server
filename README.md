# Qwen3-ASR-1.7B 语音识别服务

独立的 GPU 语音转写服务，供 InterviewMate 或其他兼容客户端调用。服务代码不包含模型权重、真实密钥或特定服务器的 GPU UUID。

## 环境

需要 Linux、Docker Compose、NVIDIA GPU 和可用的 NVIDIA Container Toolkit。当前镜像采用 PyTorch 2.8.0 / CUDA 12.8、qwen-asr 0.0.6 和 Transformers 4.57.6；宿主机驱动需要支持相应 CUDA 运行时。

模型从 ModelScope 的固定 revision 下载到 `models/Qwen3-ASR-1.7B`，下载时校验大小和 SHA-256。模型不随 Git 仓库提交。

## 配置与启动

在本目录执行：

```sh
cp .env.example .env
# 编辑 .env：替换 ASR_API_KEY，选择要使用的 ASR_GPU_ID。
sh download.sh
sh build.sh
docker compose run --rm --no-deps asr python -m unittest -v test_app
docker compose up -d
docker compose ps
docker compose logs --tail 60 asr
```

`.env` 中的 `ASR_API_KEY` 是本服务专用密钥，不是云平台的密钥。默认绑定 `127.0.0.1:18085`；若客户端在另一台电脑，按实际网络环境将 `ASR_BIND_HOST` 设置为服务器可访问的内网地址。`ASR_GPU_ID` 可使用 GPU 编号或 UUID，应先确认目标 GPU 的可用资源。

客户端填写的根地址形如 `http://<服务器地址>:18085/v1`，并填写同一服务密钥。`.env`、模型和日志均被 Git 忽略。

## API

- `GET /health`：返回就绪状态和公共热词数量，不执行转写。
- `POST /v1/audio/transcriptions`：使用 `Authorization: Bearer <服务密钥>`。
- multipart 字段：`file`、`model=Qwen/Qwen3-ASR-1.7B`、`response_format=json`。
- 音频：16 kHz、单声道、PCM16 WAV，最多 30 秒、2 MiB。
- 可选 `prompt`：本次音频的专业词汇上下文，最多 4000 字符。
- 返回 `text`，另附识别语言、接口处理耗时和本次上下文 SHA-256。

`hotwords.txt` 每个非空行是一条公共术语。服务启动时将其组成模型 `context`；客户端个人热词以本次 `prompt` 追加，不修改公共词表。热词参与识别推理，不执行事后强制文字替换，也不保证所有术语一定正确。

修改公共词表后执行 `docker compose restart asr`。停止服务使用 `docker compose down`，该命令不删除模型。

桌面客户端已配置该服务后，可在仓库根目录运行 `node server/qwen-asr/verify_client.cjs` 测试健康、鉴权和两条自拟合成音频；这会实际调用识别服务。

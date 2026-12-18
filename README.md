<div align="center">

<img src="https://raw.githubusercontent.com/zhaoyubobobo1988/InterviewMate/v1.0.3/build/icon.png" width="92" height="92" alt="">

<h1>InterviewMate Server</h1>

**简体中文** · [English](README.en.md)

为面试练习提供语音转写、流式回答、账号管理和个人知识库。

[![GitHub Actions 测试状态](https://github.com/zhaoyubobobo1988/InterviewMate-Server/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zhaoyubobobo1988/InterviewMate-Server/actions/workflows/ci.yml) [![最新版本](https://img.shields.io/github/v/release/zhaoyubobobo1988/InterviewMate-Server?label=release&color=316e69)](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/latest) [![MIT 许可证](https://img.shields.io/github/license/zhaoyubobobo1988/InterviewMate-Server?color=a06422)](LICENSE)

[部署方式](#选择部署方式) · [桌面端接入](#桌面端接入) · [完整部署指南](DEPLOY.zh-CN.md) · [客户端下载](https://github.com/zhaoyubobobo1988/InterviewMate#下载与安装)

</div>

## 选择部署方式

| 目标 | 需要准备 | 从哪里开始 |
| --- | --- | --- |
| 配合桌面端练习 | NVIDIA GPU、专用 PostgreSQL 数据库、自有域名和可信证书 | [准备环境](#准备环境) → [桌面端接入](#桌面端接入) |
| 只调用语音 API | NVIDIA GPU 和本机生成的 API 密钥 | [准备环境](#准备环境) → [独立语音服务](#独立语音服务) |
| 无 GPU 验证归档 | Linux、Python 3.11+、Docker 和 Compose | [隔离测试](#隔离测试) |

要生成参考回答，还需配置兼容的上游模型。个人知识库和录音归档按需启用。

**v1.0.1 发布文件**　[源码包](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/InterviewMate-Server-1.0.1.tar.gz) · [部署指南](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/DEPLOY.zh-CN.md) · [SHA-256 校验文件](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/SHA256SUMS.txt)

<details>
<summary>从发布包安装或从旧版本升级</summary>

将上面三个附件下载到同一目录，校验成功后再解压。GitHub 自动生成的 Source code 压缩包不适用这份校验文件。

```sh
sha256sum -c SHA256SUMS.txt
tar -xzf InterviewMate-Server-1.0.1.tar.gz
cd InterviewMate-Server-1.0.1
```

已解压源码包时，跳过下方的 Git 克隆步骤。升级前请备份数据库、卷和本地配置，保留原 Compose 项目名。先在备份副本上验证迁移，尤其要核对 [005_campus_minute_only 的清理条件](docs/accounts-v1.md#校内版数据库)。停用与回滚步骤见[部署指南第 7 节](DEPLOY.zh-CN.md#7-暂停排障和回滚)。

</details>

## 准备环境

以下命令用于首次部署。准备 Linux、Git、Python 3.11+、Docker Compose v2 或更新版本、NVIDIA 驱动和 NVIDIA Container Toolkit。默认镜像使用 CUDA 12.8 和 PyTorch 2.8。

```sh
git clone https://github.com/zhaoyubobobo1988/InterviewMate-Server.git
cd InterviewMate-Server
docker compose version
nvidia-smi
```

### 初始化本地配置

在项目根目录创建账号清单和本机专用的 `.env`。已有文件会保留。以下命令会为新配置生成随机语音服务密钥。

```sh
mkdir -p users
test -f users/registry.json || printf '{"users":[]}\n' > users/registry.json
python3 - <<'PY'
import os
import secrets
from pathlib import Path

if not Path(".env").exists():
    os.umask(0o077)
    template = Path(".env.example").read_text(encoding="utf-8")
    key = secrets.token_hex(32)
    with open(".env", "x", encoding="utf-8") as f:
        f.write(template.replace("ASR_API_KEY=\n", f"ASR_API_KEY={key}\n", 1))
PY
chmod 600 .env
```

对照 [.env.example](.env.example) 编辑本地 `.env`。只启用所需的变量，去掉对应行开头的 `#`，替换示例值。

| 配置 | 用途 |
| --- | --- |
| `ASR_GPU_ID` | 填写 `nvidia-smi` 显示的目标 GPU 编号 |
| `ASR_API_KEY` | 独立语音服务的访问密钥，已有配置需自行检查 |
| `ASR_BIND_HOST`、`ASR_PORT` | 默认只在宿主机的 `127.0.0.1:18085` 提供服务 |
| `AI_API_BASE_URL`、`AI_MODEL`、`AI_API_KEY` | 启用流式回答时填写上游模型入口、模型名及密钥 |

### 下载模型并构建

```sh
sh download.sh
sh build.sh
```

下载脚本从 ModelScope 获取 Qwen3-ASR-1.7B，检查文件大小和 SHA-256。确保容器内的 UID 1004 能读取模型目录、热词文件和 `users/registry.json`。完成后选择下面一种启动方式。

## 桌面端接入

```mermaid
flowchart LR
    Client["InterviewMate 桌面端"] -->|HTTPS| Proxy["反向代理"]
    Proxy --> Gateway["容器内 Nginx"]
    Gateway --> ASR["语音转写"]
    Gateway --> Answer["流式回答"]
    Gateway --> Business["账号与场次"]
    Business --> DB[("PostgreSQL")]
    Answer -.-> KB["个人知识库（可选）"]
```

**1. 配置账号服务。** 准备专用的 PostgreSQL 数据库，在 `.env` 中设置以下变量。账号模式显式指定 `-f compose.yaml`，避免加载独立语音服务的覆盖配置。

| 变量 | 填写内容 |
| --- | --- |
| `IM_ACCOUNTS_DATABASE_URL` | 迁移时使用数据库所有者或迁移角色，启动前换为业务角色 |
| `IM_DJANGO_SECRET_KEY` | 单独生成随机密钥，与语音服务密钥分开保存 |
| `IM_DJANGO_ALLOWED_HOSTS` | 自有域名，多项用逗号分隔，不带协议、端口和路径 |
| `IM_DJANGO_SECURE_COOKIES` | 正式 HTTPS 入口设为 `1` |
| `IM_AI_AUTH_DATABASE_URL` | 启动时供语音与回答进程鉴权的只读连接 |

**2. 初始化数据库并创建管理员。** 前两条迁移命令分别创建业务表和 Django 表，最后一条会交互式创建管理员。

```sh
docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml run --rm --no-deps asr python -m accounts.manage migrate
docker compose -f compose.yaml run --rm --no-deps asr python -m django migrate --settings=accounts.settings --noinput
docker compose -f compose.yaml run --rm --no-deps asr python -m django createsuperuser --settings=accounts.settings
```

**3. 分配运行权限并启动。** 按[账号与权限说明](docs/accounts-v1.md#启用独立分析存储)创建非所有者角色，用迁移角色运行 [runtime_permissions.sql](accounts/runtime_permissions.sql)。分别绑定 `django_role`、`asr_role`、`answer_role` 和 `archive_role`。将 `.env` 换为业务与只读鉴权凭据后再启动。

```sh
docker compose -f compose.yaml up -d
docker compose -f compose.yaml ps
```

等模型加载完成，分别检查语音服务和账号数据库。

```sh
curl -fsS http://127.0.0.1:18085/health
docker compose -f compose.yaml exec -T asr python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:9200/health', timeout=5).read().decode())"
```

语音服务应返回 `status: ready`，账号服务应返回 `database: up`。如果修改了宿主机映射端口，请同步修改第一条命令。

**4. 接入客户端并验收。**

- 在同机反向代理配置可信 TLS 证书，将自己的 HTTPS 域名转发到 `127.0.0.1:18085`。保留 Host 与 Authorization，允许 WebSocket 升级，对 SSE 回答流关闭代理缓冲。
- 限制 `/admin/` 的访问范围，检查管理员登录与 CSRF 校验。按[客户端连接说明](https://github.com/zhaoyubobobo1988/InterviewMate#接入自建服务)在客户端生成的 `campus-connection.json` 中填写自己的入口，例如 `https://interview.example.org/v1`。
- 注册测试账号，由管理员分配面试分钟数。完成一次登录、开场、转写、回答和结束结算，再核对余额。新账号初始余额为零。

> [!IMPORTANT]
> 客户端只需要 HTTPS 业务入口。数据库、Redis、MinIO 和上游模型的地址与密钥都留在服务端。请勿提交 `.env`、私钥、录音、真实用户资料或包含凭据的 Compose 输出。

## 独立语音服务

只需要语音 API 时，保持 `IM_ACCOUNTS_DATABASE_URL` 未设置。直接运行 `docker compose`，自动加载 [compose.override.yaml](compose.override.yaml)。

```sh
docker compose config --quiet
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers test_answer_worker
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:18085/health
```

等待 `status` 变为 `ready` 后，普通请求携带 `Authorization: Bearer <ASR_API_KEY>`。此模式不提供桌面端登录。切换到账号模式前先运行 `docker compose stop asr`。默认推理后端为 Transformers，另有 [vLLM 配置](compose.vllm.yaml)。

## 可选服务

### 个人知识库

按[知识库部署说明](docs/personal-rag-v1.md)准备独立的 pgvector 数据库、Redis、私有对象桶、共享暂存目录和检索模型。完成数据库迁移与分角色授权后，启动检索及索引服务，再给业务容器挂载暂存目录。

```sh
docker compose -f compose.personal-rag.yaml up -d --build retrieval indexer
docker compose -f compose.yaml -f compose.campus-knowledge.yaml up -d
```

### 录音与回答归档

**默认关闭。** 取得录音授权并明确保留期限后，按[归档部署指南](DEPLOY.zh-CN.md#6-录音与回答归档)配置专用私有音频桶、读写凭据、Redis、归档数据库角色及支持 POSIX 文件锁的持久卷。

```sh
docker compose -f compose.yaml -f compose.archive.yaml config --quiet
docker compose -f compose.yaml -f compose.archive.yaml up -d --build
docker compose -f compose.yaml -f compose.archive.yaml ps
```

`archive-worker` 负责写库与校验音频。`archive-beat` 每 10 秒扫描一次，补发已落盘但未投递的记录。每个队列保留一个调度器。若已有 Beat 调度同一任务，启动时只指定 `asr archive-worker`。同时使用知识库时，在上述命令的 `-f compose.yaml` 之后加入 `-f compose.campus-knowledge.yaml`。

## 隔离测试

在当前 `main` 分支的源码根目录运行以下命令。只需 Linux、Python 3.11+、Docker 和 Compose，无需部署模型或填写生产凭据。

```sh
python3 tools/test_archive_compose.py
```

测试使用临时 PostgreSQL、Redis、MinIO 和合成音频，推理由测试替身完成。正常投递应核对 **8 条**归档，关闭即时通知后应由定时补偿补回 **12 条**。这项测试不覆盖真实 GPU 推理。

[Linux CI](.github/workflows/ci.yml) 还会创建独立的测试数据库，运行 `python -m pytest -q -rs --tb=short`，并检查 Git 历史和敏感配置。

<details>
<summary>常用接口与源码位置</summary>

| 接口 | 用途 | 相关代码 |
| --- | --- | --- |
| `GET /health` | 检查语音服务是否就绪 | [app.py](app.py) |
| `POST /v1/audio/transcriptions` | 提交 16 kHz 单声道 PCM16 WAV，最长 300 秒 | [scheduler.py](scheduler.py) |
| `WS /v1/audio/live` | 实时提交音频帧 | [app.py](app.py) |
| `POST /v1/answers/stream` | 通过 SSE 接收流式回答 | [answer_worker.py](answer_worker.py) |
| `GET /v1/knowledge/documents` | 查询当前用户的文档与索引状态 | [rag/](rag/) |

登录、心跳、时长结算和管理后台见 [accounts/](accounts/) 与[账号接口文档](docs/accounts-v1.md#桌面接口)。

</details>

## 许可证

原创代码采用 [MIT 许可证](LICENSE)。分词器数据和重排模板的来源见 [NOTICE](rag/tokenizer_data/NOTICE.md)，许可见 [Apache License 2.0](rag/tokenizer_data/LICENSE)。其他第三方依赖、模型和资源保留各自的许可。

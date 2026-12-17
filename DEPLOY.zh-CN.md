# InterviewMate Server v1.0.1 部署指南

首次为桌面端部署服务时，请完成第 1 至 4 步。仅提供语音 API 时，只需完成第 1、2 步。个人知识库和录音归档按需部署。仅验证归档链路时，使用当前主分支的源码执行第 6 节的隔离测试，无需 GPU。

| 使用场景 | 需要准备 |
| --- | --- |
| 语音 API | Linux、NVIDIA GPU、ASR 模型和本地生成的 API 密钥 |
| 桌面端登录与面试 | 在语音服务基础上增加独立 PostgreSQL 数据库、Django 管理员和可信 HTTPS 入口 |
| 流式回答 | 兼容的上游模型服务及密钥 |
| 个人知识库 | 独立 pgvector 库、Redis、私有对象桶、共享暂存目录、检索模型和文档处理进程 |
| 录音和回答归档 | 私有音频桶、Redis、支持 POSIX 文件锁的持久卷、归档 Worker 和定时补偿进程 |

部署包包含 [v1.0.1 源码](https://github.com/zhaoyubobobo1988/InterviewMate-Server/tree/v1.0.1) 和本指南。镜像、模型权重、运行数据、证书和私有连接配置均需自行准备。以下命令在 Linux 上执行。三份附件放在同一目录后，先用 `sha256sum -c SHA256SUMS.txt` 核对源码包和部署指南。GitHub 自动生成的 Source code 压缩包有独立的文件名和校验值。

## 1. 准备目录与模型

准备 Python 3.11 或更新版本、Docker Compose v2 或更新版本、NVIDIA 驱动和 NVIDIA Container Toolkit。默认镜像使用 Python 3.12、CUDA 12.8 和 PyTorch 2.8。构建和下载模型时需要联网。

```sh
tar -xzf InterviewMate-Server-1.0.1.tar.gz
cd InterviewMate-Server-1.0.1
docker compose version
```

部署语音服务前，运行 `nvidia-smi` 核对驱动和可用 GPU。

从 GitHub 自动生成的源码压缩包或 Git 检出目录启动时，进入包含 `compose.yaml` 的项目根目录即可。

从上一版升级时，备份数据库、数据卷和旧配置，保留原项目名。若使用 `-p` 指定项目名，请在下列命令中继续带上这个选项。将原有配置、模型目录和账号清单迁入新目录后，按新版 `.env.example` 补充所需参数。下列初始化操作只需在首次部署时执行。基础 Compose 显式关闭归档，启用时按第 6 节叠加归档配置。

```sh
mkdir -p users
test -f users/registry.json || printf '{"users":[]}\n' > users/registry.json
python3 - <<'PY'
from pathlib import Path
import os
import secrets

if not Path('.env').exists():
    os.umask(0o077)
    text = Path('.env.example').read_text(encoding='utf-8')
    text = text.replace('ASR_API_KEY=\n', 'ASR_API_KEY=' + secrets.token_hex(32) + '\n', 1)
    with open('.env', 'x', encoding='utf-8') as f:
        f.write(text)
PY
chmod 600 .env
```

打开 `.env`，将 `ASR_GPU_ID` 设为目标 GPU 的编号。默认仅在本机发布端口。启用流式回答时，配置 `AI_API_BASE_URL`、`AI_MODEL` 和 `AI_API_KEY`。请将密钥保存在服务端，不要复制到桌面端。服务进程使用 UID 1004，应能读取模型、热词和 `users/registry.json`。

```sh
sh download.sh
sh build.sh
```

下载脚本从 ModelScope 获取固定版本的 Qwen3-ASR-1.7B 并检查文件长度和 SHA-256。任一步失败都应先排查对应日志，再继续启动。

## 2. 只需语音 API 时

保持 `IM_ACCOUNTS_DATABASE_URL` 未设置。直接使用 `docker compose`，让默认的 `compose.override.yaml` 挂载回答上下文目录。

```sh
docker compose config --quiet
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers test_answer_worker
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:18085/health
```

等待模型加载完成，响应中的 `status` 应为 `ready`。普通 API 请求使用 `Authorization: Bearer <ASR_API_KEY>`。此模式不提供桌面账号登录。若已经启动该模式，切换到账号模式前先在同一项目目录执行 `docker compose stop asr`。

## 3. 桌面账号与面试服务

准备专用 PostgreSQL 数据库。请先在新库验证迁移。升级已有数据库前，创建并验证备份，尤其要检查 `005_campus_minute_only` 对旧计费表的清理条件。

编辑 `.env`，为以下变量填入本环境的值。不要把尖括号原样复制进去，也不要把真实配置提交到仓库。

| 变量 | 配置说明 |
| --- | --- |
| `IM_ACCOUNTS_DATABASE_URL` | PostgreSQL 连接串。初始化时使用迁移角色，正式运行时换成业务角色。 |
| `IM_DJANGO_SECRET_KEY` | 单独生成的高强度随机值，不与 ASR 密钥复用。 |
| `IM_DJANGO_ALLOWED_HOSTS` | 逗号分隔的自有域名，不含协议、端口或路径。 |
| `IM_DJANGO_SECURE_COOKIES` | 正式 HTTPS 入口设为 `1`。 |
| `IM_AI_AUTH_DATABASE_URL` | 运行时给推理进程提供只读鉴权连接。 |

账号模式显式指定 `-f compose.yaml`。先执行两套迁移，再交互式创建管理员。

```sh
docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml run --rm --no-deps asr python -m accounts.manage migrate
docker compose -f compose.yaml run --rm --no-deps asr python -m django migrate --settings=accounts.settings --noinput
docker compose -f compose.yaml run --rm --no-deps asr python -m django createsuperuser --settings=accounts.settings
```

按照 [账号与权限说明](https://github.com/zhaoyubobobo1988/InterviewMate-Server/blob/v1.0.1/docs/accounts-v1.md) 准备非所有者运行角色。用迁移账号执行 `accounts/runtime_permissions.sql`，将 `django_role`、`asr_role`、`answer_role`、`archive_role` 绑定到各自的角色名。组合启动时推理进程共享 `IM_AI_AUTH_DATABASE_URL` 指定的只读角色。将 `.env` 切换为运行凭据后启动。

```sh
docker compose -f compose.yaml up -d
docker compose -f compose.yaml ps
curl -fsS http://127.0.0.1:18085/health
docker compose -f compose.yaml exec -T asr python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:9200/health', timeout=5).read().decode())"
```

第一项健康检查用于语音服务，第二项从容器内检查账号服务，预期 `database` 为 `up`。更改映射端口后，请同步调整宿主机检查命令。

## 4. HTTPS 与客户端接入

在同机反向代理配置自己的域名、可信 TLS 证书及私钥，将请求转发到 `127.0.0.1:18085`。保留原始 Host 和 Authorization，支持 WebSocket 升级，对回答流禁用代理缓冲。将管理后台限制在可信访问范围内。代理和容器之间应明确配置可信的转发协议，部署后检查 Django 后台登录和 CSRF 校验。

1. 打开自有 HTTPS 入口的 `/admin/`，确认管理员可登录。桌面端注册新账号后，管理员为其分配分钟数。
2. 安装 [InterviewMate v1.0.3](https://github.com/zhaoyubobobo1988/InterviewMate/releases/tag/v1.0.3)。首次启动会生成空白的 `campus-connection.json`。按[客户端连接说明](https://github.com/zhaoyubobobo1988/InterviewMate#接入自建服务)打开文件，将下方示例替换为自己的 HTTPS 入口。
3. 重新启动客户端，验证登录、余额、开场、转写、流式回答、结束结算和退出。`/health` 成功只说明语音服务就绪。

```json
{
  "baseUrl": "https://interview.example.org/v1"
}
```

从桌面端 v1.0.2 升级后也需要配置外部连接文件。不要将 PostgreSQL、MinIO、Redis 或上游模型的地址和凭据填入客户端。

## 5. 按需接入个人知识库

参照[个人知识库部署说明](https://github.com/zhaoyubobobo1988/InterviewMate-Server/blob/v1.0.1/docs/personal-rag-v1.md) 初始化独立的 PostgreSQL 数据库并启用 pgvector。以知识库所有者在安装了 `requirements-rag.txt` 的环境中执行 `python -m rag.migrate`，随后按 `rag/campus_permissions.sql` 授予管理、处理和检索角色各自的权限。

- 业务进程使用 `RAG_MANAGEMENT_DATABASE_URL`。检索与索引进程分别使用自己的 `RAG_DATABASE_URL`。配置专用 `RAG_BROKER_URL`，避免与其他环境共享队列。
- 为原始文档预建私有 MinIO 或 S3 兼容桶。只在需要的进程中注入 `RAG_S3_ENDPOINT`、`RAG_S3_BUCKET`、`RAG_S3_ACCESS_KEY`、`RAG_S3_SECRET_KEY`。不要将连接串或密钥写入镜像。
- 配置 `IM_PERSONAL_RETRIEVAL_ENV` 和 `IM_PERSONAL_WORKER_ENV` 指向独立的环境文件。设置共享暂存目录 `IM_RAG_SPOOL_DIR`，确保 UID 1004 可以访问。按文档配置内部令牌、嵌入、重排和视觉模型，确认相关进程处于可互通的网络中。容器中的回环地址仅指向对应的网络命名空间。

```sh
docker compose -f compose.personal-rag.yaml config --quiet
docker compose -f compose.personal-rag.yaml up -d --build retrieval indexer
docker compose -f compose.yaml -f compose.campus-knowledge.yaml config --quiet
docker compose -f compose.yaml -f compose.campus-knowledge.yaml up -d
```

以上命令不会创建外部数据库、对象存储、队列或模型服务。上线前应使用两个测试账号验证上传、索引、检索、跨账号隔离和删除。

## 6. 录音与回答归档

### 先做隔离验收

建议在[当前主分支](https://github.com/zhaoyubobobo1988/InterviewMate-Server/tree/main)运行测试。v1.0.1 发布包中的测试环境依赖旧版 MinIO 镜像，主分支已改用经过 SHA-256 校验的上游二进制文件。只需 Python 3.11 或更新版本、Docker 和 Compose。首次运行需要下载依赖。脚本创建独立的 PostgreSQL、Redis、MinIO 和内部网络，生成临时凭据，不读取部署 `.env`，结束后删除测试容器和测试卷。推理使用确定性替身，音频为合成 WAV。

```sh
python3 tools/test_archive_compose.py
```

先验证本地采集和归档，再通过独立的 Celery Worker 测试即时入库。最后关闭测试生产端的即时通知，启动 Beat 并验证能否补回全部记录。预期两轮分别核对 8 条和 12 条归档、4 个和 6 个 WAV 的 SHA-256、2 场和 3 场结算。测试还会检查跨账号和已结束场次的请求是否被拒绝。

### 按需启用

上线前取得录音授权，确定访问控制、保留期限和删除策略。完成第 3 节的账号迁移和授权，在本地 `.env` 中取消所需行的注释并填写自己的配置。详见 [归档权限与参数](https://github.com/zhaoyubobobo1988/InterviewMate-Server/blob/v1.0.1/docs/accounts-v1.md#启用独立分析存储)。不要提交环境文件、证书、录音或展开后的 Compose 配置。

| 变量 | 设置 |
| --- | --- |
| `IM_ACCOUNTS_DATABASE_URL`、`IM_AI_AUTH_DATABASE_URL` | 业务角色、只读鉴权角色，沿用第 3 节设置 |
| `IM_ARCHIVE_DATABASE_URL` | 分析表写入角色，只供归档 Worker 使用 |
| `RAG_BROKER_URL` | 三个服务均能访问的 Redis 连接。不同暂存卷应使用独立的队列环境 |
| `IM_ARCHIVE_S3_ENDPOINT`、`IM_ARCHIVE_S3_BUCKET` | 预建私有音频桶，与知识库分开 |
| `IM_ARCHIVE_S3_ACCESS_KEY`、`IM_ARCHIVE_S3_SECRET_KEY` | 读取、校验和清理凭据。开启版本控制时还需列举和删除对象版本的权限 |
| `IM_ARCHIVE_S3_WRITE_ACCESS_KEY`、`IM_ARCHIVE_S3_WRITE_SECRET_KEY` | 独立的上传凭据。写入口不同才需要 `IM_ARCHIVE_S3_WRITE_ENDPOINT` |
| `IM_ARCHIVE_SPOOL_MIN_FREE_BYTES` | 按磁盘容量填写保留字节数。示例预留 8 GiB，默认高、低水位为 32 GiB 和 8 GiB |

在同一台 Linux 主机上启动。已启用个人知识库时，将 `-f compose.campus-knowledge.yaml` 加在 `-f compose.yaml` 后，后续操作保持相同配置组合。

```sh
docker compose -f compose.yaml -f compose.archive.yaml config --quiet
docker compose -f compose.yaml -f compose.archive.yaml up -d --build
docker compose -f compose.yaml -f compose.archive.yaml ps
```

ASR 和 Answer 把清单和音频写入 `archive-spool` 卷。推理容器和 `archive-worker` 以 UID 1004 在 `/data/archive` 共享文件，要求文件系统支持 POSIX 文件锁和原子重命名。Worker 消费 `interviewmate.archive` 队列，核对场次、写入 PostgreSQL 并上传及校验音频。

`archive-beat` 每 10 秒投递 `interviewmate.archive_scan`，补偿已落盘但未收到通知的记录。每个队列只保留一个扫描调度器。如果已有业务 Beat 调度同一任务，只启动 `asr archive-worker`。磁盘空间不足、尚未写入暂存卷的录音无法补回。

使用授权测试账号完成一场面试，核对管理后台的场次、回答和音频。检查积压时只输出数量和剩余空间。

```sh
docker compose -f compose.yaml -f compose.archive.yaml exec -T archive-worker python - <<'PY'
from archive_tasks import spool
s = spool()
print("ready", len(s.ids(0)), "quarantine", len(list(s.quarantine.iterdir())), "free_bytes", s.snapshot()["free_bytes"])
PY
```

## 7. 暂停、排障和回滚

先移除归档叠加配置，只重建推理服务，保留运行中的 Worker 和 Beat。若已启用个人知识库，重建时仍应叠加 `compose.campus-knowledge.yaml`。继续使用第 6 节的命令检查积压，待处理数归零并处理完隔离项后再停归档进程。

```sh
docker compose -f compose.yaml up -d --no-deps asr
```

确认待处理目录和隔离目录已经清空，再执行下列命令。

```sh
docker compose -f compose.yaml -f compose.archive.yaml stop archive-beat archive-worker
```

若有积压，按顺序检查队列连接、共享卷权限、磁盘余量、数据库授权和对象存储权限。查看本机日志时注意保护请求内容和主机信息。不要用 `down -v` 删除生产卷。回滚前停止写入并保留配置与数据，恢复已验证的镜像及匹配的数据库备份。应用回退不会自动撤销数据库迁移。

本版将部分连接池监控标签改为按服务命名。使用自定义看板或告警规则时，请同步调整标签筛选条件。

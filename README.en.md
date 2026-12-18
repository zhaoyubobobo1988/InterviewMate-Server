<div align="center">

<img src="https://raw.githubusercontent.com/zhaoyubobobo1988/InterviewMate/v1.0.3/build/icon.png" width="92" height="92" alt="">

<h1>InterviewMate Server</h1>

[简体中文](README.md) · **English**

Host speech recognition, streaming answers, user accounts, and personal knowledge bases for InterviewMate.

[![GitHub Actions CI](https://github.com/zhaoyubobobo1988/InterviewMate-Server/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zhaoyubobobo1988/InterviewMate-Server/actions/workflows/ci.yml) [![Latest release](https://img.shields.io/github/v/release/zhaoyubobobo1988/InterviewMate-Server?label=release&color=316e69)](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/latest) [![MIT license](https://img.shields.io/github/license/zhaoyubobobo1988/InterviewMate-Server?color=a06422)](LICENSE)

[Deployment options](#deployment-options) · [Desktop setup](#desktop-setup) · [Deployment guide in Chinese](DEPLOY.zh-CN.md) · [Get the desktop app](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/README.en.md#downloads)

</div>

## Deployment options

| Goal | What you need | Steps |
| --- | --- | --- |
| Run interviews from the desktop app | NVIDIA GPU, dedicated PostgreSQL database, domain, and trusted TLS certificate | [Prepare the host](#prepare-the-host) → [Desktop setup](#desktop-setup) |
| Provide a standalone speech API | NVIDIA GPU and a locally generated API key | [Prepare the host](#prepare-the-host) → [Standalone speech API](#standalone-speech-api) |
| Test the archive pipeline without a GPU | Linux, Python 3.11+, Docker, and Compose | [Isolated archive test](#isolated-archive-test) |

Streaming answers require a compatible upstream model service. Personal knowledge bases and recording archives are optional.

**v1.0.1 release files** · [Source archive](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/InterviewMate-Server-1.0.1.tar.gz) · [Deployment guide in Chinese](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/DEPLOY.zh-CN.md) · [SHA-256 checksums](https://github.com/zhaoyubobobo1988/InterviewMate-Server/releases/download/v1.0.1/SHA256SUMS.txt)

<details>
<summary>Install from a release archive or upgrade an existing deployment</summary>

Download all three files into the same directory. Verify the checksums before extracting the archive. The checksum file covers the uploaded source archive and deployment guide. GitHub's automatically generated source archives have different checksums.

```sh
sha256sum -c SHA256SUMS.txt
tar -xzf InterviewMate-Server-1.0.1.tar.gz
cd InterviewMate-Server-1.0.1
```

Once you have extracted the archive, skip the Git clone and directory change below.

Before upgrading, back up the database, volumes, and local configuration. Keep the existing Compose project name. Test migrations on a restored copy of the database first. In particular, review the [tables removed by migration 005_campus_minute_only](docs/accounts-v1.md#校内版数据库). [Section 7 of the deployment guide](DEPLOY.zh-CN.md#7-暂停排障和回滚) covers shutdown and rollback. Both references are in Chinese.

</details>

## Prepare the host

For a new deployment, use Linux with Git, Python 3.11 or later, Docker, Compose v2 or later, the NVIDIA driver, and NVIDIA Container Toolkit. The default image uses CUDA 12.8 and PyTorch 2.8.

```sh
git clone https://github.com/zhaoyubobobo1988/InterviewMate-Server.git
cd InterviewMate-Server
docker compose version
nvidia-smi
```

### Create the local configuration

From the project root, initialize the user registry and `.env` file. The following commands preserve existing files and generate a random speech API key for a new configuration.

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

Edit `.env` using [.env.example](.env.example) as a reference. Uncomment the settings you need and replace the sample values.

| Setting | Purpose |
| --- | --- |
| `ASR_GPU_ID` | Choose a GPU by its index in `nvidia-smi`. |
| `ASR_API_KEY` | Authenticate standalone speech API calls. Check that existing configurations have a key. |
| `ASR_BIND_HOST`, `ASR_PORT` | The service listens on the host's loopback interface at `127.0.0.1:18085` by default. |
| `AI_API_BASE_URL`, `AI_MODEL`, `AI_API_KEY` | Set the upstream endpoint, model name, and API key for streaming answers. |

### Download the model and build the image

```sh
sh download.sh
sh build.sh
```

The download script fetches Qwen3-ASR-1.7B from ModelScope and verifies file sizes and SHA-256 checksums. The container runs as UID 1004. Make sure that user can read the model directory, the hotword file, and `users/registry.json`.

Choose one startup mode below. The desktop app requires account services.

## Desktop setup

```mermaid
flowchart LR
    Client["Desktop app"] -->|HTTPS| Proxy["Reverse proxy"]
    Proxy --> Gateway["Nginx in Docker"]
    Gateway --> ASR["Speech recognition"]
    Gateway --> Answer["Streaming answers"]
    Gateway --> Business["Accounts and sessions"]
    Business --> DB[("PostgreSQL")]
    Answer -.-> KB["Optional knowledge base"]
```

### 1. Configure accounts

Create a dedicated PostgreSQL database and set the following variables in `.env`. Account mode uses `-f compose.yaml` explicitly to avoid loading the standalone API override.

| Variable | Value |
| --- | --- |
| `IM_ACCOUNTS_DATABASE_URL` | Use the database owner or migration role during setup. Switch to the application role before starting the service. |
| `IM_DJANGO_SECRET_KEY` | Generate a random secret exclusively for Django. |
| `IM_DJANGO_ALLOWED_HOSTS` | Enter comma-separated hostnames without schemes, ports, or paths. |
| `IM_DJANGO_SECURE_COOKIES` | Set to `1` for the public HTTPS endpoint. |
| `IM_AI_AUTH_DATABASE_URL` | Supply a read-only connection for authentication checks by the speech and answer processes. |

### 2. Run migrations and create an administrator

Run both migration commands in order. The first creates the application tables and the second creates Django's tables. The last command prompts you for the administrator's credentials.

```sh
docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml run --rm --no-deps asr python -m accounts.manage migrate
docker compose -f compose.yaml run --rm --no-deps asr python -m django migrate --settings=accounts.settings --noinput
docker compose -f compose.yaml run --rm --no-deps asr python -m django createsuperuser --settings=accounts.settings
```

### 3. Grant runtime permissions and start the services

Create separate PostgreSQL login roles for Django, speech recognition, answers, and the archive worker. Use non-owner roles without inherited privileges. As the migration role, run [runtime_permissions.sql](accounts/runtime_permissions.sql) with `psql`. The variables below refer to a migration connection string and the names of the roles you created. Set them in your local shell before running the command.

```sh
psql "$MIGRATION_DATABASE_URL" -v django_role="$DJANGO_ROLE" -v asr_role="$ASR_ROLE" \
  -v answer_role="$ANSWER_ROLE" -v archive_role="$ARCHIVE_ROLE" -f accounts/runtime_permissions.sql
```

In `.env`, switch `IM_ACCOUNTS_DATABASE_URL` to the Django application role. The combined launcher uses the read-only role in `IM_AI_AUTH_DATABASE_URL` for both speech and answer workers. See the [database permissions guide in Chinese](docs/accounts-v1.md#启用独立分析存储) for details.

```sh
docker compose -f compose.yaml up -d
docker compose -f compose.yaml ps
```

Once the model has loaded, check speech recognition from the host and the account database from inside the container.

```sh
curl -fsS http://127.0.0.1:18085/health
docker compose -f compose.yaml exec -T asr python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:9200/health', timeout=5).read().decode())"
```

Look for `status: ready` from the speech service and `database: up` from the account service. If you changed the mapped port, adjust the first command accordingly.

### 4. Connect the desktop app

1. Configure a reverse proxy on the same host. Terminate HTTPS with a trusted certificate and forward requests to `127.0.0.1:18085`. Preserve the Host and Authorization headers, support WebSocket upgrades, and disable proxy buffering for server-sent events (SSE).
2. Restrict access to `/admin/` and verify administrator sign-in and CSRF protection. Follow the [desktop connection guide](https://github.com/zhaoyubobobo1988/InterviewMate/blob/main/README.en.md#connect-to-a-server) to set `baseUrl` in the app's `campus-connection.json` file. Replace the example domain in `https://interview.example.org/v1` with your own.
3. Register a test account. New accounts start with zero minutes, so allocate time in the admin panel. Sign in, start a session, check transcription and streaming answers, then end the interview and verify the remaining balance.

> [!IMPORTANT]
> The desktop app needs only the public HTTPS endpoint. Keep database, Redis, MinIO, and upstream model addresses and credentials on the server. Keep `.env`, private keys, recordings, personal data, and expanded Compose output containing secrets out of Git.

## Standalone speech API

For speech API access without desktop sign-in, leave `IM_ACCOUNTS_DATABASE_URL` unset. Running `docker compose` without `-f` automatically loads [compose.override.yaml](compose.override.yaml).

```sh
docker compose config --quiet
docker compose run --rm --no-deps asr python -m unittest -v test_app test_scheduler test_users test_answers test_answer_worker
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:18085/health
```

Wait for `status` to become `ready`. Send `Authorization: Bearer <ASR_API_KEY>` with authenticated requests. To switch to account mode, first run `docker compose stop asr` in the same project directory. The default inference backend is Transformers. A [vLLM configuration](compose.vllm.yaml) is also available.

## Optional services

### Personal knowledge base

Prepare a separate PostgreSQL database with pgvector, Redis, a private object storage bucket, a shared staging directory, and retrieval models. Run the database migrations and grant permissions to the management, indexing, and retrieval roles. Set `IM_PERSONAL_RETRIEVAL_ENV` and `IM_PERSONAL_WORKER_ENV` to the corresponding environment files and `IM_RAG_SPOOL_DIR` to the shared directory. The [knowledge base deployment guide in Chinese](docs/personal-rag-v1.md) covers the required model and network settings.

Start the retrieval and indexing services, then mount the shared directory in the application container.

```sh
docker compose -f compose.personal-rag.yaml up -d --build retrieval indexer
docker compose -f compose.yaml -f compose.campus-knowledge.yaml up -d
```

### Recording and answer archives

**Archiving is off by default.** Obtain consent and set a retention period before enabling it. Configure a dedicated private audio bucket, separate upload and read credentials, Redis, an archive database role, and a persistent volume that supports POSIX file locks. See the [archive configuration guide in Chinese](DEPLOY.zh-CN.md#6-录音与回答归档).

```sh
docker compose -f compose.yaml -f compose.archive.yaml config --quiet
docker compose -f compose.yaml -f compose.archive.yaml up -d --build
docker compose -f compose.yaml -f compose.archive.yaml ps
```

The `archive-worker` writes records to PostgreSQL and verifies uploaded audio. Every 10 seconds, `archive-beat` schedules a scan to recover records that reached disk but missed their queue notification.

Use one scheduler per queue. If an existing Beat instance already schedules this task, start only `asr archive-worker` with the `up` command. If you also use the knowledge base, insert `-f compose.campus-knowledge.yaml` immediately after `-f compose.yaml` in each archive command.

## Isolated archive test

Run this test from a checkout of the current `main` branch on Linux with Python 3.11+, Docker, and Compose. It needs no GPU, model weights, or production credentials.

```sh
python3 tools/test_archive_compose.py
```

The test starts disposable PostgreSQL, Redis, and MinIO instances. It uses synthetic audio and simulated inference. Expect **8 verified records** with normal delivery and **12 recovered records** with all immediate notifications disabled. This test does not exercise GPU inference.

[Linux CI](.github/workflows/ci.yml) also provisions disposable databases, runs `python -m pytest -q -rs --tb=short`, and scans Git history and configuration for sensitive information.

<details>
<summary>API endpoints and source files</summary>

| Endpoint | Purpose | Source |
| --- | --- | --- |
| `GET /health` | Check speech service readiness. | [app.py](app.py) |
| `POST /v1/audio/transcriptions` | Submit a 16 kHz mono PCM16 WAV file, up to 300 seconds. | [scheduler.py](scheduler.py) |
| `WS /v1/audio/live` | Stream audio frames. | [app.py](app.py) |
| `POST /v1/answers/stream` | Receive streaming answers over SSE. | [answer_worker.py](answer_worker.py) |
| `GET /v1/knowledge/documents` | List the current user's documents and index status. | [rag/](rag/) |

For sign-in, heartbeats, session billing, and administration, see [accounts/](accounts/) and the [account API documentation in Chinese](docs/accounts-v1.md#桌面接口).

</details>

## License

The project's original code is available under the [MIT License](LICENSE). See the [NOTICE](rag/tokenizer_data/NOTICE.md) for the origins of the tokenizer data and reranking template, which use the [Apache License 2.0](rag/tokenizer_data/LICENSE). Other dependencies, models, and third-party resources retain their own licenses.

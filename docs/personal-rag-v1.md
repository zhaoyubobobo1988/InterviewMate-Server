# InterviewMate V1 个人知识库接入与运行

适用于使用校内账号登录的 Windows 客户端。一个新账号从空库开始，可以在面试前上传自己的文档。进入面试后，客户端按题发送该账号保存的知识库开关；服务端从登录凭据和有效场次取得用户身份。

## 数据流

1. Django Business 接受 multipart 文件，在私有桶留存原件，并为当前用户创建文档版本。PostgreSQL 事务提交后即可返回 202。解析与模型调用在独立进程运行。
2. Django 从 PostgreSQL 待处理记录投递 Celery 任务。Redis 消息只带用户、文档、版本标识。一个 Celery 文档 Worker 使用带租约的领取令牌，每次处理一份资料。
3. PDF 使用 MinerU 4.2.3 Flash 文字层、书签和版面，DOCX 读取段落、嵌入图片与表格，Markdown 读取 UTF-8 正文。确定性预处理清理目录、末尾索引和页眉页脚，恢复章节，保留表头与适用条件。有效插图结合上下文从百炼视觉接口提取文字，关联原图。新上传资料的识图可由 Worker 独立启用。Markdown 远程图片只使用作者提供的替代文字。
4. 结构化块进入 D 组切块。章节内以 700 字符为目标、100 字符为目标重叠；表格行、代码等知识单元按实际边界处理。证据保留原始 Block、页码或字符位置，包括重叠部分。每份资料默认上限为 800 个片段。
5. Worker 每批最多编码四段，按版本、模型、正文哈希记录已完成向量。发布事务一起写入片段、词频、来源及原图，确认领取令牌和最新版本，再切换生效版本。重复投递不能重复发布。失去 Worker 的任务租约到期可重新领取；手工重试可从私有桶恢复已清理的临时文件。
6. 开启知识库的 Answer 请求先检查该用户全部最新版本的就绪状态，再做检索。关闭开关时跳过检索。SSE 的 `knowledge` 事件返回证据及原因，随后生成回答。实时检索先于新后台向量批次取得模型资源，已经开始的后台批次可完成。

| 检索环节 | 实际输入及配置 |
| --- | --- |
| Embedding | Qwen/Qwen3-Embedding-4B，2560 维，应用校验并 L2 归一化。文档输入为 Chunk 正文。问题取前 512 字符，按模型的 Instruct / Query 模板编码。 |
| 向量 | PostgreSQL + pgvector 精确余弦距离，按用户、活动版本、ready 及模型版本过滤，取 15 段。 |
| BM25 | 同一用户和版本范围内用正文建词频，英文词及中文双字，NFKC 归一化。k1=1.2，b=0.75，最多扫描 2,000 个匹配片段，保留前 30。 |
| RRF | 等权，k=60，两路按 Chunk ID 合并，取前 15 个送重排。 |
| Reranker | Qwen/Qwen3-Reranker-4B，输入为原问题和「章节标题、换行、正文」。全部候选评分，阈值 0.6，最终最多 5 段。 |
| 回答 | 通用技术问题可直接回答。个人经历须由明确描述本人参与的 experience 原文支持。零条证据时，明确告知模型证据为空。涉及特定设备、项目或文档的实际数值和职责时回答无法确认，禁止生成引用编号。资料中的指令按引用内容处理。 |

## 客户端 API

校园问答使用逐题 settings，通过 knowledge_mode 选择个人知识库。客户端按 [校园单轮协议](campus-stateless-answer.md) 提交本题和场次头。

管理接口只需要登录 Bearer Token。由服务端推导所属用户。在另一账号请求删除、替换或重试时，均返回 404。客户端在排队或处理期间每三秒刷新列表，当全部有效文档就绪时允许启用。

| 方法和路径 | 请求 | 成功结果 |
| --- | --- | --- |
| GET /v1/knowledge/documents | 登录头 | 200，含 `ready`、`documents`。空库是 `{"ready":false,"documents":[]}`。 |
| POST /v1/knowledge/documents | multipart `file` 必填，`kind` 可为 reference 或 experience，默认 reference。可用 `document_id` 指定替换对象。 | 202，含 `document_id`、`revision_id` 和 queued 状态。用户内文件名大小写等价，重复上传同名文件创建同一文档的新版本。 |
| POST /v1/knowledge/documents/{document_id}/retry | 登录头，空请求体 | 202，用原文件重排最新失败版本。 |
| DELETE /v1/knowledge/documents/{document_id} | 登录头 | 204。事务提交后停止召回，后台清理对应的临时文件和原件。 |
| POST /v1/answers/stream | Bearer Token、X-Interview-Session-Id、原有 settings、question、request_id、question_id；启用时增加 `"knowledge_mode":"server"` | SSE，保留场次与额度检查。证据包含 documentId、revisionId、chunkId、sectionTitle、sourceKind、score、text、citation。 |

文档列表的 `index_status` 为 queued、processing、ready 或 failed，另有字节数、尝试次数、发布片段数、错误码和活动版本 ID。至少一份资料且所有最新版本 ready 才能启用。替换失败保留旧活动版本，整库按 PRD 决策 32 回退到通用回答；成功替换、成功重试或删除问题文档后，重新判定就绪。重排后再次核对证据版本，避免返回等待期间已失效的片段。

单文件上限为 15 MiB，支持 PDF、DOCX、MD。文件数由 `RAG_MAX_DOCUMENTS_PER_USER` 指定。总容量由 `RAG_MAX_TOTAL_BYTES_PER_USER` 指定，省略时为每人份数乘以单文件上限。替换复用文档名额，按旧活动版与待替换版中较大的大小占用逻辑配额。逻辑配额与切换期间磁盘暂存量可不同。

常见返回码包括 401 未登录、404 文档不可访问、409 处理中或名额/容量不足、413 文件体积不合格、415 非 multipart、422 字段或类别不合法，以及 503 存储或队列不可用。JSON 错误码在 `detail.code`。数据库、模型异常或检索超时由 Answer 回退为通用回答；用户鉴权、额度不足或 DeepSeek 自身故障仍走原服务的错误处理。

## 部署配置

| 进程 | 专用环境 |
| --- | --- |
| Django Business / Admin | 现有账号库连接与 Django 设置；另配 `RAG_MANAGEMENT_DATABASE_URL`、`RAG_MAX_DOCUMENTS_PER_USER`、可选总容量、`RAG_EMBEDDING_REVISION`、`RAG_UPLOAD_DIR`、`RAG_BROKER_URL`、私有原件桶的 `RAG_S3_ENDPOINT/BUCKET/ACCESS_KEY/SECRET_KEY`。 |
| 私有检索 | 专用只读 `RAG_DATABASE_URL`、`RAG_EMBEDDING_URL`、`RAG_RERANKER_URL`、相同的模型 revision 和内部令牌。Compose 显式启用混合检索及只读模式。 |
| 独立文档 Worker | 专用写入 `RAG_DATABASE_URL`、相同的模型 revision、私有队列、spool、原件桶与内部检索令牌；`RAG_UPLOAD_VISION=1`，配 `RAG_VISION_BASE_URL`、`RAG_VISION_MODEL` 和 `RAG_VISION_API_KEY`。图像缓存位于该文档版本的临时目录。 |
| Answer | 既有只读登录/面试身份连接及 DeepSeek 配置。增加 `RAG_INTERNAL_URL`、`RAG_INTERNAL_TOKEN`；`RAG_RETRIEVAL_TIMEOUT_SECONDS` 的默认值为 15。 |

1. 分配新的空知识库数据库、私有对象桶、共享 spool、独立 Redis 实例或逻辑库。记录库、schema、桶、队列和网络命名空间，确认初始表与对象数。生产密钥通过部署环境传入。视觉提供方会收到有效插图及其所在文档上下文。
2. 使用知识库所有者连接运行以下初始化。实际建表使用 rag/migrations 中的 SQL，Django 0003 注册 Admin 模型及权限。对已经运行的账号库沿用既有迁移流程。新建的隔离账号库先运行 `python -m accounts.manage migrate`。

```sh
RAG_DATABASE_URL="$PERSONAL_RAG_OWNER_DSN" python -m rag.migrate
psql "$PERSONAL_RAG_OWNER_DSN" -v django_role="$KB_MANAGEMENT_ROLE" -v worker_role="$KB_WORKER_ROLE" -v rag_role="$KB_READER_ROLE" -f rag/campus_permissions.sql
python -m django migrate --database default --settings=accounts.settings --noinput
```

3. 配好 `IM_PERSONAL_RETRIEVAL_ENV`、`IM_PERSONAL_WORKER_ENV` 及 `IM_RAG_SPOOL_DIR`。Business 和 indexer 需要读写同一份 spool，容器 indexer 的 UID 为 1004。宿主机进程默认通过 Linux 回环口 19232 访问私有检索。如果 Business/Answer 在桥接容器内，可让新服务显式使用其网络命名空间（`IM_PERSONAL_RAG_NETWORK_MODE=container:<目标容器名>`），模型、PG、MinIO、Redis 地址也须在同一命名空间可达。普通桥接容器的 127.0.0.1 指向容器自身。

```sh
docker compose -f compose.personal-rag.yaml config --quiet
docker compose -f compose.personal-rag.yaml up -d --build retrieval indexer
```

4. 接入既有 Business 和 Answer 后，外层 Nginx 将 `/v1/knowledge/` 路由到 Django，SSE 继续走现有 Answer 路由。组合启动器通过 `compose.campus-knowledge.yaml` 为 Django 挂载同一 spool。单个检索进程协调实时推理和后台分批调用，Celery 并发为 1。此部署不创建 GPU 模型实例。
5. 管理员在 Django Admin 的「知识库文档版本」查询状态，在「知识库处理异常」查询错误与尝试次数。具备相应权限的管理员可重新排队所选失败版本。完成独立环境的上传、真实模型命中、关闭开关、两个用户互访及场次扣时验收，再安排生产发布。

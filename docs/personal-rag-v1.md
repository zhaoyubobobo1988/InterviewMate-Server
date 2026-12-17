# 个人知识库部署

服务端按登录身份隔离个人资料。用户在桌面端暂存和提交文档变更。文档处理进程负责解析、切块和生成索引，问答时由检索服务检查当前用户和生效版本，再将检索证据交给回答服务。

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

# 服务端识别与回答

本文记录 2026-11-18 的部署和验收，时间为北京时间。Windows 端验收脚本位于桌面客户端仓库。[客户端仓库](https://github.com/zhaoyubobobo1988/InterviewMate)

## 当前流程

自动模式由服务器在识别结束后直接调用 DeepSeek，无需客户端收到文字后再提交问题。识别文字仍先返回，答案逐步显示。

```mermaid
sequenceDiagram
    participant C as Windows 客户端
    participant S as InterviewMate 服务
    participant G as GPU1 Qwen3-ASR
    participant D as DeepSeek API
    C->>S: 同步当前 Skill 与已启用的资料片段（首次或变更时）
    S-->>C: 身份绑定的 contextId
    C->>S: POST /v1/audio/answers：WAV、个人热词、contextId
    S->>G: 有界队列、最多4条合批识别
    G-->>S: 识别文字，释放语音调度资源
    S-->>C: transcript：显示识别记录
    S->>S: 等待本用户回答锁，检索资料，组装提示词
    S->>D: Chat Completions 流式请求
    D-->>S: 内容增量
    S-->>C: delta：立即显示答案
    S-->>C: done：回答完成
```

手动模式继续使用 `/v1/audio/transcriptions` 获取文字。用户点击“用这句提问”或输入问题后，客户端调用 `/v1/answers`；资料检索和 DeepSeek 请求同样在服务器完成。保留客户端直连兼容模式，旧配置缺少 `ai.mode` 时按 `direct` 处理。

## 接口和上下文

三个新接口均复用原有 Bearer 服务密钥鉴权：

| 接口 | 输入 | 返回 |
| --- | --- | --- |
| `POST /v1/answer-context` | JSON：systemPrompt、styleName、knowledge | contextId、model、ready、chunkCount |
| `POST /v1/answers` | JSON：question、contextId | SSE：queued、start、knowledge、delta、done，失败则 error |
| `POST /v1/audio/answers` | multipart：与转写相同的 file/model/response_format/prompt，加 contextId | 首条 transcript，再按回答事件顺序返回；空文字直接跳过回答 |

上下文按鉴权身份隔离，每个身份仅保留最近一份，存于进程内存；运行中的回答保留提交时的不可变快照。服务重启或上下文被更新时，旧 ID 返回 HTTP 409 `answer_context_missing`，且保证尚未进行识别或模型调用。客户端仅对这个明确情况重新同步一次，不重试推理失败或普通网络错误。

已启用的库、文档切成约900字符的片段后同步，未启用资料不上传。服务器用 BM25 检索前1–10条，DeepSeek 只接收匹配片段。单份上下文最多5000片段，提示词最多12000字符；超过时显式拒绝，不默默截断。原始文件、完整历史对话不会上传。不同用户必须使用各自访问密钥；共用同一密钥会被视为同一个身份，并共享回答锁和最近上下文。

## 并发、取消与运行边界

- ASR 继续使用现有公平队列、音频预算和批推理；本次不更换推理引擎。
- 同一用户的回答串行执行，不同用户可同时请求 DeepSeek。等待 DeepSeek 不占 ASR 推理槽。
- 客户端在收到 transcript 时结束当前识别等待，同时继续读取这条连接上的答案，因此后续音频不必等待完整回答。
- “停止生成”关闭手动及自动回答连接，取消尚未完成的自动任务。服务端逐层关闭异步流，释放本用户锁和上游连接。
- 使用一个 Uvicorn worker；当前上下文和锁未做跨进程共享。尚未加入回答全局配额、按用户计费和 DeepSeek 容量压测。
- DeepSeek 请求使用 `stream:true` 与 `thinking:{type:"disabled"}`，适合直接口述回答；这也改变了推理模式，不能把耗时差异全归因于网络路径迁移。官方接口说明：[Create Chat Completion](https://api-docs.deepseek.com/api/create-chat-completion/)。

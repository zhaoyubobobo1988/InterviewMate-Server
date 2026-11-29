"""Measure only Embedding → pgvector → Reranker using synthetic interview questions."""

import argparse
import asyncio
import json
import os
import re
import subprocess
from collections import Counter
from io import BytesIO
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from docx import Document


TOPICS = {
    "pgvector 租户过滤": "在计算余弦距离前使用 tenant_id 和已发布版本过滤。多租户查询时用复合键约束片段归属。",
    "SSE 心跳": "服务端以事件流发送增量。排队时可用注释帧维持连接，取消后关闭与上游的请求。",
    "Redis 缓存雪崩": "批量键同时过期会突然增大后端负载。给过期时间加扰动可分散请求峰值。",
    "PostgreSQL MVCC": "快照可见性决定哪些行版本可以读取。旧版本在没有读者需要它时由 vacuum 回收。",
    "Python asyncio": "事件循环在等待 I/O 时执行其他协程。同步解析大文件需要移出事件循环。",
    "文档原子发布": "索引完毕后在短事务里切换 active_revision_id。读者在提交前继续读上一版。",
    "MinIO 对象版本": "使用新版本唯一对象键。上传的文件存在对象存储，数据库只关联元数据。",
    "HTTP 连接池": "流式响应没有读完时占着连接。活跃流限制和可复用连接数应有独立的口径。",
    "Qwen 向量归一化": "问题和文档向量使用相同模型、维度和归一化。模型权重版本跟随索引。",
    "重排序相关性": "对召回候选进行交叉编码评分。候选可能相关但并不足以支撑个人经历。",
    "CUDA 显存预算": "同一张卡加载两个服务时预先限制各自显存，留出启动峰值和算子工作空间。",
    "有界队列过载": "到达速率超过处理能力时产生积压。队列达到硬上限时返回明确过载状态。",
    "后台批次优先级": "实时队列积压时延迟下一个后台批次。已经运行的 GPU 批次继续完成。",
    "请求取消清理": "连接断开会取消等待任务并释放名额。清理阶段关闭上游连接和流式生成器。",
    "Nginx 路由": "语音转写和回答可用独立路由，流式响应需要配置代理缓冲，确保增量及时回传。",
    "日志请求关联": "相同请求使用关联编号串联多个阶段，日志中的错误类别与成功耗时要分开。",
    "文档解析": "从 DOCX 的段落和标题提取正文。文字型 PDF 可以直接提取，扫描件需要 OCR。",
    "测试数据隔离": "账号与对象键通过认证派生。压测使用样例账号和文档，不混用业务数据。",
}


def headers(tenant):
    return {"X-InterviewMate-User": tenant}


def corpus():
    doc = Document()
    for title, passage in TOPICS.items():
        doc.add_heading(title, 1)
        doc.add_paragraph(passage)
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


async def list_documents(client, tenant):
    response = await client.get("/internal/knowledge/documents", headers=headers(tenant), timeout=10)
    response.raise_for_status()
    return response.json()["documents"]


async def upload(client, tenant, filename, data, document_id=None):
    fields = {"kind": "reference"}
    if document_id is not None:
        fields["document_id"] = document_id
    response = await client.post("/internal/knowledge/documents", files={"file": (filename, data)},
                                 data=fields, headers=headers(tenant), timeout=40)
    response.raise_for_status()
    return response.json()


async def wait_documents(client, tenant, terminal_state):
    async with asyncio.timeout(240):
        while True:
            documents = await list_documents(client, tenant)
            if documents and all(doc["index_status"] in {"ready", "failed"} for doc in documents):
                if documents[0]["index_status"] != terminal_state:
                    raise RuntimeError(f"Unexpected indexing state: {documents[0]['error_code']}")
                return documents[0]
            await asyncio.sleep(0.5)


async def setup(client, owner):
    other = f"{owner}-foreign"
    original = await upload(client, owner, "synthetic-interview-corpus.docx", corpus())
    ready = await wait_documents(client, owner, "ready")
    assert ready["chunk_count"] >= 15
    assert not await list_documents(client, other)
    response = await client.post("/internal/retrieve", headers=headers(other),
                                 json={"question": "pgvector 租户过滤", "request_id": f"{owner}-foreign"})
    response.raise_for_status()
    assert response.json()["reason"] == "index_unavailable"
    assert response.json()["sources"] == []
    await upload(client, owner, "broken-revision.docx", b"not a zip", original["document_id"])
    failed = await wait_documents(client, owner, "failed")
    assert failed["active_revision_id"] == original["revision_id"]
    unavailable = await client.post("/internal/retrieve", headers=headers(owner),
                                    json={"question": "pgvector 租户过滤", "request_id": f"{owner}-failed"})
    unavailable.raise_for_status()
    assert unavailable.json()["reason"] == "index_unavailable"
    repaired = await upload(client, owner, "synthetic-interview-corpus.docx", corpus(), original["document_id"])
    await wait_documents(client, owner, "ready")
    response = await client.post("/internal/retrieve", headers=headers(owner),
                                 json={"question": "怎么做 pgvector 租户过滤？", "request_id": f"{owner}-warmup"})
    response.raise_for_status()
    result = response.json()
    assert "reranker_request" in result["timings_ms"]
    assert any(source["revision_id"] == repaired["revision_id"] for source in result["sources"])
    return {"tenant": owner, "chunks": ready["chunk_count"], "cross_tenant_empty": True,
            "failed_revision_preserved": True, "warmup": result["timings_ms"]}


def percentiles(data):
    data = sorted(data)
    if not data:
        return None
    return {f"p{p}": round(data[ceil(p * len(data) / 100) - 1], 3) for p in (50, 95, 99)}


HISTOGRAM = re.compile(
    r'^(vllm:[a-z_]*(?:queue|inference|prefill|decode)_time_seconds)_bucket\{([^}]*)\}\s+([0-9.eE+-]+)'
)


async def metrics(client, urls):
    values = {}
    for stage, url in urls.items():
        try:
            response = await client.get(url + "/metrics", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError:
            continue
        for line in response.text.splitlines():
            match = HISTOGRAM.match(line)
            if not match:
                continue
            le = re.search(r'(?:^|,)le="([^"]+)"', match[2])
            if le:
                bounds = values.setdefault(f"{stage}/{match[1]}", {})
                bounds[le[1]] = bounds.get(le[1], 0) + float(match[3])
    return values


def histogram_deltas(before, after):
    result = {}
    for key, buckets in after.items():
        deltas = {bound: count - before.get(key, {}).get(bound, 0) for bound, count in buckets.items()}
        count = deltas.get("+Inf", 0)
        if count <= 0 or any(value < 0 for value in deltas.values()):
            continue
        upper_bounds = {}
        for quantile in (50, 95):
            finite = [float(bound) * 1000 for bound, value in deltas.items()
                      if bound != "+Inf" and value >= count * quantile / 100]
            upper_bounds[f"p{quantile}_upper_ms"] = min(finite) if finite else None
        result[key] = {"count": int(count), **upper_bounds}
    return result


async def gpu_sample(container):
    command = ["docker", "exec", container, "nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    try:
        result = await asyncio.to_thread(subprocess.run, command, capture_output=True, text=True, timeout=4, check=True)
        memory, gpu = map(int, result.stdout.strip().split(","))
        return {"memory_mib": memory, "gpu_percent": gpu}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


async def load(client, owner, rate, seconds, output, gpu_container, model_metrics):
    async def stats():
        response = await client.get("/internal/health", timeout=5)
        response.raise_for_status()
        return response.json()["scheduler"]

    checkpoint = await stats()
    before = await metrics(*model_metrics)
    questions = [f"请解释{topic}，给一个工程上的例子。" for topic in TOPICS]
    run_id = uuid4().hex
    began = perf_counter() + 0.1
    samples, gpu = [], []
    stop = asyncio.Event()

    async def monitor():
        while not stop.is_set():
            try:
                samples.append({"at_s": round(perf_counter() - began, 4), **await stats()})
            except httpx.HTTPError:
                pass
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.5)
            except TimeoutError:
                pass

    async def monitor_gpu():
        while gpu_container and not stop.is_set():
            value = await gpu_sample(gpu_container)
            if value:
                gpu.append({"at_s": round(perf_counter() - began, 4), **value})
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except TimeoutError:
                pass

    async def ask(index):
        at = index * 60 / rate
        await asyncio.sleep(max(0, began + at - perf_counter()))
        sent = perf_counter()
        request_id = f"{run_id}-{index}"
        row = {"id": request_id, "target_s": at, "sent_s": sent - began}
        try:
            response = await client.post("/internal/retrieve", headers=headers(owner),
                                         json={"question": questions[index % len(questions)], "request_id": request_id})
            payload = response.json()
            row["http"] = response.status_code
            if response.is_success:
                row.update(reason=payload["reason"], matches=len(payload["sources"]), timings_ms=payload["timings_ms"])
            else:
                detail = payload.get("detail", {})
                row["error"] = detail.get("code", f"http_{response.status_code}") if isinstance(detail, dict) else str(detail)
        except (httpx.HTTPError, ValueError) as error:
            row["error"] = type(error).__name__
        row["done_s"] = perf_counter() - began
        row["client_ms"] = (perf_counter() - sent) * 1000
        return row

    sampler = asyncio.create_task(monitor())
    gpu_sampler = asyncio.create_task(monitor_gpu())
    try:
        rows = await asyncio.gather(*(ask(index) for index in range(rate * seconds // 60)))
    finally:
        stop.set()
        await asyncio.gather(sampler, gpu_sampler)
    ended = max(row["done_s"] for row in rows)
    final = await stats()
    after = await metrics(*model_metrics)
    finished = [row for row in rows if "reranker_request" in row.get("timings_ms", {})]
    sent_window = sum(row["sent_s"] < seconds for row in rows)
    done_window = sum(row["done_s"] < seconds for row in finished)
    window = final if ended <= seconds else next(
        (sample for sample in reversed(samples) if sample["at_s"] <= seconds), checkpoint
    )
    stages = {stage: percentiles([row["timings_ms"][stage] for row in finished if stage in row["timings_ms"]])
              for stage in ("check_ready", "rag_queue", "embedding_queue", "embedding_request", "pgvector",
                            "reranker_queue", "reranker_request", "total")}
    summary = {
        "target_per_min": rate, "window_s": seconds, "submitted": len(rows),
        "arrived_in_window": sent_window, "arrival_qps": sent_window / seconds,
        "started_in_window_sampled": window["started"] - checkpoint["started"],
        "started_qps_sampled": (window["started"] - checkpoint["started"]) / seconds,
        "completed_in_window": done_window, "completion_qps_in_window": done_window / seconds,
        "admitted": final["admitted"] - checkpoint["admitted"], "completed": len(finished),
        "completion_qps_including_drain": len(finished) / max(ended, seconds),
        "success_rate": len(finished) / len(rows), "grounded": sum(row.get("matches", 0) > 0 for row in finished),
        "errors": dict(Counter(row.get("error", row.get("reason", "incomplete"))
                               for row in rows if "reranker_request" not in row.get("timings_ms", {}))),
        "peak_waiting_sampled": max([0] + [sample["waiting"] for sample in samples]),
        "waiting_at_window_end_sampled": window["waiting"], "last_completion_s": round(ended, 3),
        "drain_after_window_s": round(max(0, ended - seconds), 3), "client_ms": percentiles([row["client_ms"] for row in finished]),
        "stage_ms": stages, "model_histogram_estimates": histogram_deltas(before, after),
        "gpu_sample_count": len(gpu), "gpu_peak_memory_mib": max([v["memory_mib"] for v in gpu], default=None),
        "gpu_peak_utilization_percent": max([v["gpu_percent"] for v in gpu], default=None),
        "gpu_utilization_percent": percentiles([v["gpu_percent"] for v in gpu]),
    }
    for name, data in (("summary", summary), ("requests", rows), ("queue", samples), ("gpu", gpu),
                       ("model-metrics", {"before": before, "after": after})):
        (output / f"{rate}-{seconds}s-{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


async def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    owner = args.tenant or f"rag-bench-{uuid4().hex[:12]}"
    async with httpx.AsyncClient(
        base_url=os.environ["RAG_INTERNAL_URL"],
        headers={"Authorization": f"Bearer {os.environ['RAG_INTERNAL_TOKEN']}"},
        limits=httpx.Limits(max_connections=max(args.rates) + 32, max_keepalive_connections=64),
        timeout=httpx.Timeout(3600, connect=5, pool=10), trust_env=False,
    ) as client:
        if not args.tenant:
            seeded = await setup(client, owner)
            (args.output / "fixture.json").write_text(json.dumps(seeded, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(seeded, ensure_ascii=False), flush=True)
        if args.seed_only:
            return
        # Scrape local model metrics without forwarding the RAG authorization header.
        async with httpx.AsyncClient(trust_env=False) as model_client:
            urls = {name: os.environ[key] for name, key in (("embedding", "RAG_EMBEDDING_URL"), ("reranker", "RAG_RERANKER_URL"))}
            # The private service and model HTTP client intentionally have different credentials.
            model_metrics = (model_client, urls)
            summaries = []
            for rate in args.rates:
                summaries.append(await load(client, owner, rate, args.window, args.output, args.gpu_container, model_metrics))
            if args.sustain_seconds:
                sustainable = [s["target_per_min"] for s in summaries if s["completion_qps_in_window"] * args.window >= 0.96 * s["submitted"]]
                sustain_rate = max(sustainable, default=min(args.rates))
                await load(client, owner, sustain_rate, args.sustain_seconds, args.output, args.gpu_container, model_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", nargs="+", type=int, default=[100, 500, 1400])
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--sustain-seconds", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-container")
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--tenant", help="Reuse a synthetic tenant from fixture.json")
    arguments = parser.parse_args()
    if (min(arguments.rates) < 1 or arguments.window * min(arguments.rates) < 60
            or arguments.sustain_seconds < 0
            or 0 < arguments.sustain_seconds * min(arguments.rates) < 60):
        parser.error("Each benchmark window needs at least one request")
    asyncio.run(main(arguments))

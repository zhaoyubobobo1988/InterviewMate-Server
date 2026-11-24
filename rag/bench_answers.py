"""Compare isolated Answer flows using one shared, authorized fixture context."""

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from .bench import TOPICS, percentiles


async def events(response, row, started):
    response.raise_for_status()
    pending = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            pending.append(line[5:].strip())
        if line or not pending:
            continue
        value = json.loads("\n".join(pending))
        pending.clear()
        if value.get("question_id") != row["id"]:
            raise ValueError("SSE question ID mismatch")
        if value["type"] == "knowledge" and "timingsMs" in value:
            row["rag_ms"] = value["timingsMs"]["total"] if "total" in value["timingsMs"] else None
            row["rag_reason"] = value["reason"]
        if value["type"] == "delta" and value["delta"].strip() and "first_ms" not in row:
            row["first_ms"] = (perf_counter() - started) * 1000
            if "upstreamFirstMs" in value:
                row["deepseek_first_ms"] = value["upstreamFirstMs"]
        if value["type"] == "error":
            row["error"] = value["code"]
            return
        if value["type"] == "done":
            row["done_ms"] = (perf_counter() - started) * 1000
            return
    row["error"] = "stream_incomplete"


async def round_trip(client, urls, context_id, rate, window, wav, knowledge):
    questions = list(TOPICS)
    began = perf_counter() + 0.1

    async def ask(index):
        await asyncio.sleep(max(0, began + index * 60 / rate - perf_counter()))
        started = perf_counter()
        uid = uuid4().hex
        row = {"id": uid, "sent_s": started - began}
        url = urls[index % len(urls)]
        body = {"question_id": uid, "contextId": context_id, "trace_timings": True,
                "question": f"请解释{questions[index % len(questions)]}。"}
        if knowledge:
            body["knowledge_mode"] = "server"
        try:
            if wav:
                response = await client.post(
                    url + "/audio/transcriptions", data={"question_id": uid},
                    files={"file": ("fixture.wav", wav, "audio/wav")},
                )
                response.raise_for_status()
                result = response.json()
                row["asr_ms"] = (perf_counter() - started) * 1000
                body.update(question=result["text"], request_id=result["request_id"])
            answer_started = perf_counter()
            async with client.stream("POST", url + "/answers/stream", json=body) as response:
                await events(response, row, started)
            if "first_ms" in row:
                row["answer_first_ms"] = row["first_ms"] - (answer_started - started) * 1000
        except httpx.HTTPStatusError as error:
            row["error"] = f"http_{error.response.status_code}"
        except (httpx.HTTPError, ValueError, KeyError) as error:
            row["error"] = type(error).__name__
        row["returned_s"] = perf_counter() - began
        return row

    rows = await asyncio.gather(*(ask(index) for index in range(rate * window // 60)))
    complete = [row for row in rows if "done_ms" in row and "error" not in row]
    first = [row["first_ms"] for row in rows if "first_ms" in row]
    asr = [row["asr_ms"] for row in rows if "asr_ms" in row]
    summary = {
        "knowledge": knowledge, "input": "wav" if wav else "fixture_transcript_text",
        "submitted": len(rows), "requested_per_minute": rate, "window_s": window,
        "started_in_window": sum(row["sent_s"] < window for row in rows),
        "finished_successfully": len(complete), "finished_in_window": sum(row["returned_s"] <= window for row in complete),
        "completion_qps_in_window": sum(row["returned_s"] <= window for row in complete) / window,
        "transcribed": len(asr) if wav else None, "asr_under_3s": sum(value <= 3000 for value in asr) if wav else None,
        "client_first_ms": percentiles(first), "first_under_3s": sum(value <= 3000 for value in first),
        "deepseek_first_ms": percentiles([row["deepseek_first_ms"] for row in rows if "deepseek_first_ms" in row]),
        "answer_first_ms_includes_rag": percentiles([row["answer_first_ms"] for row in rows if "answer_first_ms" in row]),
        "rag_ms": percentiles([row["rag_ms"] for row in rows if row.get("rag_ms") is not None]),
        "rag_reasons": dict(Counter(row["rag_reason"] for row in rows if "rag_reason" in row)),
        "complete_ms": percentiles([row["done_ms"] for row in complete]),
        "errors": dict(Counter(row["error"] for row in rows if "error" in row)),
    }
    return summary, rows


async def main(args):
    urls = [url.rstrip("/") for url in args.urls]
    wav = args.audio.read_bytes() if args.audio else None
    args.output.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {os.environ['RAG_E2E_API_KEY']}"},
        limits=httpx.Limits(max_connections=args.rate + 32, max_keepalive_connections=64),
        timeout=httpx.Timeout(3600, connect=5, pool=10), trust_env=False,
    ) as client:
        response = await client.post(urls[0] + "/answer-context", json={
            "systemPrompt": "请用中文简洁回答，最多 100 字。引用资料时保留来源。",
            "styleName": "隔离验证", "knowledge": {"enabled": False, "strict": False, "topK": 5, "chunks": []},
        })
        response.raise_for_status()
        context = response.json()["contextId"]
        for enabled in (False, True):
            summary, rows = await round_trip(client, urls, context, args.rate, args.window, wav, enabled)
            name = "rag" if enabled else "baseline"
            for suffix, data in (("summary", summary), ("requests", rows)):
                (args.output / f"{name}-{suffix}.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
                )
            print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--urls", nargs="+", required=True, help="Isolated Answer base URLs including /v1")
    cli.add_argument("--rate", type=int, required=True)
    cli.add_argument("--window", type=int, default=60)
    cli.add_argument("--audio", type=Path, help="Optional synthetic WAV; its endpoint must be an isolated ASR")
    cli.add_argument("--output", type=Path, required=True)
    arguments = cli.parse_args()
    if arguments.rate < 1 or arguments.rate * arguments.window < 60:
        cli.error("Each benchmark window needs at least one request")
    asyncio.run(main(arguments))

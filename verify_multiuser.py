"""Replay synthetic WAVs through the live HTTP API without logging API keys."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import httpx


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        ("A", "question-1.wav", "Python, 列表, 元组", ["Python"]),
        ("B", "technical-terms.wav", "MySQL, Redis, 事务隔离级别", ["MySQL", "Redis"]),
        ("C", "question-1.wav", "", ["Python"]),
    ]
    tokens = [json.loads((args.credentials / f"member-{index}.json").read_text())["api_key"] for index in [1, 2, 3]]
    audio = {case[1]: (args.fixtures / case[1]).read_bytes() for case in cases}
    async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
        async def request(index):
            name, filename, words, terms = cases[index]
            fields = {"model": "Qwen/Qwen3-ASR-1.7B", "response_format": "json"}
            if words:
                fields["prompt"] = "The following words may appear in the audio: " + words
            started = time.perf_counter()
            response = await client.post(args.url.rstrip("/") + "/audio/transcriptions", headers={"Authorization": "Bearer " + tokens[index]},
                                         data=fields, files={"file": (filename, audio[filename], "audio/wav")})
            body = response.json()
            return {"user": name, "status": response.status_code, "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    "queue_ms": body.get("queue_ms"), "inference_ms": body.get("inference_ms"), "batch_size": body.get("batch_size"),
                    "error_code": body.get("detail", {}).get("code"),
                    "terms_passed": response.is_success and all(term.lower() in body.get("text", "").lower() for term in terms)}

        started = time.perf_counter()
        samples = []
        for iteration in range(10):
            await asyncio.sleep(max(0, started + iteration * 6 - time.perf_counter()))
            samples.extend(await asyncio.gather(*(request(index) for index in range(3))))
        await asyncio.sleep(max(0, started + 60 - time.perf_counter()))
        probe = await asyncio.gather(*(request(0) for _ in range(3)))
        health = (await client.get(args.url.removesuffix("/v1").rstrip("/") + "/health")).json()
    successful = [sample for sample in samples if sample["status"] == 200 and sample["terms_passed"]]

    def percentiles(field):
        values = sorted(sample[field] for sample in successful)
        return {f"p{value}": values[max(0, (len(values) * value + 99) // 100 - 1)] if values else None for value in [50, 95, 99]}

    report = {"duration_seconds": 60, "requests": len(samples), "completed": len(successful), "errors": len(samples) - len(successful),
              "http_latency_ms": percentiles("elapsed_ms"), "queue_ms": percentiles("queue_ms"), "inference_ms": percentiles("inference_ms"),
              "batch_sizes": {str(size): sum(sample["batch_size"] == size for sample in successful) for size in [1, 2, 3, 4]},
              "same_key_burst_statuses": [sample["status"] for sample in probe], "health_after": health, "samples": samples}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert len(successful) == 30, "Some synthetic audio requests did not complete correctly"
    assert any(sample["status"] == 429 for sample in probe), "Per-user limit did not reject the excess concurrent request"
    assert health["scheduler"]["queued"] == health["scheduler"]["running"] == 0


if __name__ == "__main__":
    asyncio.run(main())

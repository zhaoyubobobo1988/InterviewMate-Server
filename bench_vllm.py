"""Measure mixed-length ASR and refill using vLLM engine iteration timestamps."""

import argparse
import asyncio
import hashlib
import json
import time
import wave
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qwen_asr import parse_asr_output
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind

from vllm_backend import VllmASR


DURATIONS = {"A5": 5, "B10": 10, "C20": 20, "D30": 30, "E5": 5}
INITIAL = ("A5", "B10", "C20", "D30")
RATE = 16000


def load_audio(directory, backend):
    inputs = {}
    descriptions = {}
    sources = sorted(directory.glob("*.wav"))[:len(DURATIONS)]
    if len(sources) != len(DURATIONS):
        raise RuntimeError(f"Need {len(DURATIONS)} different WAV files in {directory}")
    for (name, seconds), path in zip(DURATIONS.items(), sources, strict=True):
        frames = RATE * seconds
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
            pcm = wav.readframes(frames)
        if len(pcm) != 2 * frames:
            raise ValueError(f"WAV is shorter than {seconds} seconds: {path}")
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        inputs[name] = backend.payload(audio, "")
        descriptions[name] = {
            "source": path.name,
            "seconds": seconds,
            "samples": frames,
            "sha256_pcm": hashlib.sha256(pcm).hexdigest(),
        }
    if len({item["sha256_pcm"] for item in descriptions.values()}) != len(DURATIONS):
        raise ValueError("The test requires distinct audio")
    return inputs, descriptions


async def transcribe(engine, sampling, payload, name, origin):
    sent = time.monotonic()
    parts, engine_ticks = [], []
    first_output = None
    tokens = 0
    elapsed = lambda at: (at - origin) * 1000
    async for update in engine.generate(payload, sampling, request_id=name):
        out = update.outputs[0]
        parts.append(out.text)
        if out.token_ids:
            tokens += len(out.token_ids)
            if first_output is None:
                first_output = time.monotonic()
            engine_ticks.append(elapsed(update.metrics.last_token_ts))
        if update.finished:
            returned = time.monotonic()
            metrics = update.metrics
            if not origin <= metrics.queued_ts <= metrics.scheduled_ts <= metrics.first_token_ts <= metrics.last_token_ts <= returned:
                raise RuntimeError(f"{name}: invalid engine timing {metrics}")
            raw = "".join(parts)
            language, transcript = parse_asr_output(raw)
            return {
                "submitted_ms": elapsed(sent),
                "queued_ms": elapsed(metrics.queued_ts),
                "scheduled_ms": elapsed(metrics.scheduled_ts),
                "first_engine_token_ms": elapsed(metrics.first_token_ts),
                "first_output_ms": elapsed(first_output) if first_output is not None else None,
                "last_engine_token_ms": elapsed(metrics.last_token_ts),
                "returned_ms": elapsed(returned),
                "token_ticks_ms": engine_ticks,
                "output_tokens": tokens,
                "finish_reason": out.finish_reason,
                "language": language,
                "transcript": transcript,
                "raw_output": raw,
            }
    raise RuntimeError(f"{name}: vLLM ended without a final result")


async def run_round(engine, sampling, inputs, round_number):
    origin = time.monotonic()
    tasks = {
        name: asyncio.create_task(transcribe(engine, sampling, inputs[name], f"{round_number}-{name}", origin))
        for name in INITIAL
    }
    try:
        await tasks["A5"]
        name = "E5"
        tasks[name] = asyncio.create_task(transcribe(engine, sampling, inputs[name], f"{round_number}-{name}", origin))
        rows = dict(zip(tasks, await asyncio.gather(*tasks.values()), strict=True))
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)

    added = rows["E5"]
    overlap = {}
    for name in INITIAL[1:]:
        earlier = rows[name]
        overlap[name] = {
            "scheduled_while_active": (
                earlier["scheduled_ms"] <= added["scheduled_ms"] < earlier["last_engine_token_ms"]
            ),
            "token_before_initial_end": added["first_engine_token_ms"] < earlier["last_engine_token_ms"],
            "shared_engine_ticks": len(set(earlier["token_ticks_ms"]).intersection(added["token_ticks_ms"])),
        }
    return {
        "round": round_number,
        "requests": rows,
        "initial_return_order": sorted(INITIAL, key=lambda name: rows[name]["returned_ms"]),
        "return_order": sorted(rows, key=lambda name: rows[name]["returned_ms"]),
        "all_initial_started_before_first_finished": (
            max(rows[name]["scheduled_ms"] for name in INITIAL)
            < min(rows[name]["last_engine_token_ms"] for name in INITIAL)
        ),
        "refill_after_a5_ms": added["submitted_ms"] - rows["A5"]["returned_ms"],
        "refill_overlap": overlap,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    backend = VllmASR(args.model, max_num_seqs=4, gpu_memory_utilization=0.28, max_model_len=4096)
    try:
        inputs, descriptions = load_audio(args.input, backend)
        result = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "versions": {name: version(name) for name in ("vllm", "qwen-asr", "torch", "transformers")},
            "engine": backend.engine_options,
            "audio": descriptions,
            "rounds": [],
        }
        sampling = SamplingParams(temperature=0, max_tokens=256, output_kind=RequestOutputKind.DELTA)
        engine = backend.engine
        await asyncio.wait_for(run_round(engine, sampling, inputs, "warmup"), timeout=60)
        for round_number in range(1, args.rounds + 1):
            row = await asyncio.wait_for(run_round(engine, sampling, inputs, round_number), timeout=60)
            result["rounds"].append(row)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({
                "round": round_number,
                "return_order": row["return_order"],
                "refill_overlap": row["refill_overlap"],
                "returned_ms": {name: round(req["returned_ms"], 1) for name, req in row["requests"].items()},
                "finished": {name: [req["finish_reason"], bool(req["transcript"])] for name, req in row["requests"].items()},
            }), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    asyncio.run(main())
import asyncio
import hashlib
import logging
import os
import time
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketState

from accounts.archive_capture import begin_capture
from api_common import (
    ClientGone, InterviewAuthorization, MAX_UPLOAD_BYTES, MODEL_ID, TraceId, authenticate, authenticate_interview,
    configure_account_auth, configure_auth, while_connected,
)
from scheduler import ContinuousScheduler, Limits, Scheduler

MAX_AUDIO_SECONDS = 300
logger = logging.getLogger("qwen_asr_service")

SAMPLE_RATE = 16_000
FRAME_BYTES = SAMPLE_RATE // 10 * 2


def load_model():
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("ASR container must see exactly one CUDA GPU")
    logger.info("Loading %s on %s", MODEL_ID, torch.cuda.get_device_name(0))
    model = Qwen3ASRModel.from_pretrained(
        os.environ["MODEL_PATH"],
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=app.state.limits.batch_size,
        max_new_tokens=256,
    )
    # Initialize the actual batched CUDA path before advertising readiness.
    model.transcribe(
        audio=[(np.zeros(16000, dtype=np.float32), 16000) for _ in range(app.state.limits.batch_size)],
        context=[app.state.context] * app.state.limits.batch_size,
        language=None,
    )
    logger.warning("ASR startup batch warmup completed")
    return model


@asynccontextmanager
async def lifespan(application):
    configure_auth(application)
    words = [line.strip() for line in Path(os.environ["HOTWORDS_FILE"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    application.state.hotwords = words
    application.state.context = "The following words may appear in the audio: " + ", ".join(words)
    application.state.hotword_count = len(words)
    application.state.limits = Limits.from_env()
    preprocess_threads = int(os.environ.get("ASR_PREPROCESS_THREADS", "1"))
    if preprocess_threads not in (1, 2, 4, 8):
        raise ValueError("ASR_PREPROCESS_THREADS must be one of 1, 2, 4, 8")
    application.state.preprocess_threads = preprocess_threads
    backend = os.environ.get("ASR_BACKEND", "transformers")
    if backend not in {"transformers", "vllm"}:
        raise ValueError("ASR_BACKEND must be transformers or vllm")
    application.state.backend = backend
    application.state.live_receiving = Counter()
    async with AsyncExitStack() as resources:
        await configure_account_auth(application, resources)
        if backend == "vllm":
            from vllm_backend import VllmASR

            model = VllmASR(
                os.environ["MODEL_PATH"],
                max_num_seqs=application.state.limits.batch_size,
                gpu_memory_utilization=float(os.environ.get("ASR_VLLM_GPU_MEMORY_UTILIZATION", "0.28")),
                preprocess_threads=preprocess_threads,
            )
            resources.callback(model.close)
            await model.transcribe(np.zeros(16000, dtype=np.float32), application.state.context, "warmup")
            application.state.scheduler = ContinuousScheduler(model.transcribe, application.state.limits)
        else:
            model = load_model()

            def infer(batch):
                if len(batch) == 1:
                    audio, context = (batch[0].samples, 16000), batch[0].context
                else:
                    audio = [(job.samples, 16000) for job in batch]
                    context = [job.context for job in batch]
                return model.transcribe(audio=audio, context=context, language=None)

            application.state.scheduler = Scheduler(infer, application.state.limits)
        resources.push_async_callback(application.state.scheduler.close)
        yield


app = FastAPI(title="Qwen3-ASR local service", lifespan=lifespan)


async def _submit_audio(file, user_id, context, started_at, archive):
    scheduler = app.state.scheduler
    job = None
    queued_at = None
    try:
        try:
            if not file.size or file.size > MAX_UPLOAD_BYTES:
                raise HTTPException(400, "WAV must be nonempty and at most 15 MiB")
            # Keep uploads backed by temporary files while waiting for capacity.
            if archive is None or archive.audio_file is None:
                await run_in_threadpool(file.file.rollover)
            with sf.SoundFile(file.file) as audio:
                if audio.format not in ("WAV", "WAVEX") or audio.subtype != "PCM_16":
                    raise HTTPException(400, "Expected 16-bit PCM WAV")
                if archive is not None:
                    archive.event["duration_ms"] = round(audio.frames * 1000 / audio.samplerate)
                if audio.samplerate != 16000 or audio.channels != 1 or not 0 < audio.frames <= 16000 * MAX_AUDIO_SECONDS:
                    raise HTTPException(400, "Expected 16 kHz mono WAV, duration at most 300 seconds")
                queued_at = time.perf_counter()

                job = await scheduler.enqueue(
                    user_id, audio.frames / SAMPLE_RATE,
                    lambda: run_in_threadpool(audio.read, dtype="float32"), context, started_at,
                )
                if archive is not None:
                    archive.event["request_id"] = job.request_id
        finally:
            await file.close()
        return await asyncio.shield(job.future)
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(400, "Invalid WAV audio") from error
    except asyncio.CancelledError:
        if job is not None:
            scheduler.cancel(job)
        raise
    finally:
        if archive is not None and queued_at is not None:
            wait = job.queue_ms if job is not None and job.queue_ms else (time.perf_counter() - queued_at) * 1000
            archive.event["metrics"]["queue_ms"] = round(wait)


async def _transcribe_upload(request, file, user_id, context, started_at, archive):
    try:
        return await while_connected(
            _submit_audio(file, user_id, context, started_at, archive), request.receive, "http.disconnect"
        )
    except ClientGone as error:
        raise HTTPException(499, "Client disconnected") from error


class LiveCommit(BaseModel):
    type: Literal["commit"]
    model: str = Field(max_length=256)
    question_id: TraceId | None = None
    prompt: str = Field(default="", max_length=4000)


async def _receive_live(socket, user_id):
    counts = app.state.live_receiving
    limits = app.state.limits
    if counts[user_id] >= limits.max_per_user or counts.total() >= limits.max_pending:
        raise HTTPException(503, "实时转写连接已满")
    counts[user_id] += 1
    try:
        pcm = bytearray()
        while True:
            message = await asyncio.wait_for(socket.receive(), timeout=15)
            if message["type"] == "websocket.disconnect":
                raise ClientGone()
            frame = message.get("bytes")
            if frame is None:
                if not pcm:
                    raise HTTPException(400, "没有收到音频帧")
                return pcm, LiveCommit.model_validate_json(message.get("text"))
            if len(frame) != FRAME_BYTES:
                raise HTTPException(400, "实时音频须为 100 ms 的 16 kHz 单声道 PCM 帧")
            if len(pcm) + len(frame) > 2 * SAMPLE_RATE * MAX_AUDIO_SECONDS:
                raise HTTPException(400, "录音最长为 300 秒")
            pcm.extend(frame)
    finally:
        counts[user_id] -= 1
        if not counts[user_id]:
            del counts[user_id]


async def _finish_live(socket, user_id, pcm, commit):
    if commit.model != MODEL_ID:
        raise HTTPException(400, "Unsupported model")
    context = app.state.context
    if commit.prompt.strip():
        context += "\n" + commit.prompt.strip()
    scheduler = app.state.scheduler
    job = await scheduler.enqueue(
        user_id, len(pcm) / (2 * SAMPLE_RATE),
        lambda: run_in_threadpool(lambda: np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768),
        context, time.perf_counter(),
    )
    try:
        response = await asyncio.shield(job.future)
    except asyncio.CancelledError:
        scheduler.cancel(job)
        raise
    ids = {"question_id": commit.question_id, "request_id": response["request_id"]}
    await socket.send_json({
        "type": "transcript",
        "text": response["result"].text,
        "elapsedMs": response["elapsed_ms"],
        "requestId": response["request_id"],
        "queueMs": response["queue_ms"],
        "inferenceMs": response["inference_ms"],
        **ids,
    })
    await socket.send_json({"type": "done", **ids})


@app.websocket("/v1/audio/live")
async def live_audio(socket: WebSocket):
    try:
        user_id = await authenticate(socket)
    except HTTPException:
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        pcm, commit = await _receive_live(socket, user_id)
        await while_connected(
            _finish_live(socket, user_id, pcm, commit), socket.receive, "websocket.disconnect"
        )
    except (ClientGone, WebSocketDisconnect):
        return
    except ValidationError:
        await socket.send_json({"type": "error", "message": "实时转写提交指令无效"})
    except asyncio.TimeoutError:
        await socket.send_json({"type": "error", "message": "等待实时音频超时"})
    except HTTPException as error:
        detail = error.detail if isinstance(error.detail, dict) else {"message": error.detail}
        await socket.send_json({**detail, "type": "error"})
    except Exception:
        logger.exception("Live ASR failed")
        await socket.send_json({"type": "error", "message": "实时转写处理失败"})
    if socket.client_state != WebSocketState.DISCONNECTED:
        await socket.close()


@app.get("/health")
async def health():
    return {"status": "ready", "model": MODEL_ID, "backend": app.state.backend,
            "live_asr": True,
            "hotword_count": app.state.hotword_count,
            "preprocess_threads": app.state.preprocess_threads,
            "scheduler": {"queued": app.state.scheduler.queued, "running": app.state.scheduler.running,
                          "waiting_for_capacity": app.state.scheduler.waiting_for_capacity,
                          "batch_size": app.state.limits.batch_size,
                          "max_audio_seconds": app.state.limits.max_audio_seconds,
                          "single_audio_seconds": MAX_AUDIO_SECONDS}}


@app.get("/v1/asr/status")
async def status(user_id: Annotated[str, Depends(authenticate)]):
    return app.state.scheduler.snapshot(user_id, admin=user_id == "legacy")


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    user_id: Annotated[str, Depends(authenticate_interview)],
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
    question_id: Annotated[str | None, Form(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")] = None,
    source: Annotated[Literal["microphone", "system", "file"] | None, Form()] = None,
    segment_no: Annotated[int | None, Header(alias="X-Audio-Segment-No", ge=1, le=2147483647)] = None,
):
    start = time.perf_counter()
    context = app.state.context
    if prompt.strip():
        context += "\n" + prompt.strip()
    context_hash = hashlib.sha256(context.encode()).hexdigest()
    archive = begin_capture(
        request, user_id, "asr", question_id, uuid4().hex, model=MODEL_ID, source=source,
        audio_bytes=file.size, wav_size=file.size if file.size and file.size <= MAX_UPLOAD_BYTES else 0,
        segment_no=segment_no,
    )
    try:
        if archive is not None:
            word_list = {"server": app.state.hotwords}
            prefix = "The following words may appear in the audio:"
            if prompt.startswith(prefix):
                word_list["client"] = [word.strip() for word in prompt[len(prefix):].split(",") if word.strip()]
            archive.event["metrics"]["hotwords"] = word_list
            archive.event["metrics"]["context_sha256"] = context_hash
            await archive.retain_upload(file)
        if model != MODEL_ID:
            raise HTTPException(400, "Unsupported model")
        if response_format != "json":
            raise HTTPException(400, "Only response_format=json is supported")
        operation = _transcribe_upload(request, file, user_id, context, start, archive)
        if hasattr(request.state, "interview_deadline"):
            grant = InterviewAuthorization(request, authenticate_interview)
            response = await grant.wait(operation)
        else:
            response = await operation
        result = response.pop("result")
        if archive is not None:
            archive.event["transcript"] = result.text
            archive.event["metrics"].update({
                key: response[key] for key in (
                    "admission_ms", "read_ms", "queue_ms", "prepare_queue_ms",
                    "prepare_ms", "engine_ms", "inference_ms", "hotword_retry_ms",
                ) if key in response
            })
        if hasattr(request.state, "interview_deadline"):
            await authenticate_interview(request)
    except BaseException as error:
        if archive is not None:
            await archive.finish(error)
        raise
    if archive is not None:
        archive.event.update(status="success", error_code=None)
        await archive.finish()
    return {
        "text": result.text,
        "language": result.language,
        "question_id": question_id,
        **response,
        "context_sha256": context_hash,
    }

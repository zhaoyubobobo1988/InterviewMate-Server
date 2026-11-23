import asyncio
import hashlib
import logging
import os
import time
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketState

from api_common import TraceId, authenticate, configure_auth
from scheduler import ContinuousScheduler, Limits, Scheduler

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_AUDIO_SECONDS = 300
logger = logging.getLogger("qwen_asr_service")

SAMPLE_RATE = 16_000
FRAME_BYTES = SAMPLE_RATE // 10 * 2


class ClientGone(Exception):
    """The caller disconnected before the transcription finished."""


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
    application.state.context = "The following words may appear in the audio: " + ", ".join(words)
    application.state.hotword_count = len(words)
    application.state.limits = Limits.from_env()
    backend = os.environ.get("ASR_BACKEND", "transformers")
    if backend not in {"transformers", "vllm"}:
        raise ValueError("ASR_BACKEND must be transformers or vllm")
    application.state.backend = backend
    application.state.live_receiving = Counter()
    async with AsyncExitStack() as resources:
        if backend == "vllm":
            from vllm_backend import VllmASR

            model = VllmASR(
                os.environ["MODEL_PATH"],
                max_num_seqs=application.state.limits.batch_size,
                gpu_memory_utilization=float(os.environ.get("ASR_VLLM_GPU_MEMORY_UTILIZATION", "0.28")),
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


async def _submit_audio(file, user_id, context, started_at):
    scheduler = app.state.scheduler
    job = None
    try:
        try:
            if not file.size or file.size > MAX_UPLOAD_BYTES:
                raise HTTPException(400, "WAV must be nonempty and at most 15 MiB")
            # Keep uploads backed by temporary files while waiting for capacity.
            await run_in_threadpool(file.file.rollover)
            with sf.SoundFile(file.file) as audio:
                if audio.format not in ("WAV", "WAVEX") or audio.subtype != "PCM_16":
                    raise HTTPException(400, "Expected 16-bit PCM WAV")
                if audio.samplerate != 16000 or audio.channels != 1 or not 0 < audio.frames <= 16000 * MAX_AUDIO_SECONDS:
                    raise HTTPException(400, "Expected 16 kHz mono WAV, duration at most 300 seconds")
                job = await scheduler.enqueue(
                    user_id, audio.frames / 16000, lambda: audio.read(dtype="float32"), context, started_at
                )
        finally:
            await file.close()
        return await asyncio.shield(job.future)
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(400, "Invalid WAV audio") from error
    except asyncio.CancelledError:
        if job is not None:
            scheduler.cancel(job)
        raise


async def _while_connected(operation, receive, disconnect_type):
    async def wait_for_disconnect():
        while (await receive())["type"] != disconnect_type:
            pass

    submitted = asyncio.create_task(operation)
    disconnected = asyncio.create_task(wait_for_disconnect())
    try:
        finished, _ = await asyncio.wait((submitted, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if submitted in finished:
            return submitted.result()
        raise ClientGone()
    finally:
        submitted.cancel()
        disconnected.cancel()
        await asyncio.gather(submitted, disconnected, return_exceptions=True)


async def _transcribe_upload(request, file, user_id, context, started_at):
    try:
        return await _while_connected(
            _submit_audio(file, user_id, context, started_at), request.receive, "http.disconnect"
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
        lambda: np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768,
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
        await _while_connected(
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
            "scheduler": {"queued": app.state.scheduler.queued, "running": app.state.scheduler.running,
                          "waiting_for_capacity": app.state.scheduler.waiting_for_capacity,
                          "batch_size": app.state.limits.batch_size}}


@app.get("/v1/asr/status")
async def status(user_id: Annotated[str, Depends(authenticate)]):
    return app.state.scheduler.snapshot(user_id, admin=user_id == "legacy")


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    user_id: Annotated[str, Depends(authenticate)],
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
    question_id: Annotated[str | None, Form(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")] = None,
):
    start = time.perf_counter()
    if model != MODEL_ID:
        raise HTTPException(400, "Unsupported model")
    if response_format != "json":
        raise HTTPException(400, "Only response_format=json is supported")
    context = app.state.context
    if prompt.strip():
        context += "\n" + prompt.strip()

    response = await _transcribe_upload(request, file, user_id, context, start)
    result = response.pop("result")
    return {
        "text": result.text,
        "language": result.language,
        "question_id": question_id,
        **response,
        "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
    }

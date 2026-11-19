import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated

import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from answers import (
    AnswerContext,
    AnswerContextRequest,
    AnswerRequest,
    AnswerService,
    ClientGone,
    answer_events,
)
from scheduler import ContinuousScheduler, Limits, Scheduler, busy
from users import UserRegistry

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_AUDIO_SECONDS = 300
logger = logging.getLogger("qwen_asr_service")

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def load_model():
    import numpy as np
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
    application.state.token = os.environ["ASR_API_KEY"]
    if not application.state.token:
        raise RuntimeError("ASR_API_KEY must not be empty")
    words = [line.strip() for line in Path(os.environ["HOTWORDS_FILE"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    application.state.context = "The following words may appear in the audio: " + ", ".join(words)
    application.state.hotword_count = len(words)
    application.state.limits = Limits.from_env()
    application.state.registry = UserRegistry(os.environ.get("ASR_USERS_FILE"))
    backend = os.environ.get("ASR_BACKEND", "transformers")
    if backend not in {"transformers", "vllm"}:
        raise ValueError("ASR_BACKEND must be transformers or vllm")
    application.state.backend = backend
    application.state.answers = AnswerService.from_env()
    async with AsyncExitStack() as resources:
        await application.state.answers.start()
        resources.push_async_callback(application.state.answers.close)
        if backend == "vllm":
            import numpy as np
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


async def authenticate(authorization: Annotated[str | None, Header()] = None):
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Invalid API key")
    digest = hashlib.sha256(authorization[7:].encode()).hexdigest()
    if hmac.compare_digest(digest, hashlib.sha256(app.state.token.encode()).hexdigest()):
        return "legacy"
    try:
        app.state.registry.refresh()
    except (OSError, ValueError):
        logger.exception("User registry cannot be loaded")
        raise busy("user_registry_unavailable", "用户凭据配置暂不可用")
    user_id = app.state.registry.keys.get(digest)
    if user_id is None:
        raise HTTPException(401, "Invalid API key")
    return user_id


def _require_ai() -> AnswerService:
    service = app.state.answers
    if not service.ready:
        raise HTTPException(503, {"code": "ai_unavailable", "message": "AI 服务未配置"})
    return service


def _require_context(service: AnswerService, user_id: str, context_id: str) -> AnswerContext:
    context = service.contexts.get(user_id, context_id)
    if context is None:
        raise HTTPException(409, {"code": "answer_context_missing", "message": "回答上下文已失效，请重新上传"})
    return context


def _sse(event: dict) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n\n"


async def _sse_body(events):
    try:
        async for event in events:
            yield _sse(event)
    except ClientGone:
        return
    finally:
        # Propagate the close down the generator chain immediately instead of
        # waiting for the async-generator finaliser.
        await events.aclose()


async def audio_answer_events(service, request, user_id, context, transcript, text):
    """transcript -> queued -> start -> knowledge -> delta* -> done (or skipped)."""
    inner = None
    try:
        yield transcript
        if not text.strip():
            yield {"type": "done", "skipped": True}
            return
        inner = answer_events(service, request, user_id, context, text)
        async for event in inner:
            yield event
    finally:
        if inner is not None:
            await inner.aclose()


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


async def _transcribe_upload(request, file, user_id, context, started_at):
    async def wait_for_disconnect():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    submitted = asyncio.create_task(_submit_audio(file, user_id, context, started_at))
    disconnected = asyncio.create_task(wait_for_disconnect())
    try:
        finished, _ = await asyncio.wait((submitted, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if submitted in finished:
            return submitted.result()
        raise HTTPException(499, "Client disconnected")
    finally:
        submitted.cancel()
        disconnected.cancel()
        await asyncio.gather(submitted, disconnected, return_exceptions=True)


@app.get("/health")
async def health():
    service = app.state.answers
    return {"status": "ready", "model": MODEL_ID, "backend": app.state.backend,
            "hotword_count": app.state.hotword_count,
            "scheduler": {"queued": app.state.scheduler.queued, "running": app.state.scheduler.running,
                          "waiting_for_capacity": app.state.scheduler.waiting_for_capacity,
                          "batch_size": app.state.limits.batch_size},
            "ai": {"ready": service.ready, "model": service.model}}


@app.get("/v1/asr/status")
async def status(user_id: Annotated[str, Depends(authenticate)]):
    return app.state.scheduler.snapshot(user_id, admin=user_id == "legacy")


@app.post("/v1/answer-context")
async def answer_context(payload: AnswerContextRequest, user_id: Annotated[str, Depends(authenticate)]):
    service = _require_ai()
    context = AnswerContext.build(user_id, payload)
    service.contexts.put(context)
    return {"contextId": context.context_id, "model": service.model,
            "ready": service.ready, "chunkCount": len(context.chunks)}


@app.post("/v1/answers")
async def answers(payload: AnswerRequest, request: Request, user_id: Annotated[str, Depends(authenticate)]):
    service = _require_ai()
    context = _require_context(service, user_id, payload.contextId)
    events = answer_events(service, request, user_id, context, payload.question)
    return StreamingResponse(_sse_body(events), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/v1/audio/answers")
async def audio_answers(
    request: Request,
    user_id: Annotated[str, Depends(authenticate)],
    file: Annotated[UploadFile, File()],
    context_id: Annotated[str, Form(alias="contextId", max_length=128)],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
):
    start = time.perf_counter()
    service = _require_ai()
    context = _require_context(service, user_id, context_id)
    if model != MODEL_ID:
        raise HTTPException(400, "Unsupported model")
    if response_format != "json":
        raise HTTPException(400, "Only response_format=json is supported")
    asr_context = app.state.context
    if prompt.strip():
        asr_context += "\n" + prompt.strip()

    response = await _transcribe_upload(request, file, user_id, asr_context, start)
    result = response.pop("result")
    transcript = {
        "type": "transcript",
        "text": result.text,
        "elapsedMs": response["elapsed_ms"],
        "requestId": response["request_id"],
        "queueMs": response["queue_ms"],
        "inferenceMs": response["inference_ms"],
    }
    return StreamingResponse(
        _sse_body(audio_answer_events(service, request, user_id, context, transcript, result.text)),
        media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    user_id: Annotated[str, Depends(authenticate)],
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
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
        **response,
        "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
    }

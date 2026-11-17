import hashlib
import hmac
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
logger = logging.getLogger("qwen_asr_service")


def load_model():
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("ASR container must see exactly one CUDA GPU")
    logger.info("Loading %s on %s", MODEL_ID, torch.cuda.get_device_name(0))
    return Qwen3ASRModel.from_pretrained(
        os.environ["MODEL_PATH"],
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=256,
    )


@asynccontextmanager
async def lifespan(application):
    application.state.token = os.environ["ASR_API_KEY"]
    if not application.state.token:
        raise RuntimeError("ASR_API_KEY must not be empty")
    words = [line.strip() for line in Path(os.environ["HOTWORDS_FILE"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    application.state.context = "The following words may appear in the audio: " + ", ".join(words)
    application.state.hotword_count = len(words)
    application.state.inference_lock = threading.Lock()
    application.state.model = load_model()
    yield


app = FastAPI(title="Qwen3-ASR local service", lifespan=lifespan)


def authenticate(authorization: Annotated[str | None, Header()] = None):
    if authorization is None or not hmac.compare_digest(authorization, "Bearer " + app.state.token):
        raise HTTPException(401, "Invalid API key")


@app.get("/health")
def health():
    return {"status": "ready", "model": MODEL_ID, "hotword_count": app.state.hotword_count}


@app.post("/v1/audio/transcriptions", dependencies=[Depends(authenticate)])
async def transcribe(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
):
    if model != MODEL_ID:
        raise HTTPException(400, "Unsupported model")
    if response_format != "json":
        raise HTTPException(400, "Only response_format=json is supported")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "WAV must be nonempty and at most 2 MiB")
    try:
        with sf.SoundFile(io.BytesIO(data)) as audio:
            if audio.format not in ("WAV", "WAVEX") or audio.subtype != "PCM_16":
                raise HTTPException(400, "Expected 16-bit PCM WAV")
            if audio.samplerate != 16000 or audio.channels != 1 or not 0 < audio.frames <= 16000 * 30:
                raise HTTPException(400, "Expected 16 kHz mono WAV, duration at most 30 seconds")
            samples = audio.read(dtype="float32")
    except (sf.LibsndfileError, ValueError) as error:
        raise HTTPException(400, "Invalid WAV audio") from error
    context = app.state.context
    if prompt.strip():
        context += "\n" + prompt.strip()

    def infer():
        with app.state.inference_lock:
            return app.state.model.transcribe(audio=(samples, 16000), context=context, language=None)[0]

    start = time.perf_counter()
    try:
        result = await run_in_threadpool(infer)
    except Exception as error:
        logger.exception("ASR inference failed")
        raise HTTPException(500, "ASR inference failed; inspect the service log") from error
    return {
        "text": result.text,
        "language": result.language,
        "elapsed_ms": round((time.perf_counter() - start) * 1000),
        "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
    }

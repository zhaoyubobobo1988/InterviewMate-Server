"""Exercise real PCM upload and cancellation while the native decoder owns the file."""

import asyncio
from io import BytesIO
from tempfile import SpooledTemporaryFile
from threading import Event, get_ident
from time import perf_counter
from types import SimpleNamespace
import wave

import pytest
import soundfile as sf
from starlette.datastructures import UploadFile

import app as asr
from scheduler import ContinuousScheduler, Limits


def pcm_upload(seconds):
    wav = BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(32000 * seconds))
    stream = SpooledTemporaryFile()
    data = wav.getvalue()
    stream.write(data)
    stream.seek(0)
    return UploadFile(stream, filename="fixture.wav", size=len(data))


@pytest.mark.parametrize(("limit", "second_user", "seconds"), [
    ({"max_per_user": 1}, "first", 1),
    ({"max_pending": 1}, "other", 1),
    ({"max_audio_seconds": 30}, "other", 18),
])
def test_cancelled_pcm_read_retains_its_quota_and_open_file(monkeypatch, limit, second_user, seconds):
    async def scenario():
        async def transcribe(samples, context, request_id):
            assert samples.dtype.name == "float32" and len(samples) == seconds * 16000
            return SimpleNamespace(text="合成测试", language="Chinese")

        scheduler = ContinuousScheduler(transcribe, Limits(**limit))
        monkeypatch.setattr(asr.app.state, "scheduler", scheduler, raising=False)
        original = sf.SoundFile.read
        entered, release = Event(), Event()
        decoded = []
        loop_thread = get_ident()

        def blocked_read(audio, *args, **kwargs):
            assert get_ident() != loop_thread
            if not entered.is_set():
                entered.set()
                assert release.wait(4), "The event loop could not cancel the in-flight read"
            samples = original(audio, *args, **kwargs)
            decoded.append(samples.dtype.name)
            return samples

        monkeypatch.setattr(sf.SoundFile, "read", blocked_read)
        one, two = pcm_upload(seconds), pcm_upload(seconds)
        first = asyncio.create_task(asr._submit_audio(one, "first", "", perf_counter(), None))
        tasks = [first]
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            second = asyncio.create_task(asr._submit_audio(two, second_user, "", perf_counter(), None))
            tasks.append(second)
            async with asyncio.timeout(2):
                while not scheduler.waiting_for_capacity:
                    if second.done():
                        raise AssertionError("Second upload bypassed the in-flight decoder") from second.exception()
                    await asyncio.sleep(0.005)
            first.cancel()
            await asyncio.sleep(0)
            first.cancel()
            await asyncio.sleep(0.02)
            assert not one.file.closed and not second.done() and not decoded
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await first
            response = await asyncio.wait_for(second, 2)
            assert response["result"].text == "合成测试"
            assert decoded == ["float32", "float32"]
            assert one.file.closed and two.file.closed
            assert not scheduler.users and scheduler.audio_seconds == scheduler.waiting_for_capacity == 0
        finally:
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await one.close()
            await two.close()
            await scheduler.close()

    asyncio.run(scenario())

import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

import app as service


class TranscriptionContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        words = Path(self.tmp.name) / "words.txt"
        words.write_text("MySQL\nRedis\n", encoding="utf-8")
        self.env = patch.dict(os.environ, {"ASR_API_KEY": "test-secret", "HOTWORDS_FILE": str(words)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.engine = SimpleNamespace(transcribe=lambda **kwargs: [SimpleNamespace(text="你了解 MySQL 吗？", language="Chinese")])
        self.loader = patch.object(service, "load_model", return_value=self.engine)
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.client = TestClient(service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def wav(self, rate=16000, channels=1, seconds=1):
        content = io.BytesIO()
        shape = (int(rate * seconds), channels)
        sf.write(content, np.zeros(shape), rate, format="WAV", subtype="PCM_16")
        return content.getvalue()

    def request(self, audio=None, token="test-secret", **fields):
        return self.client.post("/v1/audio/transcriptions", headers={"Authorization": "Bearer " + token}, files={"file": ("speech.wav", self.wav() if audio is None else audio, "audio/wav")}, data={"model": service.MODEL_ID, **fields})

    def test_authenticated_wav_reaches_engine_with_terms_and_prompt(self):
        calls = []

        def infer(**kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(text="你了解 MySQL 吗？", language="Chinese")]

        self.engine.transcribe = infer
        response = self.request(prompt="PostgreSQL")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "你了解 MySQL 吗？")
        self.assertEqual(len(calls), 1)
        self.assertIn("MySQL", calls[0]["context"])
        self.assertIn("PostgreSQL", calls[0]["context"])
        self.assertEqual(calls[0]["audio"][1], 16000)

    def test_invalid_key_is_rejected(self):
        self.assertEqual(self.request(token="wrong").status_code, 401)

    def test_invalid_audio_and_rate_are_rejected(self):
        self.assertEqual(self.request(audio=b"not a wave").status_code, 400)
        self.assertEqual(self.request(audio=self.wav(rate=48000)).status_code, 400)
        self.assertEqual(self.request(audio=self.wav(channels=2)).status_code, 400)
        self.assertEqual(self.request(audio=self.wav(seconds=30.1)).status_code, 400)

    def test_upload_limit_is_enforced(self):
        self.assertEqual(self.request(audio=b"x" * (service.MAX_UPLOAD_BYTES + 1)).status_code, 400)

    def test_model_failure_remains_visible(self):
        def broken(**_kwargs):
            raise RuntimeError("test failure")

        self.engine.transcribe = broken
        self.assertEqual(self.request().status_code, 500)


if __name__ == "__main__":
    unittest.main()

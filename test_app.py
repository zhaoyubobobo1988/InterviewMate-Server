import io
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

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
        self.registry = Path(self.tmp.name) / "registry.json"
        self.registry.write_text(json.dumps({"users": [{"user_id": "alice", "key_sha256": hashlib.sha256(b"alice-secret").hexdigest(), "enabled": True}]}))
        self.env = patch.dict(os.environ, {"ASR_API_KEY": "test-secret", "HOTWORDS_FILE": str(words), "ASR_USERS_FILE": str(self.registry)})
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
        self.assertEqual(response.json()["batch_size"], 1)
        self.assertGreaterEqual(response.json()["queue_ms"], 0)
        self.assertEqual(len(response.json()["request_id"]), 32)

    def test_personal_key_and_disable_work_without_model_restart(self):
        self.assertEqual(self.request(token="alice-secret").status_code, 200)
        self.registry.write_text('{"users": []}')
        self.assertEqual(self.request(token="alice-secret").status_code, 401)
        self.assertEqual(self.request().status_code, 200)

    def test_user_cannot_read_other_user_counts(self):
        personal = self.client.get("/v1/asr/status", headers={"Authorization": "Bearer alice-secret"})
        self.assertEqual(personal.status_code, 200)
        self.assertNotIn("users_outstanding", personal.json())
        admin = self.client.get("/v1/asr/status", headers={"Authorization": "Bearer test-secret"})
        self.assertIn("users_outstanding", admin.json())

    def test_two_authenticated_http_requests_keep_personal_contexts(self):
        def infer(**kwargs):
            contexts = kwargs["context"] if isinstance(kwargs["context"], list) else [kwargs["context"]]
            return [SimpleNamespace(text=context, language="Chinese") for context in contexts]

        self.engine.transcribe = infer
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.request, token=token, prompt=term) for token, term in [("test-secret", "CNC"), ("alice-secret", "PostgreSQL")]]
            responses = [future.result(timeout=3) for future in futures]
        self.assertTrue(all(response.status_code == 200 for response in responses))
        self.assertIn("CNC", responses[0].json()["text"])
        self.assertNotIn("PostgreSQL", responses[0].json()["text"])
        self.assertIn("PostgreSQL", responses[1].json()["text"])
        self.assertNotIn("CNC", responses[1].json()["text"])

    def test_invalid_key_is_rejected(self):
        self.assertEqual(self.request(token="wrong").status_code, 401)

    def test_invalid_audio_and_rate_are_rejected(self):
        self.assertEqual(self.request(audio=b"not a wave").status_code, 400)
        self.assertEqual(self.request(audio=self.wav(rate=48000)).status_code, 400)
        self.assertEqual(self.request(audio=self.wav(channels=2)).status_code, 400)
        self.assertEqual(self.request(audio=self.wav(seconds=300.1)).status_code, 400)

    def test_long_audio_duration_limits(self):
        for seconds in (31, 180, 300):
            response = self.request(audio=self.wav(seconds=seconds))
            self.assertEqual(response.status_code, 200, f"{seconds}s rejected: {response.text}")
            self.assertTrue(response.json()["text"])
        rejected = self.request(audio=self.wav(seconds=300.1))
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("300 seconds", rejected.json()["detail"])

    def test_upload_limit_is_enforced(self):
        self.assertEqual(service.MAX_UPLOAD_BYTES, 15 * 1024 * 1024)
        self.assertEqual(self.request(audio=b"x" * (service.MAX_UPLOAD_BYTES + 1)).status_code, 400)

    def test_model_failure_remains_visible(self):
        def broken(**_kwargs):
            raise RuntimeError("test failure")

        self.engine.transcribe = broken
        self.assertEqual(self.request().status_code, 500)


class ContinuousBackendContractTests(unittest.TestCase):
    def test_vllm_backend_uses_the_authenticated_wav_route_and_hotwords(self):
        model = SimpleNamespace(
            transcribe=AsyncMock(return_value=SimpleNamespace(text="请解释 PostgreSQL。", language="Chinese")),
            close=Mock(),
        )
        factory = Mock(return_value=model)
        content = io.BytesIO()
        sf.write(content, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        with tempfile.TemporaryDirectory() as directory:
            words = Path(directory) / "words.txt"
            words.write_text("MySQL\n", encoding="utf-8")
            with (
                patch.dict(os.environ, {
                    "ASR_API_KEY": "test-secret",
                    "ASR_BACKEND": "vllm",
                    "ASR_USERS_FILE": "",
                    "HOTWORDS_FILE": str(words),
                    "MODEL_PATH": "/models/Qwen3-ASR-1.7B",
                }),
                patch.dict(sys.modules, {"vllm_backend": SimpleNamespace(VllmASR=factory)}),
                TestClient(service.app) as client,
            ):
                self.assertEqual(client.get("/health").json()["backend"], "vllm")
                response = client.post(
                    "/v1/audio/transcriptions",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"file": ("speech.wav", content.getvalue(), "audio/wav")},
                    data={"prompt": "PostgreSQL"},
                )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["text"], "请解释 PostgreSQL。")
        self.assertEqual(body["batch_size"], 1)
        self.assertEqual(model.transcribe.await_count, 2)
        samples, context, request_id = model.transcribe.await_args.args
        self.assertEqual(len(samples), 16000)
        self.assertIn("MySQL", context)
        self.assertIn("PostgreSQL", context)
        self.assertEqual(request_id, body["request_id"])
        model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

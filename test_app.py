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
from starlette.websockets import WebSocketDisconnect
import numpy as np
import soundfile as sf

import app as service


class TranscriptionContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        words = Path(self.tmp.name) / "words.txt"
        words.write_text("MySQL\nRedis\nKafka\n", encoding="utf-8")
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

    def test_transcription_retries_a_copied_public_hotword_list(self):
        echo = SimpleNamespace(text="MySQL、Redis、Kafka。", language="Chinese")
        actual_question = SimpleNamespace(text="MySQL 数据库底层是怎么工作的？", language="Chinese")
        self.engine.transcribe = Mock(side_effect=[[echo], [actual_question]])

        response = self.request(question_id="mysql-internals")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], actual_question.text)
        self.assertEqual(response.json()["question_id"], "mysql-internals")
        first, second = self.engine.transcribe.call_args_list
        self.assertIn("MySQL, Redis, Kafka", first.kwargs["context"])
        self.assertEqual(second.kwargs["context"], "")
        self.assertIs(first.kwargs["audio"][0], second.kwargs["audio"][0])

    def test_repeated_hotword_list_is_not_returned_as_a_question(self):
        echo = SimpleNamespace(text="MySQL、Redis、Kafka。", language="Chinese")
        self.engine.transcribe = Mock(return_value=[echo])

        response = self.request()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "")
        self.assertEqual(self.engine.transcribe.call_count, 2)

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

    def test_buffered_upload_preserves_question_id_and_answers_have_separate_routes(self):
        response = self.request(token="alice-secret", question_id="buffered-a")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["question_id"], "buffered-a")
        self.assertEqual(self.client.post("/v1/answers/stream").status_code, 404)
        self.assertEqual(self.client.post("/v1/audio/answers").status_code, 404)

    def test_live_frames_use_the_same_final_asr_and_question_id(self):
        calls = []

        def infer(**kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(text="请解释数据库索引。", language="Chinese")]

        self.engine.transcribe = infer
        with self.client.websocket_connect("/v1/audio/live", headers={"Authorization": "Bearer alice-secret"}) as socket:
            for _ in range(6):
                socket.send_bytes(bytes(service.FRAME_BYTES))
            socket.send_json({"type": "commit", "model": service.MODEL_ID, "question_id": "live-a", "prompt": "B+ 树"})
            result = socket.receive_json()
            done = socket.receive_json()
        self.assertEqual(result["type"], "transcript")
        self.assertEqual(result["question_id"], "live-a")
        self.assertEqual(result["text"], "请解释数据库索引。")
        self.assertEqual(len(result["request_id"]), 32)
        self.assertEqual(done, {"type": "done", "question_id": "live-a", "request_id": result["request_id"]})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["audio"][0].size, 9600)
        self.assertIn("B+ 树", calls[0]["context"])

    def test_live_denies_unauthenticated_and_rejects_the_wrong_frame_size(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/v1/audio/live"):
                self.fail("Live ASR accepted an unauthenticated socket")
        with self.client.websocket_connect("/v1/audio/live", headers={"Authorization": "Bearer alice-secret"}) as socket:
            socket.send_bytes(b"short")
            self.assertEqual(socket.receive_json()["type"], "error")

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
            words.write_text("MySQL\nRedis\nKafka\n", encoding="utf-8")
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
                model.transcribe.side_effect = [
                    SimpleNamespace(text="MySQL、Redis、Kafka。", language="Chinese"),
                    SimpleNamespace(text="请解释 MySQL 的底层结构。", language="Chinese"),
                ]
                recovered = client.post(
                    "/v1/audio/transcriptions",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"file": ("mysql.wav", content.getvalue(), "audio/wav")},
                )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["text"], "请解释 PostgreSQL。")
        self.assertEqual(body["batch_size"], 1)
        self.assertEqual(model.transcribe.await_count, 4)
        samples, context, request_id = model.transcribe.await_args_list[1].args
        self.assertEqual(len(samples), 16000)
        self.assertIn("MySQL", context)
        self.assertIn("PostgreSQL", context)
        self.assertEqual(request_id, body["request_id"])
        self.assertEqual(recovered.status_code, 200)
        self.assertEqual(recovered.json()["text"], "请解释 MySQL 的底层结构。")
        first, retry = model.transcribe.await_args_list[-2:]
        self.assertIs(first.args[0], retry.args[0])
        self.assertEqual(retry.args[1], "")
        self.assertEqual(retry.args[2], recovered.json()["request_id"] + "-plain")
        model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

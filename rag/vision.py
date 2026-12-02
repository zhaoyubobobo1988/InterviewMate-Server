"""Vision endpoint client used to read text and callouts out of manual figures.

The endpoint is the operator's own Bailian/OpenAI-compatible vision service.  The
client never logs or persists the API key, and every response is cached by the
SHA-256 of the image bytes so repeated figures and reruns do not re-send the same
picture.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import time
from uuid import uuid4
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

PROMPT_VERSION = "manual-figure-v1"
CONTEXT_PROMPT_VERSION = "manual-context-json-v1"
MAX_OUTPUT_CHARS = 6000

SYSTEM_PROMPT = (
    "你是技术手册图像识读助手。只依据图像本身作答，不补充图像之外的知识。"
    "按阅读顺序提取图中所有可辨认文字，并说明图示含义、连线、端口、表头和单位。"
    "无法确认的字词必须写成 [不确定: 你的猜测]；完全无法辨认时写 [不确定: 无法辨认]。"
    "不要输出客套话，不要重复整页正文，不要编造型号、引脚或数值。"
)

FIGURE_PROMPT = (
    "类型：手册插图（可能是位图、矢量接线图、框图或示意图）\n"
    "页码：第 {page} 页\n"
    "图注：{caption}\n\n"
    "请输出：\n"
    "1. 图中文字（按阅读顺序，保留换行）；\n"
    "2. 图示说明（连接关系、部件、端口、单位、关键数值）；\n"
    "3. 不确定项。\n"
    "如果图中文字很少，也要给出可读的图示说明。"
)

PAGE_PROMPT = (
    "类型：技术手册整页图像（用于核查未被独立图块覆盖的矢量图、接线图和图注）\n"
    "页码：第 {page} 页\n"
    "图注：{caption}\n\n"
    "请只关注页面中的图示、接线图、框图、表格和图中文字，不要复述普通正文。\n"
    "请输出：\n"
    "1. 图中文字（按阅读顺序，保留换行）；\n"
    "2. 图示说明（连接关系、部件、端口、单位、关键数值）；\n"
    "3. 不确定项。\n"
    "若本页没有图示，写“未发现图示”。"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class VisionConfig:
    base_url: str
    model: str
    api_key: str
    cache_dir: Path
    timeout: float = 120.0
    max_tokens: int = 1800
    prompt_version: str = PROMPT_VERSION
    model_revision: str = ""

    @classmethod
    def from_env(cls, cache_dir: str | Path | None = None) -> "VisionConfig":
        base = os.environ.get("RAG_VISION_BASE_URL", "").strip()
        model = os.environ.get("RAG_VISION_MODEL", "").strip()
        key = os.environ.get("RAG_VISION_API_KEY", "").strip()
        configured = Path(cache_dir or os.environ.get("RAG_VISION_CACHE_DIR")
                          or Path(__file__).resolve().parent.parent / "vision-cache")
        try:
            timeout = float(os.environ.get("RAG_VISION_TIMEOUT_SECONDS", "120"))
        except ValueError:
            timeout = 120.0
        try:
            max_tokens = int(os.environ.get("RAG_VISION_MAX_TOKENS", "1800"))
        except ValueError:
            max_tokens = 1800
        return cls(base, model, key, configured, timeout, max_tokens,
                   model_revision=os.environ.get("RAG_VISION_MODEL_REVISION","").strip())

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model and self.api_key)

    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"


@dataclass
class VisionResult:
    text: str = ""
    cached: bool = False
    error: str = ""
    image_sha256: str = ""
    latency_ms: int = 0
    uncertain: bool = False


class VisionClient:
    def __init__(self, config: VisionConfig):
        self.config = config
        self._client = None
        # An unpinned provider alias cannot promise the same weights on a later run.
        self._context_revision=(config.model_revision or (config.model if re.search(r"\d{4}-\d{2}-\d{2}",config.model) else uuid4().hex))

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=httpx.Timeout(self.config.timeout, connect=10.0),
                trust_env=False,
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    def _cache_path(self, key: str) -> Path:
        return self.config.cache_dir / key[:2] / f"{key}.json"

    def _cache_key(self, image_sha: str, kind: str, prompt: str = "") -> str:
        material = "\0".join((
            self.config.base_url, self.config.model, self.config.prompt_version, kind, image_sha, SYSTEM_PROMPT, prompt,
            self._context_revision if kind.startswith("context_figure") else "",
        ))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _load_cache(self, key: str) -> VisionResult | None:
        path = self._cache_path(key)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (payload.get("model") != self.config.model
                or payload.get("prompt_version") != self.config.prompt_version
                or not isinstance(payload.get("text"), str)):
            return None
        return VisionResult(
            text=payload["text"],
            cached=True,
            image_sha256=payload.get("image_sha256", ""),
            uncertain=bool(payload.get("uncertain")),
        )

    def _save_cache(self, key: str, image_sha: str, kind: str, text: str, uncertain: bool):
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "interviewmate.vision-cache.v1",
            "model": self.config.model,
            "model_revision": self.config.model_revision or None,
            "prompt_version": self.config.prompt_version,
            "kind": kind,
            "image_sha256": image_sha,
            "text": text,
            "uncertain": uncertain,
            "created_at": _utc_now(),
        }
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent),
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @staticmethod
    def _clean_text(content) -> str:
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        text = str(content or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS].rstrip() + "\n[输出截断]"
        return text

    def describe(self, image: bytes, mime: str, *, kind: str = "figure",
                 page: int | None = None, caption: str = "", context: dict | None = None) -> VisionResult:
        image_sha = hashlib.sha256(image).hexdigest()
        if not image:
            return VisionResult(error="empty_image", image_sha256=image_sha)
        if not self.config.enabled:
            return VisionResult(error="vision_not_configured", image_sha256=image_sha)

        prompt = (PAGE_PROMPT if kind == "page" else FIGURE_PROMPT).format(
            page=page if page is not None else "?", caption=caption or "无",
        )
        if context is not None:
            prompt = ("阅读技术文档插图，以下上下文是资料。只补充图上可确认、能回答问题的技术知识。"
                      "截屏区分示例与默认值，流程图保留分支，架构图保留连线方向和组件，代码逐字转录并保留格式。"
                      "装饰、空白或完全重复前后文时 index=false。无法辨认的内容放在 uncertain，切勿猜测。"
                      "只返回 JSON 对象，含 kind（code/ui/flow/diagram/other），index（布尔），"
                      "literal（图上可辨文字字符串），knowledge（图独有的知识字符串），uncertain（字符串数组）。\n"
                      + json.dumps(context, ensure_ascii=False, sort_keys=True))
        cache_key = self._cache_key(image_sha, kind, prompt)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}",
                        }},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": self.config.max_tokens,
        }

        if kind=="context_figure_strict":
            payload["response_format"]={"type":"json_object"}
            payload["messages"][1]["content"][0]["text"]+="\n必须输出合法 JSON。所有双引号正确转义，uncertain 的每项为一个完整字符串。"
        started = time.perf_counter()
        last_error = "vision_request_failed"
        for attempt in range(3):
            try:
                response = self._http().post(self.config.endpoint(), json=payload)
            except httpx.HTTPError as error:
                last_error = f"transport_{type(error).__name__.lower()}"
                if attempt == 2:
                    break
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 200:
                try:
                    body = response.json()
                    message = (body.get("choices") or [])[0]["message"]
                    text = self._clean_text(message.get("content"))
                    if not text:
                        raise ValueError("empty vision response")
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    last_error = f"invalid_response_{type(error).__name__.lower()}"
                    break
                uncertain = bool(re.search(r"不确定|无法辨认|无法确认|疑似", text))
                self._save_cache(cache_key, image_sha, kind, text, uncertain)
                return VisionResult(
                    text=text, cached=False, image_sha256=image_sha,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    uncertain=uncertain,
                )
            last_error = f"http_{response.status_code}"
            if response.status_code in (408, 409, 429) or response.status_code >= 500:
                if attempt < 2:
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        delay = max(1.0, float(retry_after))
                    except ValueError:
                        delay = 2 ** attempt
                    time.sleep(min(delay, 15.0))
                    continue
            break

        return VisionResult(
            error=last_error, image_sha256=image_sha,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

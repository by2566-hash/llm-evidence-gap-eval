"""OpenAI-compatible HTTP transport with transcript-level replay and bounded output."""

import asyncio
import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import canonical, digest

DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_dotenv(path=None):
    """Load KEY=VALUE pairs from a local .env file without overwriting existing env vars."""
    env_path = DEFAULT_ENV_PATH if path is None else Path(path)
    if not env_path.is_file():
        return {}
    loaded = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)
        loaded[key] = True
    return loaded


@dataclass(frozen=True)
class Config:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    release_tag: str = "DeepSeek-V4.1-Flash-1017"  # operator's documented release, separate from response.model
    key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0
    max_tokens: int = 6000
    thinking: bool | None = False


class HTTPTransport:
    async def stream(self, config, body):
        load_dotenv()
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def emit(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def read():
            try:
                key = os.environ.get(config.key_env)
                if not key:
                    raise RuntimeError(f"missing {config.key_env}")
                request = urllib.request.Request(
                    config.base_url.rstrip("/") + "/chat/completions",
                    data=canonical(body).encode(),
                    headers={
                        "Authorization": "Bearer " + key,
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(request, timeout=90) as response:
                    for raw in response:
                        line = raw.decode().strip()
                        if line.startswith("data:"):
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                emit(None)
                                return
                            emit(json.loads(payload))
                raise ValueError("SSE disconnected before DONE")
            except Exception as exc:
                emit(exc)

        worker = asyncio.create_task(asyncio.to_thread(read))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            await worker


class Model:
    def __init__(self, ledger, config=Config(), transport=None):
        self.ledger, self.config = ledger, config
        self.transport = transport or HTTPTransport()
        self.locks = {}
        self.calls = []

    async def chunks(self, stage, instruction, payload, *, lines=False):
        body = dict(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": canonical(payload)},
            ],
        )
        if not lines:
            body["response_format"] = {"type": "json_object"}
        if self.config.thinking is not None:
            body["thinking"] = {
                "type": "enabled" if self.config.thinking else "disabled"
            }
        key = digest(
            {
                "wire_schema": 1,
                "prompt_revision": 1,
                "stage": stage,
                "config": asdict(self.config),
                "body": body,
            }
        )
        async with self.locks.setdefault(key, asyncio.Lock()):
            cached = self.ledger.cached(key)
            if cached is not None:
                self.calls.append(
                    {"key": key, "stage": stage, "cached": True, **cached["meta"]}
                )
                yield cached["text"]
                return
            parts, usage, snapshot, fingerprint, stop = [], None, None, None, None
            start = time.monotonic()
            async for packet in self.transport.stream(self.config, body):
                snapshot = packet.get("model") or snapshot
                fingerprint = packet.get("system_fingerprint") or fingerprint
                usage = packet.get("usage") or usage
                for choice in packet.get("choices", ()):
                    stop = choice.get("finish_reason") or stop
                    part = choice.get("delta", {}).get("content")
                    if part:
                        parts.append(part)
                        yield part
            if stop != "stop" or not parts:
                raise ValueError(f"incomplete generation: {stop}")
            meta = dict(
                server_model=snapshot,
                system_fingerprint=fingerprint,
                usage=usage,
                elapsed_s=round(time.monotonic() - start, 5),
            )
            self.ledger.put_cache(key, {"text": "".join(parts), "meta": meta})
            self.calls.append({"key": key, "stage": stage, "cached": False, **meta})

    async def ask(self, stage, instruction, payload):
        return json.loads(
            "".join([c async for c in self.chunks(stage, instruction, payload)])
        )

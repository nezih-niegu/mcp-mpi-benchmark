"""Thin streaming client for the local Ollama HTTP API.

Streaming is mandatory here, not cosmetic: time-to-first-token (T11) can only
be observed if the response is consumed incrementally.

Used by the MPI agent (rank 1) and, optionally, by the MCP baseline runner so
that both pipelines can end in generation by the *same* local model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from .metrics import NS_PER_MS


class OllamaError(RuntimeError):
    """Ollama is unreachable, the model is missing, or the request failed."""


@dataclass
class ChatResult:
    """Outcome of one ``/api/chat`` call."""

    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    first_token_ns: Optional[int] = None     # perf_counter_ns of first chunk
    finished_ns: Optional[int] = None
    started_ns: Optional[int] = None
    eval_count: Optional[int] = None         # generated tokens (exact)
    prompt_eval_count: Optional[int] = None
    eval_duration_ns: Optional[int] = None
    token_counts_exact: bool = False
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def generated_tokens(self) -> Optional[int]:
        if self.eval_count is not None:
            return self.eval_count
        if not self.content:
            return None
        # Documented estimate: ~4 characters per token.  Flagged by
        # token_counts_exact=False so analysis can separate the two.
        return max(1, round(len(self.content) / 4))

    @property
    def generation_ms(self) -> Optional[float]:
        if self.first_token_ns and self.finished_ns:
            return (self.finished_ns - self.first_token_ns) / NS_PER_MS
        return None


class OllamaClient:
    """Minimal, dependency-light client (httpx only)."""

    def __init__(self, host: str = "http://localhost:11434", model: str = "qwen2.5:14b",
                 *, timeout: float = 120.0, temperature: float = 0.0,
                 num_predict: int = 512, seed: int = 42):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.options = {
            "temperature": temperature,
            "num_predict": num_predict,
            "seed": seed,
        }
        self._client = httpx.Client(timeout=timeout)

    # -- environment checks ------------------------------------------------
    def version(self) -> str:
        try:
            r = self._client.get(f"{self.host}/api/version", timeout=5.0)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"cannot reach Ollama at {self.host}: {exc}. Start it with `ollama serve`."
            ) from exc
        return r.json().get("version", "unknown")

    def list_models(self) -> List[str]:
        try:
            r = self._client.get(f"{self.host}/api/tags", timeout=10.0)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"cannot list Ollama models: {exc}") from exc
        return [m.get("name", "") for m in r.json().get("models", [])]

    def has_model(self, model: Optional[str] = None) -> bool:
        target = model or self.model
        available = self.list_models()
        if target in available:
            return True
        # `qwen2.5:14b` should match a locally tagged `qwen2.5:14b-instruct-q4_K_M`
        base = target.split(":")[0]
        return any(name.split(":")[0] == base for name in available)

    def check(self) -> Dict[str, Any]:
        """Full preflight: reachable + model installed.  Never pulls a model."""
        info: Dict[str, Any] = {"host": self.host, "model": self.model}
        info["version"] = self.version()
        models = self.list_models()
        info["installed_models"] = models
        if not self.has_model():
            raise OllamaError(
                f"model {self.model!r} is not installed on {self.host}. "
                f"Installed: {', '.join(models) or '(none)'}. "
                f"Install it explicitly with `ollama pull {self.model}` "
                f"(this benchmark never downloads models automatically)."
            )
        info["model_present"] = True
        return info

    def supports_tools(self) -> bool:
        """Probe whether the configured model accepts a ``tools`` argument."""
        probe_tool = [{
            "type": "function",
            "function": {"name": "noop", "description": "probe",
                         "parameters": {"type": "object", "properties": {}}},
        }]
        try:
            r = self._client.post(
                f"{self.host}/api/chat",
                json={"model": self.model, "messages": [{"role": "user", "content": "hi"}],
                      "tools": probe_tool, "stream": False,
                      "options": {"num_predict": 1}},
                timeout=self.timeout,
            )
        except httpx.HTTPError:
            return False
        if r.status_code >= 400:
            return "does not support tools" not in r.text.lower() and r.status_code < 500
        return True

    # -- inference ---------------------------------------------------------
    def chat(self, messages: List[Dict[str, Any]], *,
             tools: Optional[List[Dict[str, Any]]] = None,
             stream: bool = True,
             fmt: Optional[str] = None) -> ChatResult:
        """Call ``/api/chat``.  Captures first-token and completion timestamps."""
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": dict(self.options),
        }
        if tools:
            body["tools"] = tools
        if fmt:
            body["format"] = fmt

        result = ChatResult(started_ns=time.perf_counter_ns())
        try:
            if not stream:
                r = self._client.post(f"{self.host}/api/chat", json=body)
                if r.status_code >= 400:
                    result.error = f"HTTP {r.status_code}: {r.text[:300]}"
                    return result
                obj = r.json()
                result.first_token_ns = time.perf_counter_ns()
                self._absorb(result, obj)
                result.finished_ns = time.perf_counter_ns()
                return result

            with self._client.stream("POST", f"{self.host}/api/chat", json=body) as response:
                if response.status_code >= 400:
                    body_text = response.read().decode("utf-8", "replace")
                    result.error = f"HTTP {response.status_code}: {body_text[:300]}"
                    return result
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    chunk = (obj.get("message") or {})
                    piece = chunk.get("content") or ""
                    calls = chunk.get("tool_calls") or []
                    if (piece or calls) and result.first_token_ns is None:
                        result.first_token_ns = time.perf_counter_ns()
                    self._absorb(result, obj)
                    if obj.get("done"):
                        break
            result.finished_ns = time.perf_counter_ns()
        except httpx.HTTPError as exc:
            result.error = f"{type(exc).__name__}: {exc}"
        return result

    @staticmethod
    def _absorb(result: ChatResult, obj: Dict[str, Any]) -> None:
        message = obj.get("message") or {}
        result.content += message.get("content") or ""
        for call in message.get("tool_calls") or []:
            result.tool_calls.append(call)
        if obj.get("done"):
            if obj.get("eval_count") is not None:
                result.eval_count = obj["eval_count"]
                result.token_counts_exact = True
            result.prompt_eval_count = obj.get("prompt_eval_count")
            result.eval_duration_ns = obj.get("eval_duration")

    def close(self) -> None:
        self._client.close()


def parse_tool_call(result: ChatResult, valid_names: Optional[List[str]] = None
                    ) -> Optional[Dict[str, Any]]:
    """Extract a structured tool call.

    Prefers the model's *native* ``tool_calls`` field.  Falls back to a JSON
    object embedded in the content, which is what models without native tool
    support emit; that fallback is reported separately so tool-call
    reliability is not overstated.
    """
    for call in result.tool_calls:
        fn = call.get("function") or {}
        name = fn.get("name")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"query": args}
        if name and (valid_names is None or name in valid_names):
            return {"name": name, "arguments": args or {}, "native": True}

    content = (result.content or "").strip()
    if not content:
        return None
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    args = obj.get("arguments") or obj.get("args") or obj.get("parameters") or {}
    if name and (valid_names is None or name in valid_names):
        return {"name": name, "arguments": args if isinstance(args, dict) else {}, "native": False}
    return None

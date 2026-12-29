"""Async OpenAI-compatible streaming client and a deterministic test provider.
Tracks server usage if reported. Only retry before emitting the first text.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx


def _ensure_loopback_no_proxy() -> None:
    """Keep loopback model traffic local."""
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _is_local_base_url(url: str) -> bool:
    """Return True for loopback or private LAN endpoints."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return host.endswith(".local") or host.endswith(".internal")


def _extract_cached_tokens(usage: Dict[str, Any]) -> Optional[int]:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return int(details["cached_tokens"])
    if isinstance(usage.get("prompt_cache_hit_tokens"), int):
        return int(usage["prompt_cache_hit_tokens"])
    return None


class BaseStreamClient:
    """Interface yielding raw text chunks (tokens) as they stream from the model."""

    is_local_endpoint: bool = False
    last_usage: Dict[str, Any]
    last_prompt_tokens: Optional[int]
    last_cached_tokens: Optional[int]

    def __init__(self) -> None:
        self.last_usage = {}
        self.last_prompt_tokens = None
        self.last_cached_tokens = None

    def _reset_usage(self) -> None:
        self.last_usage = {}
        self.last_prompt_tokens = None
        self.last_cached_tokens = None

    def _record_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        if not isinstance(usage, dict) or not usage:
            return
        self.last_usage = dict(usage)
        pt = usage.get("prompt_tokens")
        if isinstance(pt, int) and pt >= 0:
            self.last_prompt_tokens = pt
        ct = _extract_cached_tokens(usage)
        if ct is not None:
            self.last_cached_tokens = ct

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        raise NotImplementedError
        yield ""  # pragma: no cover

    async def prefill_cache(self, messages: List[Dict[str, Any]]) -> float:
        """Warm GPU KV/RadixCache for `messages` using a `max_tokens=1` prefill call."""
        return 0.0

    async def aclose(self) -> None:
        return None


class OpenAIStreamClient(BaseStreamClient):
    """Minimal zero-SDK async streaming client for any OpenAI-compatible VLM server.

    Works seamlessly with:
    - Local SGLang / vLLM serving Qwen3.5-9B (e.g. http://127.0.0.1:8000/v1)
    - Servers implementing streaming chat completions
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        timeout_s: float = 60.0,
        include_usage: bool = True,
    ) -> None:
        super().__init__()
        _ensure_loopback_no_proxy()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("FEIYING_API_KEY", "EMPTY")
        self.extra_body = dict(extra_body or {})
        self.timeout_s = timeout_s
        self.is_local_endpoint = _is_local_base_url(self.base_url)
        self._supports_stream_options = bool(include_usage)
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=10.0),
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
            self._client_loop = loop
        return self._client

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        self._reset_usage()
        url = self._endpoint()
        headers = self._headers()
        client = self._get_client()

        last_err: Optional[Exception] = None
        for attempt in range(4):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            }
            if self._supports_stream_options:
                payload["stream_options"] = {"include_usage": True}
            payload.update(self.extra_body)

            yielded_any = False
            try:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code in (400, 422) and self._supports_stream_options and attempt == 0:
                        # Some OpenAI-compatible gateways reject `stream_options`; fall back transparently.
                        await resp.aread()
                        self._supports_stream_options = False
                        continue
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        try:
                            obj = json.loads(data)
                        except Exception:
                            continue
                        if isinstance(obj.get("usage"), dict):
                            self._record_usage(obj["usage"])
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yielded_any = True
                            yield content
                return
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError, httpx.ReadTimeout) as e:
                last_err = e
                if yielded_any or attempt >= 2:
                    raise
                await asyncio.sleep(0.4 * (attempt + 1))
        if last_err is not None:
            raise last_err

    async def prefill_cache(self, messages: List[Dict[str, Any]]) -> float:
        """Warm GPU KV/RadixCache after a SASH sawtooth flush using `max_tokens=1`."""
        req_msgs = list(messages)
        if not req_msgs or req_msgs[-1].get("role") != "user":
            req_msgs.append({"role": "user", "content": "[PREFILL]"})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": req_msgs,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
        payload.update(self.extra_body)
        payload.pop("stream_options", None)
        t0 = time.perf_counter()
        client = self._get_client()
        resp = await client.post(self._endpoint(), headers=self._headers(), json=payload)
        resp.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            try:
                cur_loop = asyncio.get_running_loop()
            except RuntimeError:
                cur_loop = None
            if self._client_loop is cur_loop:
                await self._client.aclose()
        self._client = None
        self._client_loop = None


class SimulatedQwenStreamClient(BaseStreamClient):
    """Simulates a real Qwen3.5-9B token stream with configurable TTFT & tok/s.

    Allows deterministic local A/B profiling of:
    - Legacy Heavy-CoT + Turn-by-Turn vs Compact Line Protocol + Action Chunking
    - Prefix-cache speedup (SASH prefix hit = low TTFT vs cache miss = full prefill TTFT)
    - Async `prefill_cache()` warming after SASH sawtooth flush
    - Skydive-style mid-chunk freshness abort when an unexpected popup appears!
    """

    def __init__(
        self,
        policy_fn: Callable[[List[Dict[str, Any]], int], str],
        ttft_cached_ms: float = 110.0,
        ttft_uncached_ms: float = 650.0,
        tokens_per_sec: float = 120.0,
        simulate_prefix_cache: bool = True,
    ) -> None:
        super().__init__()
        self.policy_fn = policy_fn
        self.ttft_cached_ms = ttft_cached_ms
        self.ttft_uncached_ms = ttft_uncached_ms
        self.tokens_per_sec = tokens_per_sec
        self.simulate_prefix_cache = simulate_prefix_cache
        self.is_local_endpoint = True
        self._step = 0
        self._last_prefix_sig: Optional[List[str]] = None
        self._warm_prefix_sig: Optional[List[str]] = None
        self.prefill_calls: int = 0

    def _msg_sig(self, msg: Dict[str, Any]) -> str:
        return str(hash(repr(msg)))

    def _est_prompt_tokens(self, messages: List[Dict[str, Any]]) -> int:
        total = 0
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                total += max(4, len(c) // 4)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        total += 800
                    elif isinstance(part, dict):
                        total += max(4, len(str(part.get("text", ""))) // 4)
        return total

    async def prefill_cache(self, messages: List[Dict[str, Any]]) -> float:
        t0 = time.perf_counter()
        self.prefill_calls += 1
        await asyncio.sleep(0.005)
        self._warm_prefix_sig = [self._msg_sig(m) for m in messages]
        return (time.perf_counter() - t0) * 1000.0

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        self._reset_usage()
        self._step += 1
        sigs = [self._msg_sig(m) for m in messages]
        prefix_hit = False
        matched_msgs = 0
        if self.simulate_prefix_cache:
            for ref_sig in (self._last_prefix_sig, self._warm_prefix_sig):
                if ref_sig is not None:
                    n = len(ref_sig)
                    if len(sigs) >= n and sigs[:n] == ref_sig:
                        prefix_hit = True
                        matched_msgs = max(matched_msgs, n)
        self._last_prefix_sig = sigs

        prompt_toks = self._est_prompt_tokens(messages)
        cached_toks = self._est_prompt_tokens(messages[:matched_msgs]) if prefix_hit else 0
        self._record_usage(
            {
                "prompt_tokens": prompt_toks,
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            }
        )

        ttft_ms = self.ttft_cached_ms if prefix_hit else self.ttft_uncached_ms
        await asyncio.sleep(ttft_ms / 1000.0)

        full_text = self.policy_fn(messages, self._step)
        # Emit realistic ~3-4 char token chunks at `tokens_per_sec`
        chunk_size = 4
        tok_delay = 1.0 / max(1.0, self.tokens_per_sec)
        for i in range(0, len(full_text), chunk_size):
            yield full_text[i : i + chunk_size]
            await asyncio.sleep(tok_delay)

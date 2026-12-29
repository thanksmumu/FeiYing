"""Release regressions. These tests do not require Chrome or a model."""
import asyncio
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from live import stream_wave
from stream_cua.cdp_browser import ActionExecResult, CdpStreamBrowser, FrameSnapshot
from stream_cua.protocol import parse_line
from stream_cua.runner import StreamCuaRunner
from stream_cua.model_client import OpenAIStreamClient


class StubBrowser:
    def __init__(self):
        self.full = []
        self.actions = []

    async def observe(self, **kwargs):
        self.full.append(kwargs["force_full_dom"])
        return FrameSnapshot(b"", "", b"", 0, 0, "https://example.test")

    async def update_hud(self, *args, **kwargs):
        pass

    async def execute_directive(self, d):
        self.actions.append(d.raw)
        return ActionExecResult(True, d, "ok", 0.0)

    async def wait_change_gated(self, fp, **kwargs):
        return True, 0.0


class Model:
    def __init__(self, *lines):
        self.lines = iter(lines)

    async def stream_chat(self, messages, **kwargs):
        yield next(self.lines)


class TestRelease(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_click_aborts_remaining_chunk(self):
        browser = StubBrowser()
        bad = 'CLICK e4 "keyboard"'
        self.assertIsNone(parse_line(bad))
        result = await StreamCuaRunner(browser, Model(bad + "\nKEY Enter\n", 'DONE "retry"')).run("test")
        self.assertEqual(browser.actions, [])
        self.assertEqual(result.turns[0].stale_reason, "invalid_directive")

    async def test_rollover_restores_full_dom(self):
        browser = StubBrowser()
        await StreamCuaRunner(browser, Model("CLICK e1", "CLICK e2", "DONE"),
                              max_lower_turns=2).run("test")
        self.assertEqual(browser.full, [True, False, True])

    async def test_wait_wakes_before_timeout(self):
        browser = StubBrowser()
        queue = asyncio.Queue()

        class InterruptedModel:
            async def stream_chat(self, messages, **kwargs):
                if len(browser.full) == 1:
                    asyncio.get_running_loop().call_later(0.02, queue.put_nowait, "stop")
                    yield "WAIT 5000\nCLICK e1\n"
                else:
                    yield "DONE"

        run = StreamCuaRunner(browser, InterruptedModel()).run("test", interrupt_queue=queue)
        result = await asyncio.wait_for(run, timeout=1)
        self.assertTrue(result.turns[0].interrupted_by_user)
        self.assertEqual(browser.actions, [])

    async def test_visual_context_cleared_on_navigation(self):
        browser = CdpStreamBrowser()
        class Page:
            main_frame = object()
        browser.page = Page()
        browser._prev_obs_fp = b"old"
        browser._ref_map = {"e1": {}}
        browser._on_frame_navigated(browser.page.main_frame)
        self.assertIsNone(browser._prev_obs_fp)
        self.assertFalse(browser._ref_map)

    async def test_asr_audio_framing_and_dedup(self):
        events = asyncio.Queue()
        calls = []
        def answer(request):
            payload = json.loads(request.content)
            calls.append(request.url.path)
            if request.url.path == "/stream/init":
                return httpx.Response(200, json={"sid": "s"})
            self.assertEqual(payload["sid"], "s")
            if request.url.path == "/stream/chunk":
                self.assertEqual(base64.b64decode(payload["pcm_int16_b64"]), bytes(640))
            return httpx.Response(200, json={"text": "green"})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(640))
            client = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://asr.test")
            with patch("live.httpx.AsyncClient", return_value=client):
                await stream_wave(path, "http://asr.test", events, sash_v3=False)
        self.assertEqual(calls, ["/stream/init", "/stream/chunk", "/stream/finish"])
        self.assertEqual(events.qsize(), 1)
        self.assertEqual(events.get_nowait()[1], "green")

    async def test_server_events_and_cache_accounting(self):
        def answer(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertTrue(json.loads(request.content)["stream"])
            events = [{"choices":[{"delta":{"content": "DONE"}}]},
                      {"usage":{"prompt_tokens":42, "prompt_tokens_details":{"cached_tokens":12}}}]
            return httpx.Response(200, text="".join("data: "+json.dumps(e)+"\n\n" for e in events)
                                  + "data: [DONE]\n\n")
        client = OpenAIStreamClient("http://example.test/v1", "feiying", api_key="EMPTY")
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        client._client_loop = asyncio.get_running_loop()
        try:
            self.assertEqual([x async for x in client.stream_chat([])], ["DONE"])
            self.assertEqual((client.last_prompt_tokens, client.last_cached_tokens), (42, 12))
        finally:
            await client.aclose()

"""Regression tests for Web SASH V3. No network, VLM or browser."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import wave
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
from live import stream_wave
from stream_cua.cdp_browser import ActionExecResult, FrameSnapshot
from stream_cua.protocol import parse_line
from stream_cua.runner import StreamCuaRunner
from stream_cua.sash_v3 import WebSashV3


def images(messages):
    return [c["image_url"]["url"].split(",")[1] for m in messages
            if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image_url"]


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.mem = WebSashV3("SYS", "original goal", max_lower_turns=3)

    def turn(self, update=None, notes=None, **kw):
        obs = dict(url="https://example.test", image_b64=f"im{self.mem.total_steps+1}")
        msgs = self.mem.build_messages(obs["url"], obs["image_b64"], "DOM", pending_user_interrupt=update)
        self.assertLessEqual(len(images(msgs)), 3)
        self.assertEqual([m["role"] for m in msgs], ["system"] + ["user", "assistant"] * (len(msgs)//2-1) + ["user"])
        self.mem.record_turn(**obs, dom_digest="DOM", assistant_text="TYPE e99 fictitious",
                             exec_feedback="ok", had_think=False, user_interrupt=update,
                             notes=notes or [], **kw)
        return msgs

    def prefix(self):
        return str(self.mem.build_prefix_messages())

    def test_incomplete_notes_stay_out_of_long_term_memory(self):
        self.turn(notes=["FACT old=unsafe"], interrupted=True)
        self.turn(notes=["FACT new=stale"], abort="outdated screen")
        self.turn(notes=["FACT city=verified"])
        self.assertIn("city=verified", self.prefix())
        self.assertNotIn("old=unsafe", self.prefix())
        self.assertNotIn("new=stale", self.prefix())
        self.assertIn("STOPPED", self.prefix())

    def test_keyed_updates_across_windows(self):
        self.turn("also check shipping")
        self.turn("[SET cost] 25", ["TODO cost=estimate", "FACT destination=Paris"])
        self.assertIn("TODO cost=estimate", self.prefix())
        self.turn("[SET cost] 50\n[USER_INTERRUPT t=2.00s] [SET units] 10")
        p = self.prefix()
        for v in ("original goal", "also check shipping", "cost] 50", "units] 10", "destination=Paris"):
            self.assertIn(v, p)
        self.assertNotIn("cost] 25", p)
        self.assertNotIn("estimate", p)
        self.turn("[DROP units]")
        self.assertNotIn("units] 10", self.prefix())
        self.assertIn("[DROP units]", self.prefix())
        self.turn("[RESET] start elsewhere")
        self.assertNotIn("original goal", self.prefix())
        self.assertNotIn("Paris", self.prefix())
        self.assertIn("start elsewhere", self.prefix())
        self.assertEqual(list(self.mem._frames), [5])

    def test_action_feedback_and_progress_survive_notes(self):
        a = ActionExecResult(True, parse_line('TYPE e2 "new"'), "focus remained", 10)
        b = ActionExecResult(False, parse_line("CLICK e1"), "target missing", 10)
        c = ActionExecResult(False, parse_line("CLICK e6"), "guard", 0, stale_aborted=True)
        self.turn(notes=["TODO edit=revise"], results=[a])
        self.turn(notes=["BLOCKED edit=field absent"], results=[b], abort="execution_failed")
        self.turn(notes=["DONE review=verified"], results=[c])
        p = self.prefix()
        for v in ('SENT TYPE e2 "new" / focus remained', 'FAILED CLICK e1 / target missing',
                  "SKIPPED CLICK e6", "BLOCKED edit", "DONE review", "STOPPED execution_failed"):
            self.assertIn(v, p)
        self.assertNotIn("TODO edit", p)
        self.assertNotIn("fictitious", p)

    def test_draft_dedup_and_confirmed_speech(self):
        self.turn("[DRAFT voice] first", ["FACT price=wrong"])
        self.turn("[DRAFT voice] second")
        self.turn()
        self.assertNotIn("[DRAFT voice] first", self.prefix())
        self.assertIn("[DRAFT voice] second", self.prefix())
        self.turn("[SET voice] corrected")
        self.assertNotIn("wrong", self.prefix())
        self.assertNotIn("[DRAFT voice]", self.prefix())
        self.assertIn("[SET voice] corrected", self.prefix())

    def test_recall_bounded_and_prefix_stable(self):
        a = self.turn(notes=["FACT amount=20"])
        b = self.turn(update="add two")
        self.assertEqual(a, b[:len(a)])
        self.turn()
        self.assertNotIn("data:image", self.prefix())
        self.turn(recall=1)
        prefix = self.mem.build_prefix_messages()
        self.assertEqual(images(prefix), ["im1"])
        q = self.turn(notes=["a later note"])
        r = self.turn()
        self.assertEqual(q, r[:len(q)])
        self.assertEqual(images(r), ["im1", "im5", "im6"])
        self.assertEqual(images(self.turn()), ["im7"])
        for i in range(30):
            self.turn(notes=[f"observation {i}"])
        self.assertLessEqual(len(self.mem._frames), 8)
        self.turn(recall=1)
        self.assertIn("unavailable", self.prefix())
        self.assertNotIn("data:image", self.prefix())


class IntegrationTest(unittest.IsolatedAsyncioTestCase):
    def test_web_defaults_and_overrides(self):
        runner = StreamCuaRunner(None, None)
        self.assertTrue(runner.sash_v3)
        self.assertFalse(runner.enable_recovery)
        self.assertTrue(runner.fast_action_settle)
        self.assertEqual((runner.max_lower_turns, runner.max_tokens, runner.max_chunk_actions), (6, 192, 3))
        self.assertTrue(runner.enable_streaming_dispatch)
        self.assertTrue(runner.enable_cycle_detection)
        legacy = StreamCuaRunner(None, None, sash_v3=False, fast_action_settle=False,
                                 max_tokens=1024, legacy_naive_evict_images=True)
        self.assertFalse(legacy.sash_v3)
        self.assertFalse(legacy.fast_action_settle)
        self.assertEqual(legacy.max_tokens, 1024)

    async def test_real_runner_uses_only_dispatched_receipts(self):
        q = asyncio.Queue()
        requests, clicks = [], []
        class Browser:
            async def observe(self, **kwargs):
                return FrameSnapshot(b"", f"im{len(requests)+1}", b"", 0, 0, "https://example.test")

            async def execute_directive(self, d):
                clicks.append(d.raw)
                if len(clicks) == 1:
                    q.put_nowait("[SET name] Mary")
                return ActionExecResult(True, d, "ok", 0)

            async def update_hud(self, *args, **kwargs):
                pass

            async def wait_change_gated(self, fp, **kwargs):
                return True, 0

        class Model:
            async def stream_chat(self, messages, **kwargs):
                requests.append(messages)
                yield ("CLICK e1\nCLICK e99\n", "NOTE: TODO name=text\nCLICK e2",
                       "NOTE: RECALL 2", 'DONE "stopped"')[len(requests)-1]

        runner = StreamCuaRunner(Browser(), Model(), max_steps=4, max_lower_turns=3)
        result = await runner.run("original", interrupt_queue=q)
        self.assertEqual(clicks, ["CLICK e1", "CLICK e2"])
        self.assertEqual(result.total_actions, 2)
        self.assertTrue(result.turns[0].interrupted_by_user)
        self.assertEqual(images(requests[3]), ["im2", "im4"])
        self.assertIn("SENT CLICK e1", str(requests[3]))
        self.assertIn("SENT CLICK e2", str(requests[3]))
        self.assertIn("Mary", str(requests[3]))
        self.assertNotIn("CLICK e99", str(requests[3]))
        self.assertNotIn("INVALID_OR_INCOMPLETE", str(requests[3]))

    async def test_draft_final_even_when_words_unchanged(self):
        def response(request):
            if request.url.path.endswith("init"):
                return httpx.Response(200, json={"sid": "test"})
            return httpx.Response(200, json={"text": "same"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(320))
            client = httpx.AsyncClient(transport=httpx.MockTransport(response), base_url="http://asr.test")
            q = asyncio.Queue()
            with patch("live.httpx.AsyncClient", return_value=client):
                await stream_wave(path, "http://asr.test", q)
            self.assertEqual([q.get_nowait()[1] for _ in range(2)], ["[DRAFT speech] same", "[SET speech] same"])

    async def test_empty_final_drops_draft(self):
        def response(request):
            if request.url.path.endswith("init"):
                return httpx.Response(200, json={"sid": "test"})
            text = "" if request.url.path.endswith("finish") else "pending"
            return httpx.Response(200, json={"text": text})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(320))
            client = httpx.AsyncClient(transport=httpx.MockTransport(response), base_url="http://asr.test")
            q = asyncio.Queue()
            with patch("live.httpx.AsyncClient", return_value=client):
                await stream_wave(path, "http://asr.test", q)
            self.assertEqual([q.get_nowait()[1] for _ in range(2)],
                             ["[DRAFT speech] pending", "[DROP speech]"])
            self.assertTrue(q.empty())

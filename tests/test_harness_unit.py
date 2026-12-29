"""Unit tests for protocol parser, strictly-alternating SASH, cycle detection and client prefill."""

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stream_cua.model_client import SimulatedQwenStreamClient, _extract_cached_tokens, _is_local_base_url
from stream_cua.protocol import IncrementalLineParser, format_obs_header, parse_line
from stream_cua.runner import detect_action_cycle
from stream_cua.sash_memory import GOAL_ACK_TEXT, UPPER_ACK_TEXT, SashMemoryManager


class TestProtocol(unittest.TestCase):
    def test_incremental_streaming(self):
        p = IncrementalLineParser()
        out = []
        stream = 'NOTE: Price is $149\nCLICK e3\nTYPE "wireless mouse"\nSELECT e7 "Low to High"\nKEY Enter\nBACK\nDONE "ok"'
        for ch in stream:
            out.extend(p.feed(ch))
        out.extend(p.flush())
        self.assertEqual([d.kind for d in out], ["NOTE", "CLICK", "TYPE", "SELECT", "KEY", "BACK", "DONE"])
        self.assertEqual(out[0].text, "Price is $149")
        self.assertEqual(out[1].ref, "e3")
        self.assertEqual(out[2].text, "wireless mouse")
        self.assertEqual(out[3].ref, "e7")
        self.assertEqual(out[3].text, "Low to High")
        self.assertEqual(out[4].text, "Enter")
        self.assertEqual(out[6].text, "ok")

    def test_coord_and_ref_click_and_obs_header(self):
        d1 = parse_line("CLICK 640 360")
        self.assertIsNotNone(d1)
        self.assertEqual(d1.coords, (640, 360))
        d2 = parse_line('TYPE e12 "hello world"')
        self.assertIsNotNone(d2)
        self.assertEqual(d2.ref, "e12")
        self.assertEqual(d2.text, "hello world")
        d3 = parse_line('TYPE [e4] "keyboard"')
        self.assertIsNotNone(d3)
        self.assertEqual(d3.ref, "e4")
        self.assertEqual(d3.text, "keyboard")
        hdr = format_obs_header(3, "http://shop.test", t_rel_s=1.25, loading=True, visual_diff=0.18, has_modal=True, dom_mode="delta")
        self.assertEqual(hdr, "[Step 3 | t=1.25s | http://shop.test | loading=true | diff=0.18 | modal=true | dom=delta]")


class TestSashMemory(unittest.TestCase):
    def _assert_strict_alternation(self, msgs):
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[-1]["role"], "user")
        for idx, m in enumerate(msgs[1:], start=1):
            expected = "user" if idx % 2 == 1 else "assistant"
            self.assertEqual(m["role"], expected, f"role violation at idx={idx}: {[x['role'] for x in msgs]}")

    def test_sawtooth_preserves_pinned_prefix_alternation_and_notes(self):
        mem = SashMemoryManager(
            system_prompt="SYS",
            task_goal="Compare A and B",
            max_lower_turns=4,
            naive_compare_window=4,
        )
        for i in range(1, 9):
            msgs = mem.build_messages(
                f"http://site/{i}",
                "b64img",
                f"dom {i}",
                extra_notice=("Transient notice" if i == 2 else None),
                pending_user_interrupt=("Switch to 512G" if i == 6 else None),
                pending_user_interrupt_t_s=(2.40 if i == 6 else None),
            )
            self._assert_strict_alternation(msgs)
            # Msg 0 (system) and Msg 1-2 (pinned goal + ACK) are IMMUTABLE even after sawtooth flush!
            self.assertEqual(msgs[0]["content"], "SYS")
            self.assertEqual(msgs[1]["content"], "Task: Compare A and B")
            self.assertEqual(msgs[2]["content"], GOAL_ACK_TEXT)
            if i == 2:
                self.assertIn("[PrevExec] ok", msgs[-1]["content"][0]["text"])
            if i == 5:
                # Immediately after sawtooth flush at step 4 -> Upper Sash in msgs[3] + ACK in msgs[4]!
                self.assertIn("Alpha is $420", msgs[3]["content"])
                self.assertEqual(msgs[4]["content"], UPPER_ACK_TEXT)
            if i == 6:
                self.assertIn("[USER_INTERRUPT t=2.40s] Switch to 512G", msgs[-1]["content"][0]["text"])
            notes = ["Alpha is $420"] if i == 1 else []
            mem.record_turn(
                url=f"http://site/{i}",
                image_b64="b64img",
                dom_digest=f"dom {i}",
                assistant_text="SCROLL down 500",
                exec_feedback="ok",
                notes=notes,
                had_think=False,
                user_interrupt=("Switch to 512G" if i == 6 else None),
                user_interrupt_t_s=(2.40 if i == 6 else None),
            )
        # SASH preserves prefix on turns 2,3,4 (including turn 3 right after turn 2's extra_notice!),
        # flushes after 4 -> rebuild on 5, then hits on 6,7,8 -> 6/7 = 85.7%!
        self.assertGreater(mem.metrics.sash_prefix_hit_rate, 0.80)
        self.assertEqual(mem.metrics.sawtooth_flushes, 2)
        # Active goal override promoted cleanly on second sawtooth flush (step 8)
        prefix = mem.build_prefix_messages()
        self.assertIn("Switch to 512G", prefix[1]["content"])
        self.assertEqual(prefix[-1]["role"], "assistant")


class TestCycleAndClientUpgrades(unittest.TestCase):
    def test_detect_action_cycle(self):
        self.assertEqual(detect_action_cycle(["click e1", "click e2"]), 0)
        self.assertEqual(detect_action_cycle(["click e1", "click e1"]), 1)
        # Legitimate scrolling while viewport moves should NOT false-alarm
        self.assertEqual(detect_action_cycle(["scroll down 500", "scroll down 500"], [0.25, 0.22]), 0)
        # Stuck scrolling at bottom of page (tiny diff) SHOULD alarm
        self.assertEqual(detect_action_cycle(["scroll down 500", "scroll down 500"], [0.22, 0.004]), 1)
        # 2-step & 3-step oscillation cycles
        self.assertEqual(detect_action_cycle(["click e1", "click e2", "click e1", "click e2"]), 2)
        self.assertEqual(
            detect_action_cycle(["click e1", "click e2", "click e3", "click e1", "click e2", "click e3"]),
            3,
        )

    def test_client_helpers_and_rollover_prefill(self):
        self.assertTrue(_is_local_base_url("http://127.0.0.1:8000/v1"))
        self.assertTrue(_is_local_base_url("http://192.168.0.1:8000/v1"))
        self.assertFalse(_is_local_base_url("https://api.openai.com/v1"))
        self.assertEqual(_extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 512}}), 512)
        self.assertEqual(_extract_cached_tokens({"prompt_cache_hit_tokens": 1024}), 1024)

        async def _check_prefill():
            client = SimulatedQwenStreamClient(
                policy_fn=lambda _msgs, _step: 'DONE "ok"',
                ttft_cached_ms=5.0,
                ttft_uncached_ms=50.0,
                tokens_per_sec=1000.0,
            )
            prefix = [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Task: test"},
                {"role": "assistant", "content": GOAL_ACK_TEXT},
            ]
            pf_ms = await client.prefill_cache(prefix)
            self.assertGreater(pf_ms, 0.0)
            self.assertEqual(client.prefill_calls, 1)
            full_msgs = prefix + [{"role": "user", "content": "[Step 5] new obs"}]
            chunks = []
            async for ch in client.stream_chat(full_msgs):
                chunks.append(ch)
            self.assertEqual("".join(chunks), 'DONE "ok"')
            # Prefill warmed the prefix so cached_tokens > 0 even on a fresh sawtooth turn!
            self.assertIsNotNone(client.last_cached_tokens)
            self.assertGreater(client.last_cached_tokens, 0)

        asyncio.run(_check_prefill())


if __name__ == "__main__":
    unittest.main()

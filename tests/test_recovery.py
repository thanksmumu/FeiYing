"""Web recovery regressions. No model, network or browser installation required."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stream_cua.cdp_browser import ActionExecResult, FrameSnapshot
from stream_cua.runner import StreamCuaRunner


class Browser:
    coord_space = 'norm1000'

    def __init__(self, progress=None):
        self.calls = []
        self.actions = []
        self.progress = progress

    async def observe(self, **kw):
        step = len(self.calls) + 1
        self.calls.append(kw)
        frame = FrameSnapshot(b"png", "cG5n", b"12345", 0, step, "https://example.test")
        frame.dom_summary = "Title: Page | Scroll: 0/0px"
        frame.dom_mode = "full" if kw['force_full_dom'] else "delta"
        if self.progress:
            self.progress(frame, step)
        return frame

    async def check_freshness(self, **_):
        return True, ""

    async def update_hud(self, *args, **kwargs):
        pass

    async def execute_directive(self, d):
        self.actions.append(d.raw)
        return ActionExecResult(True, d, "sent", 1)

    async def wait_change_gated(self, *args, **kwargs):
        return True, 0


class Model:
    def __init__(self, replies, hook=None):
        self.prompts = []
        self.replies = replies
        self.hook = hook

    async def stream_chat(self, messages, **_):
        index = len(self.prompts)
        self.prompts.append(messages)
        for line in self.replies[index].splitlines(True):
            yield line
            if self.hook:
                self.hook(index, line)


def agent(browser, model, **options):
    return StreamCuaRunner(browser, model, max_steps=len(model.replies), max_lower_turns=3,
                           enable_recovery=True, **options)


class TestRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_default_and_first_action_remain_streamed(self):
        for enabled in (False, True):
            browser = Browser()
            def hook(i, line):
                if i == 0 and line == "CLICK e1\n":
                    self.assertEqual(browser.actions, ["CLICK e1"])
            model = Model(["CLICK e1\n"] * 3, hook)
            kw = dict(enable_recovery=True) if enabled else {}
            result = await StreamCuaRunner(browser, model, max_steps=3, **kw).run("goal")
            self.assertEqual(browser.actions, ["CLICK e1"] * (2 if enabled else 3))
            self.assertEqual(result.total_actions, len(browser.actions))
            self.assertEqual(result.cycles_detected, 1)
            if not enabled:
                self.assertFalse(any(t.recovery for t in result.turns))
                self.assertIn("LOOP_DETECTED", str(model.prompts[-1]))

    async def test_exact_batch_wait_and_corrected_suffix(self):
        for sash in (True, False):
            for streaming in (True, False):
                browser = Browser()
                old = 'CLICK e1\nTYPE e1 "Ab"\nKEY Enter'
                new = 'CLICK e1\nTYPE e1 "ab"\nKEY Enter'
                model = Model([old, old, 'NOTE: invented progress\n'+old,
                               'WAIT 80', new, 'DONE "verified"'])
                with tempfile.TemporaryDirectory() as tmp:
                    dest = Path(tmp) / 'trace.jsonl'
                    run = agent(browser, model, sash_v3=sash, enable_streaming_dispatch=streaming,
                                record_stream_path=str(dest), enable_freshness_guard=False)
                    result = await run.run("goal")
                    trace = [json.loads(l) for l in dest.read_text().splitlines()]
                self.assertTrue(result.success)
                self.assertTrue(trace[2]['recovery']['blocked'])
                self.assertFalse(trace[2]['actions_ok'])
                self.assertEqual(trace[2]['recovery']['proposed'], old.splitlines())
                self.assertEqual(result.turns[2].actions_executed, 0)
                self.assertNotIn("invented progress", str(model.prompts[3]))
                self.assertTrue(browser.calls[2]['force_legacy_screenshot'])
                self.assertTrue(browser.calls[2]['force_full_dom'])
                self.assertIn("RECOVERY", str(model.prompts[2][-1]))
                self.assertNotIn("RECOVERY", str(model.prompts[5][-1]))
                self.assertEqual(browser.actions, old.splitlines()*2+['WAIT 80']+new.splitlines())

    async def test_cycle_and_chunk_limit(self):
        for cycle in (["CLICK e1","CLICK e2"],["CLICK e1","CLICK e2","CLICK e3"]):
            browser = Browser()
            model = Model(cycle*2 + ["CLICK e1\nCLICK e4", "CLICK e3"])
            result = await agent(browser, model, max_chunk_actions=1).run("goal")
            self.assertEqual(result.turns[-2].recovery['period'], len(cycle))
            self.assertTrue(result.turns[-2].recovery['blocked'])
            self.assertEqual(browser.actions, cycle*2+["CLICK e3"])

    async def test_progress_and_interleaved_wait(self):
        for attr, value in (('url', 'https://other.test'), ('has_modal', True), ('loading', True),
                            ('dom_summary','Title: Page | Scroll: 1/99px'),
                            ('dom_refs',[{'ref':'e1','label':'next'}]),('fingerprint',b'99999')):
            def progress(frame, i):
                if i > 2:
                    setattr(frame, attr, value)
            browser = Browser(progress)
            model = Model(["CLICK e1"]*3)
            result = await agent(browser, model).run("goal")
            self.assertFalse(result.turns[2].recovery['triggered'])
            self.assertEqual(len(browser.actions), 3)
        browser = Browser()
        model = Model(["CLICK e1","WAIT 50","CLICK e1","CLICK e1"])
        result = await agent(browser, model).run("goal")
        self.assertTrue(result.turns[-1].recovery['blocked'])
        self.assertEqual(browser.actions, ["CLICK e1","WAIT 50","CLICK e1"])

    async def test_preempt_changed_batch_before_dispatch(self):
        queue = asyncio.Queue()
        browser = Browser()
        def hook(i, line):
            if i == 2 and line == 'CLICK e2\n':
                self.assertEqual(browser.actions, ['CLICK e1']*2)
                queue.put_nowait('retry now')
        model = Model(['CLICK e1', 'CLICK e1', 'CLICK e2\nKEY Enter\n', 'CLICK e1'], hook)
        result = await agent(browser, model, sash_v3=True).run('goal', interrupt_queue=queue)
        self.assertTrue(result.turns[2].interrupted_by_user)
        self.assertFalse(result.turns[3].recovery['triggered'])
        self.assertIn("retry now", str(model.prompts[3]))
        self.assertEqual(browser.actions, ['CLICK e1']*3)
        self.assertEqual(result.user_interrupts_handled, 1)

    async def test_stale_batch_after_full_generation(self):
        browser = Browser()
        async def stale(**_):
            return False, "new dialog"
        browser.check_freshness = stale
        model = Model(['CLICK e1','CLICK e1','CLICK e2'])
        result = await agent(browser, model).run('goal')
        self.assertTrue(result.turns[2].stale_aborted)
        self.assertEqual(browser.actions, ['CLICK e1']*2)

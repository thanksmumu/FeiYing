"""Deterministic interrupt races without network, models or a browser."""

import asyncio
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stream_cua.stream_control import InterruptibleStream, StreamInterrupted


class TestStreamControl(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.queue = asyncio.Queue()
        self.tasks = asyncio.all_tasks() - {asyncio.current_task()}

    async def asyncTearDown(self):
        self.assertFalse(asyncio.all_tasks() - self.tasks - {asyncio.current_task()})

    async def test_normal_completion_and_early_break_close_generator(self):
        closed = []

        async def tokens():
            try:
                yield "one"
                yield "two"
            finally:
                closed.append(True)

        for queue in (self.queue, None):
            async with InterruptibleStream(tokens(), queue) as stream:
                self.assertEqual([s async for s in stream], ["one", "two"])
            async with InterruptibleStream(tokens(), queue) as stream:
                async for _ in stream:
                    break
        self.assertEqual(len(closed), 4)

    async def test_interrupt_before_first_token_and_on_eof(self):
        async def tokens(at_end):
            self.queue.put_nowait(None)
            if not at_end:
                yield "stale"

        for at_end in (True, False):
            with self.assertRaises(StreamInterrupted) as caught:
                async with InterruptibleStream(tokens(at_end), self.queue) as stream:
                    async for tok in stream:
                        self.fail(tok)
            self.assertIsNone(caught.exception.item)

    async def test_cancel_blocked_generation(self):
        closed = asyncio.Event()

        async def tokens():
            try:
                yield "CLICK e"
                self.queue.put_nowait("change")
                await asyncio.Event().wait()
            finally:
                closed.set()

        with self.assertRaises(StreamInterrupted) as caught:
            async with InterruptibleStream(tokens(), self.queue) as stream:
                self.assertEqual(await stream.__anext__(), "CLICK e")
                await asyncio.wait_for(stream.__anext__(), 1)
        self.assertEqual(caught.exception.item, "change")
        self.assertTrue(closed.is_set())

    async def test_dispatch_interrupt_preserves_followup(self):
        async def tokens():
            yield "a\nb"
            self.fail("resumed an interrupted model")

        for suspend in (False, True):
            with self.assertRaises(StreamInterrupted) as caught:
                async with InterruptibleStream(tokens(), self.queue) as stream:
                    async for _ in stream:
                        self.queue.put_nowait("one")
                        self.queue.put_nowait("two")
                        if suspend:
                            await asyncio.sleep(0)
                        stream.poll()
                        self.fail("executed a stale action")
            self.assertEqual(caught.exception.item, "one")
            self.assertEqual(self.queue.get_nowait(), "two")
            self.queue.task_done()
            await asyncio.wait_for(self.queue.join(), 1)

    async def test_action_error_preserves_pending_events_in_order(self):
        queue = asyncio.Queue(maxsize=2)

        async def tokens():
            yield "one"

        with self.assertRaisesRegex(ValueError, "action failed"):
            async with InterruptibleStream(tokens(), queue) as stream:
                async for _ in stream:
                    queue.put_nowait("first")
                    queue.put_nowait("second")
                    await asyncio.sleep(0)
                    raise ValueError("action failed")
        self.assertEqual([queue.get_nowait(), queue.get_nowait()], ["first", "second"])

    async def test_break_during_interrupt_still_reports_payload(self):
        async def tokens():
            yield "one"

        with self.assertRaises(StreamInterrupted) as caught:
            async with InterruptibleStream(tokens(), self.queue) as stream:
                async for _ in stream:
                    self.queue.put_nowait("update")
                    break
        self.assertEqual(caught.exception.item, "update")

    async def test_cancel_consumer_reclaims_tasks(self):
        started, closed = asyncio.Event(), asyncio.Event()

        async def tokens():
            try:
                started.set()
                await asyncio.Event().wait()
                yield "stale"
            finally:
                closed.set()

        async def consume():
            async with InterruptibleStream(tokens(), self.queue) as stream:
                return await stream.__anext__()

        task = asyncio.create_task(consume())
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_close_failure_does_not_hide_interruption(self):
        async def tokens():
            try:
                yield "one"
            finally:
                raise OSError("remote connection closed")

        with self.assertRaises(StreamInterrupted) as caught:
            async with InterruptibleStream(tokens(), self.queue) as stream:
                async for _ in stream:
                    self.queue.put_nowait("cancel")
                    stream.poll()
        self.assertEqual(caught.exception.item, "cancel")

    async def test_model_error_is_propagated(self):
        async def tokens():
            yield "first"
            raise ValueError("broken stream")

        with self.assertRaisesRegex(ValueError, "broken stream"):
            async with InterruptibleStream(tokens(), self.queue) as stream:
                async for _ in stream:
                    pass


class TestWebRunner(unittest.IsolatedAsyncioTestCase):
    async def test_no_stale_action_or_parser_tail_on_interrupt(self):
        from stream_cua.cdp_browser import ActionExecResult, FrameSnapshot
        from stream_cua.runner import StreamCuaRunner

        class Browser:
            async def observe(self, **kwargs):
                return FrameSnapshot(b"", "", b"", 0, 0, "https://example.org")

            async def update_hud(self, *args, **kwargs):
                pass

            async def execute_directive(self, d):
                clicks.append(d.ref)
                queue.put_nowait((time.perf_counter(), "first update"))
                await asyncio.sleep(0)
                queue.put_nowait("second update")
                return ActionExecResult(True, d, "ok", 0)

        class Model:
            async def stream_chat(self, messages, **kwargs):
                inputs.append(str(messages))
                if len(inputs) == 1:
                    yield "CLICK e1\nCLICK e2\nCLICK e3"
                else:
                    yield "DONE updated"

        for streaming in (True, False):
            queue = asyncio.Queue()
            clicks, inputs = [], []
            runner = StreamCuaRunner(Browser(), Model(), max_steps=2,
                                     enable_streaming_dispatch=streaming)
            result = await runner.run("original", interrupt_queue=queue)
            self.assertEqual(result.final_answer, "updated")
            self.assertEqual(result.user_interrupts_handled, 2)
            self.assertTrue(result.turns[0].interrupted_by_user)
            self.assertEqual(clicks, ["e1"])
            self.assertIn("first update", inputs[-1])
            self.assertIn("second update", inputs[-1])
            self.assertNotIn("CLICK e3", inputs[-1])


if __name__ == "__main__":
    unittest.main()

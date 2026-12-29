"""Browser smoke test with a scripted interruption. No model or network required."""

import argparse
import asyncio
from pathlib import Path
import time

from stream_cua.cdp_browser import CdpStreamBrowser
from stream_cua.model_client import BaseStreamClient
from stream_cua.runner import StreamCuaRunner

URL = "https://chart.example.test/"
TASK = "Change the bars to blue and save the figure."
CHANGE = "Actually, make the bars green and save."


async def install_chart(browser):
    """Serve a single local fixture under an in-memory URL."""
    async def serve(route):
        if route.request.url == URL:
            await route.fulfill(path=Path(__file__).with_name("chart.html"), content_type="text/html")
        else:
            await route.abort()
    await browser.page.route("**/*", serve)


class ScriptedStream(BaseStreamClient):
    def __init__(self, queue, check_recall=False):
        super().__init__()
        self.queue = queue
        self.check_recall = check_recall
        self.turn = 0

    async def stream_chat(self, messages, **kwargs):
        self.turn += 1
        if self.turn == 1:
            # e1 = Blue. Interrupt between an executed click and an unfinished save.
            yield "CLICK e1\nCLICK e"
            self.queue.put_nowait((time.perf_counter(), CHANGE))
            yield "3\n"
        elif self.turn == 2:
            if CHANGE not in messages[-1]["content"][0]["text"]:
                raise AssertionError("User update did not reach the next observation")
            if self.check_recall:
                self.target = messages[-1]["content"][-1]["image_url"]["url"]
            yield "NOTE: Save green.\nCLICK e2\n"
            yield "CLICK e3\n"
        elif self.check_recall and self.turn == 3:
            if not all(f"SENT CLICK e{n}" in str(messages) for n in (1, 2, 3)):
                raise AssertionError("Missing action history")
            yield "NOTE: RECALL 2"
        else:
            if self.check_recall:
                frames = [c["image_url"]["url"] for m in messages if isinstance(m["content"], list)
                          for c in m["content"] if c["type"] == "image_url"]
                if len(frames) != 2 or frames[0] != self.target:
                    raise AssertionError("Expected the historical frame and live frame")
            yield 'DONE "Saved Green"'


async def smoke(headed=False, record=None, check_recall=False):
    queue = asyncio.Queue()
    browser = CdpStreamBrowser(width=1024, height=576, jpeg_quality=68, headless=not headed)
    try:
        await browser.start()
        await install_chart(browser)
        runner = StreamCuaRunner(browser, ScriptedStream(queue, check_recall),
                                 max_steps=4 if check_recall else 3, max_lower_turns=2 if check_recall else 6,
                                 record_stream_path=record)
        result = await asyncio.wait_for(runner.run(TASK, URL, queue), timeout=20)
        actions = await browser.page.evaluate("window.actions")
        print("Browser events:", actions)
        if actions != ["Blue", "Green", "Saved Green"] or result.user_interrupts_handled != 1:
            raise AssertionError("An action leaked or the correction was lost")
        if not result.success or await browser.page.locator("output").inner_text() != "Saved Green":
            raise AssertionError("Incorrect final UI state")
        print("PASS | scripted text interrupt | local Chromium | no VLM or ASR")
    finally:
        await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-recall", action="store_true", help="check rollover, history and screen recall")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--record", help="save the browser trace to a new JSONL file and record its frames")
    args = parser.parse_args()
    asyncio.run(smoke(args.headed, args.record, args.check_recall))

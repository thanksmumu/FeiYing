"""Run FeiYing with a real VLM. The default site is a local, isolated chart."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
from pathlib import Path
import time
import wave
from urllib.parse import urlsplit

import httpx

from chart import TASK, URL, install_chart
from stream_cua.cdp_browser import CdpStreamBrowser
from stream_cua.model_client import OpenAIStreamClient
from stream_cua.protocol_grammar import STREAM_CUA_EBNF, WEB_V3_EBNF
from stream_cua.runner import StreamCuaRunner


async def stream_wave(path, base_url, queue, *, sash_v3=True):
    """Replay one user utterance as PCM chunks. Emit only changed ASR hypotheses."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30, trust_env=False) as client:
            async def post(method, **kwargs):
                response = await client.post("/stream/" + method, json=kwargs)
                response.raise_for_status()
                return response.json()

            sid = (await post("init"))["sid"]
            previous = ""
            start = time.perf_counter()
            samples = 0

            def publish(reply, final=False):
                nonlocal previous
                text = reply["text"].strip()
                if final and sash_v3 and not text and previous:
                    queue.put_nowait((time.perf_counter(), "[DROP speech]"))
                elif text and (text != previous or (final and sash_v3)):
                    previous = text
                    if sash_v3:
                        text = ("[SET speech] " if final else "[DRAFT speech] ") + text
                    queue.put_nowait((time.perf_counter(), text))

            try:
                while pcm := audio.readframes(8000):
                    samples += len(pcm) // 2
                    await asyncio.sleep(max(0, start + samples / 16000 - time.perf_counter()))
                    publish(await post("chunk", sid=sid, sample_rate=16000,
                                       pcm_int16_b64=base64.b64encode(pcm).decode("ascii")))
            except BaseException:
                with contextlib.suppress(httpx.HTTPError):
                    await post("finish", sid=sid)
                raise
            publish(await post("finish", sid=sid), final=True)


async def run(args):
    queue = asyncio.Queue()
    extra = {} if args.generic else {"chat_template_kwargs": {"enable_thinking": False}}
    if args.ebnf:
        extra["ebnf"] = WEB_V3_EBNF if args.sash_v3 else STREAM_CUA_EBNF
    client = OpenAIStreamClient(args.base_url, args.model, extra_body=extra)
    browser = CdpStreamBrowser(width=1024, height=576, jpeg_quality=68, headless=not args.headed,
                               include_dom=not args.pixels, enable_hud=args.hud)
    runner = StreamCuaRunner(browser, client, max_steps=args.max_steps, record_stream_path=args.record,
                             sash_v3=args.sash_v3, enable_recovery=args.recovery)
    tasks = []
    try:
        await browser.start()
        if not args.url:
            await install_chart(browser)
        await browser.goto(args.url or URL)
        if args.wav:
            tasks.append(asyncio.create_task(stream_wave(args.wav, args.asr_url, queue, sash_v3=args.sash_v3)))
        agent = asyncio.create_task(runner.run(args.task or TASK, interrupt_queue=queue))
        tasks.append(agent)
        if args.wav:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if tasks[0] in done:
                tasks[0].result()
        result = await agent
        if args.wav and not tasks[0].done():
            print("Warning: model stopped before the WAV stream finished.")
        print(json.dumps({"memory": "web-v3" if runner.sash_v3 else "baseline",
                          "recovery_enabled": runner.enable_recovery,
                          "done_emitted": result.success, "answer": result.final_answer,
                          "calls": result.total_model_calls, "actions": result.total_actions,
                          "rechecks": sum(bool(t.recovery.get("triggered")) for t in result.turns),
                          "withheld": sum(bool(t.recovery.get("blocked")) for t in result.turns),
                          "updates": result.user_interrupts_handled, "elapsed_ms": round(result.total_wall_ms)},
                         ensure_ascii=False))
        if not args.url:
            print("Chart UI events:", await browser.page.evaluate("window.actions"))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.aclose()
        await browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="feiying")
    p.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    p.add_argument("--generic", action="store_true", help="omit Qwen chat_template_kwargs")
    p.add_argument("--ebnf", action="store_true", help="request XGrammar support from the server")
    p.add_argument("--sash-v3", action=argparse.BooleanOptionalAction, default=True,
                   help="Web SASH V3 is on by default. Use --no-sash-v3 for baseline memory.")
    p.add_argument("--recovery", action="store_true", help="opt in to experimental cycle recovery (default off)")
    p.add_argument("--max-steps", type=int, default=16)
    p.add_argument("--url", help="optional trusted HTTP(S) test page")
    p.add_argument("--task", help="goal, required with --url")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--hud", action="store_true", help="overlay action text on the page")
    p.add_argument("--pixels", action="store_true", help="disable DOM references and ref actions")
    p.add_argument("--record", help="new JSONL path for a sensitive trace and sibling frames")
    p.add_argument("--wav", type=Path, help="single correction, 16 kHz mono PCM16 WAV")
    p.add_argument("--asr-url", default="http://127.0.0.1:8001")
    args = p.parse_args()
    if args.url and (urlsplit(args.url).scheme not in {"http", "https"} or not args.task):
        p.error("Use an HTTP(S) test URL together with --task")
    if args.max_steps < 1:
        p.error("--max-steps must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

"""Exercise the live CLI with local SSE and ASR fixtures, without model downloads."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def check():
    events = []
    errors = []
    initial = threading.Event()
    draft = threading.Event()

    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_POST(self):
            try:
                self.respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except Exception as exc:
                errors.append(repr(exc))
                self.send_error(500)

        def respond(self, req):
            if self.path == "/stream/init":
                self.reply({"sid": "fixture"})
                return
            if self.path in ("/stream/chunk", "/stream/finish"):
                # Coordinate with the other HTTP worker so both phases are tested.
                ready = initial if self.path.endswith("chunk") else draft
                if not ready.wait(8):
                    raise RuntimeError("Model request did not arrive before transcription")
                self.reply({"text": "Use green instead, then save."})
                return
            if self.path != "/v1/chat/completions" or req["model"] != "feiying":
                raise ValueError("Unexpected model or endpoint")
            if req["chat_template_kwargs"] != {"enable_thinking": False}:
                raise ValueError("Unexpected template configuration")
            if not req["stream"]:
                if req["max_tokens"] != 1 or "[SET speech]" not in str(req["messages"]):
                    raise ValueError("Invalid prefill request")
                events.append("prefill")
                self.reply({"choices": []})
                return
            if req["max_tokens"] != 192:
                raise ValueError("Unexpected Web token limit")
            current = req["messages"][-1]["content"]
            if not current[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,"):
                raise ValueError("Missing screenshot")
            text = current[0]["text"]
            if "[SET speech]" in text:
                events.append("final")
                reply = "CLICK e2\nCLICK e3\n"
            elif "[DRAFT speech]" in text:
                events.append("draft")
                reply = "WAIT 5000\n"
            elif "final" in events:
                events.append("done")
                reply = 'DONE "Saved Green"'
            else:
                events.append("initial")
                reply = "CLICK e1\nWAIT 5000\nCLICK e3\n"
            content = json.dumps({"choices": [{"delta": {"content": reply}}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(("data: " + content + "\n\ndata: [DONE]\n\n").encode())
            if reply.startswith("CLICK e1"):
                initial.set()
            elif reply.startswith("WAIT"):
                draft.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Local) as server, tempfile.TemporaryDirectory() as tmp:
        url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            audio = Path(tmp) / "sample.wav"
            with wave.open(str(audio), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(32000))
            output = subprocess.check_output(
                [sys.executable, "-B", "examples/live.py", "--base-url", url + "/v1",
                 "--asr-url", url, "--wav", str(audio)],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, FEIYING_API_KEY="EMPTY"), text=True, timeout=25,
            )
            expected = ["initial", "draft", "final", "done"]
            summary = json.loads(next(line for line in output.splitlines() if line.startswith("{")))
            if (errors or [x for x in events if x != "prefill"] != expected
                    or "prefill" not in events or summary["memory"] != "web-v3"
                    or summary["recovery_enabled"] or summary["updates"] != 2
                    or "['Blue', 'Green', 'Saved Green']" not in output):
                raise RuntimeError(f"Check failed: {output} {events} {errors}")
            print("PASS | local Chromium with mock SSE and ASR |", events)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    check()

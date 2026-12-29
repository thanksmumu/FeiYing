"""Optional Qwen3-ASR service for a single local client. Use a separate GPU environment.
"""

from __future__ import annotations

import argparse
import base64
import time
import uuid
from typing import Any, Dict, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class InitReq(BaseModel):
    context: str = ""
    language: Optional[str] = None
    unfixed_chunk_num: int = 2
    unfixed_token_num: int = 5
    chunk_size_sec: float = 0.5


class ChunkReq(BaseModel):
    sid: str
    pcm_int16_b64: str
    sample_rate: int = 16000


class FinishReq(BaseModel):
    sid: str


class TranscribeReq(BaseModel):
    pcm_int16_b64: str
    sample_rate: int = 16000
    context: str = ""
    language: Optional[str] = None


def _decode_pcm16(b64_str: str, sr: int) -> np.ndarray:
    if sr <= 0 or sr > 192000:
        raise HTTPException(status_code=400, detail="Invalid sample rate")
    raw = base64.b64decode(b64_str)
    wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000 and len(wav) > 0:
        n = int(round(len(wav) * 16000 / sr))
        wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def create_app(model_path: str, gpu_mem_util: float, max_model_len: int) -> FastAPI:
    from qwen_asr import Qwen3ASRModel

    app = FastAPI(title="Qwen3-ASR vLLM Streaming Server")
    t0 = time.perf_counter()
    asr = Qwen3ASRModel.LLM(
        model=model_path,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        max_inference_batch_size=8,
        max_new_tokens=256,
    )
    # Warmup CUDA graph
    st0 = asr.init_streaming_state(unfixed_chunk_num=2, unfixed_token_num=5, chunk_size_sec=0.5)
    asr.streaming_transcribe(np.zeros(8000, dtype=np.float32), st0)
    asr.finish_streaming_transcribe(st0)
    print(f"[asr_server_qwen3] Ready ({model_path}) in {time.perf_counter()-t0:.2f}s", flush=True)

    sessions: Dict[str, Any] = {}

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model": model_path, "active_sessions": len(sessions)}

    @app.post("/stream/init")
    def stream_init(req: InitReq) -> Dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        kwargs: Dict[str, Any] = {
            "unfixed_chunk_num": req.unfixed_chunk_num,
            "unfixed_token_num": req.unfixed_token_num,
            "chunk_size_sec": req.chunk_size_sec,
        }
        if req.context:
            kwargs["context"] = req.context
        if req.language:
            kwargs["language"] = req.language
        sessions[sid] = asr.init_streaming_state(**kwargs)
        return {"sid": sid}

    @app.post("/stream/chunk")
    def stream_chunk(req: ChunkReq) -> Dict[str, Any]:
        st = sessions.get(req.sid)
        if st is None:
            raise HTTPException(status_code=404, detail="Unknown stream sid")
        wav = _decode_pcm16(req.pcm_int16_b64, req.sample_rate)
        tc0 = time.perf_counter()
        if len(wav) > 0:
            asr.streaming_transcribe(wav, st)
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        return {
            "sid": req.sid,
            "text": (st.text or "").strip(),
            "language": getattr(st, "language", ""),
            "latency_ms": round(dt_ms, 1),
        }

    @app.post("/stream/finish")
    def stream_finish(req: FinishReq) -> Dict[str, Any]:
        st = sessions.pop(req.sid, None)
        if st is None:
            raise HTTPException(status_code=404, detail="Unknown stream sid")
        tc0 = time.perf_counter()
        asr.finish_streaming_transcribe(st)
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        return {
            "sid": req.sid,
            "text": (st.text or "").strip(),
            "language": getattr(st, "language", ""),
            "latency_ms": round(dt_ms, 1),
        }

    @app.post("/transcribe")
    def transcribe(req: TranscribeReq) -> Dict[str, Any]:
        wav = _decode_pcm16(req.pcm_int16_b64, req.sample_rate)
        if len(wav) < 320:
            return {"text": "", "language": "", "latency_ms": 0.0}
        tc0 = time.perf_counter()
        res = asr.transcribe(
            audio=(wav, 16000),
            context=req.context or "",
            language=req.language,
        )
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        item = res[0] if res else None
        return {
            "text": (item.text if item else "").strip(),
            "language": (item.language if item else ""),
            "latency_ms": round(dt_ms, 1),
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--gpu-mem-util", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()
    app = create_app(args.model, args.gpu_mem_util, args.max_model_len)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

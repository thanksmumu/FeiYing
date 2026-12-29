"""Launch a local, single-GPU SGLang process for FeiYing."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

VERSION = "0.5.10.post1"
HERE = Path(__file__).resolve().parent
# Keep the original directory for existing deployments without --model.
DEFAULT_MODEL = Path("models/FeiYing-9B")


def verify_checkpoint(root: Path, *, custom: bool, optimized: bool) -> str:
    """Require the released bytes unless the caller explicitly chose other weights."""
    if not (root / "config.json").is_file():
        raise ValueError(f"Missing config.json in {root}. Set --model to the local model directory.")
    if custom:
        if optimized:
            if __package__:
                from .prepare_checkpoint import keys
            else:
                from prepare_checkpoint import keys
            if not any(k.startswith("mtp.") for k in keys(root)):
                raise ValueError("Missing mtp.* tensors. Restore MTP or use --no-optimized.")
        return "Custom model selected. FeiYing-9B-Demo ckpt418 checksums were not checked."

    manifest = json.loads((HERE / "ckpt418.json").read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    missing = [name for name in expected if not (root / name).is_file()]
    if missing:
        raise ValueError(f"FeiYing-9B-Demo ckpt418 is missing {', '.join(missing)}. "
                         "Use --custom-model only for a different checkpoint.")
    for name, digest in expected.items():
        h = hashlib.sha256()
        with (root / name).open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"FeiYing-9B-Demo ckpt418 checksum mismatch for {name}. "
                             "Use --custom-model only for a different checkpoint.")
    return f"Verified FeiYing-9B-Demo V3 ckpt418 ({len(expected)} files, SHA-256)."


def instrument(source: str, processor: bool) -> str:
    """Insert two local extension points without rewriting site-packages."""
    if "scua_fast_mm_cache" in source or "feiying_fast_mm" in source:
        raise ValueError("Use an unmodified SGLang installation")
    name = "process_mm_data_async" if processor else "_move_items_to_device"
    kind = ast.AsyncFunctionDef if processor else ast.FunctionDef
    matches = [node for node in ast.walk(ast.parse(source))
               if isinstance(node, kind) and node.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected a single {name} in SGLang {VERSION}")
    node = matches[0]
    required = ["self", "image_data", "input_text", "request_obj"] if processor else ["items", "device"]
    if [a.arg for a in node.args.args][:len(required)] != required:
        raise ValueError(f"Unexpected signature for {name}")
    first = node.body[int(ast.get_docstring(node) is not None)]
    space = " " * first.col_offset
    if processor:
        code = [
            "from feiying_fast_mm import fast_process_mm_data_if_eligible",
            "_result = fast_process_mm_data_if_eligible(self, image_data, input_text, request_obj)",
            "if _result is not None:",
            "    return _result",
        ]
    else:
        code = [
            "from feiying_fast_mm import ScuaShmFeatureRef",
            "for _item in items:",
            "    if isinstance(_item.feature, ScuaShmFeatureRef):",
            "        _item.feature = _item.feature.load_to_device(device)",
        ]
    lines = source.splitlines(keepends=True)
    lines[first.lineno - 1:first.lineno - 1] = [space + line + "\n" for line in code]
    result = "".join(lines)
    compile(result, name, "exec")
    return result


def overlay(directory: Path) -> None:
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.origin:
        raise RuntimeError("SGLang not found")
    package = Path(spec.origin).resolve().parent
    dest = directory / "sglang"
    # Only edit a temporary private copy. Child Python workers import the same copy.
    shutil.copytree(package, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(HERE / "fast_mm.py", directory / "feiying_fast_mm.py")
    for path, processor in ((dest / "srt/multimodal/processors/qwen_vl.py", True),
                            (dest / "srt/managers/mm_utils.py", False)):
        path.write_text(instrument(path.read_text("utf-8"), processor), encoding="utf-8")


def command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(args.model.expanduser().resolve()), "--served-model-name", "feiying",
        "--host", "127.0.0.1", "--port", str(args.port), "--tp", "1", "--quantization", "fp8",
        "--dtype", "bfloat16", "--context-length", str(args.context_length),
        "--max-total-tokens", "16384", "--max-running-requests", "2",
        "--mem-fraction-static", "0.88", "--cuda-graph-max-bs", "4",
        "--chunked-prefill-size", "8192", "--mamba-scheduler-strategy", "extra_buffer",
        "--mamba-track-interval", "256", "--max-mamba-cache-size", "8",
        "--enable-cache-report", "--reasoning-parser", "qwen3", "--random-seed", "20261227",
        "--mamba-backend", "flashinfer" if args.optimized else "triton",
    ]
    if args.optimized:
        cmd += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
                "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4"]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local HF directory (default: %(default)s)")
    ap.add_argument("--custom-model", action="store_true", help="Use custom weights without the ckpt418 pin")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--context-length", type=int, default=8192, choices=[8192, 12288])
    ap.add_argument("--optimized", action=argparse.BooleanOptionalAction, default=True,
                    help="FlashInfer Mamba and native MTP (default: on)")
    ap.add_argument("--fast-mm", action=argparse.BooleanOptionalAction, default=True,
                    help="Use the experimental FastMM overlay (default: on)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview only, no model files needed")
    mode.add_argument("--verify-only", action="store_true", help="Check local files without starting SGLang")
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error("Port out of range")
    if args.verify_only and args.custom_model:
        ap.error("--verify-only checks the pinned ckpt418 release. Omit --custom-model.")
    if not args.dry_run:
        try:
            print(verify_checkpoint(args.model.expanduser(), custom=args.custom_model,
                                    optimized=args.optimized), flush=True)
        except (OSError, ValueError, ImportError, KeyError) as exc:
            ap.error(str(exc))
        if args.verify_only:
            return 0
    else:
        print("Preview only. Model files were not checked.",
              "Custom weights." if args.custom_model else "Expected FeiYing-9B-Demo V3 ckpt418.")
    cmd = command(args)
    env = {
        "SGLANG_ENABLE_JIT_DEEPGEMM": "0", "SGLANG_DEEPGEMM_PDL": "0",
        "SGLANG_MM_PRECOMPUTE_HASH": "1", "HF_HUB_OFFLINE": "1",
        "SGLANG_ENABLE_SPEC_V2": str(int(args.optimized)),
        "SCUA_FAST_MM_CACHE": str(int(args.fast_mm)),
        "SCUA_FAST_MM_DEBUG": "0",
    }
    print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd), flush=True)
    if args.fast_mm:
        print("FastMM uses a private temporary SGLang overlay and /dev/shm directory.", flush=True)
    if args.dry_run:
        return 0
    try:
        installed = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        ap.error("Install SGLang in the serving environment")
    if installed != VERSION:
        ap.error(f"Expected sglang=={VERSION}, found {installed}")
    child_env = {**os.environ, **env}
    with contextlib.ExitStack() as stack:
        cwd = None
        if args.fast_mm:
            if not Path("/dev/shm").is_dir():
                ap.error("FastMM requires a local Linux /dev/shm")
            cwd = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="feiying-"))).resolve()
            child_env["SCUA_FAST_MM_SHM_DIR"] = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="feiying-", dir="/dev/shm"))
            child_env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(cwd), os.getenv("PYTHONPATH")]))
            overlay(cwd)
        return subprocess.run(cmd, env=child_env, cwd=cwd).returncode


if __name__ == "__main__":
    raise SystemExit(main())

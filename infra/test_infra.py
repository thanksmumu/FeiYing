"""Offline tests. The two tensor tests need the optional serving dependencies."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import prepare_checkpoint
import serve


class InfraTest(unittest.TestCase):
    def preview(self, *opts):
        proc = subprocess.run([sys.executable, str(serve.HERE / "serve.py"), "--dry-run",
                               *opts], check=True, capture_output=True, text=True)
        return proc.stdout

    def test_preview(self):
        cmd = self.preview()
        for flag in ("FeiYing-9B-Demo V3 ckpt418", str(serve.DEFAULT_MODEL.resolve()),
                     "--served-model-name feiying", "--host 127.0.0.1", "--port 30000",
                     "--quantization fp8", "--context-length 8192", "--mamba-backend flashinfer",
                     "--speculative-algorithm NEXTN", "--speculative-num-steps 3",
                     "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4",
                     "SCUA_FAST_MM_CACHE=1", "SGLANG_ENABLE_SPEC_V2=1", "--enable-cache-report"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--disable-radix-cache", cmd)
        self.assertEqual(cmd, self.preview("--optimized", "--fast-mm", "--context-length", "8192"))

    def test_overrides(self):
        cmd = self.preview("--model", "fake path", "--custom-model", "--no-optimized",
                           "--no-fast-mm", "--context-length", "12288")
        for flag in ("fake path", "--context-length 12288", "--mamba-backend triton",
                     "SGLANG_ENABLE_SPEC_V2=0", "SCUA_FAST_MM_CACHE=0"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--speculative-algorithm", cmd)
        self.assertIn("--speculative-algorithm NEXTN", self.preview("--no-fast-mm"))
        self.assertIn("SCUA_FAST_MM_CACHE=1", self.preview("--no-optimized"))

    def test_pin(self):
        lock = json.loads((serve.HERE / "ckpt418.json").read_text("utf-8"))
        self.assertEqual((lock["model"], lock["training_version"], lock["step"]), ("FeiYing-9B-Demo", "V3", 418))
        self.assertEqual(len(lock["sha256"]), 14)
        self.assertEqual(sum(k.endswith(".safetensors") for k in lock["sha256"]), 5)
        self.assertIn("model-mtp.safetensors", lock["sha256"])
        self.assertIn("model.safetensors.index.json", lock["sha256"])
        for h in lock["sha256"].values():
            self.assertRegex(h, "^[0-9a-f]{64}$")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in lock["sha256"]:
                (root / name).write_bytes(name.encode())
                lock["sha256"][name] = hashlib.sha256(name.encode()).hexdigest()
            (root / "ckpt418.json").write_text(json.dumps(lock), encoding="utf-8")
            with patch.object(serve, "HERE", root), patch.object(
                    sys, "argv", ["serve.py", "--verify-only", "--model", tmp]):
                with patch("builtins.print"):
                    self.assertEqual(serve.main(), 0)
                (root / "model-mtp.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    serve.verify_checkpoint(root, custom=False, optimized=True)
                (root / "model-mtp.safetensors").unlink()
                with self.assertRaisesRegex(ValueError, "missing model-mtp"):
                    serve.verify_checkpoint(root, custom=False, optimized=False)

    def test_custom_mtp_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "custom.safetensors").touch()
            idx = root / prepare_checkpoint.INDEX
            mapping = {"model.layer": "custom.safetensors"}
            idx.write_text(json.dumps({"weight_map": mapping}))
            with self.assertRaisesRegex(ValueError, "Missing mtp"):
                serve.verify_checkpoint(root, custom=True, optimized=True)
            self.assertIn("Custom", serve.verify_checkpoint(root, custom=True, optimized=False))
            mapping["mtp.w"] = "custom.safetensors"
            idx.write_text(json.dumps({"weight_map": mapping}))
            self.assertIn("Custom", serve.verify_checkpoint(root, custom=True, optimized=True))

    def test_overlay_hooks(self):
        process = "class Demo:\n    async def process_mm_data_async(self, image_data, input_text, request_obj):\n        return 42\n"
        move = "def _move_items_to_device(items, device):\n    return None\n"
        for source, flag in ((process, True), (move, False)):
            result = serve.instrument(source, flag)
            self.assertIn("feiying_fast_mm", result)
            with self.assertRaises(ValueError):
                serve.instrument(result, flag)
            with self.assertRaises(ValueError):
                serve.instrument("pass", flag)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "safetensors")), "needs torch/safetensors")
    def test_checkpoint(self):
        import torch
        from safetensors.torch import save_file, load_file
        with tempfile.TemporaryDirectory() as temp:
            base, sft, out = [Path(temp) / name for name in ["base", "sft", "out"]]
            base.mkdir()
            sft.mkdir()
            (base / "config.json").write_text('{"model_type":"qwen3_5"}')
            canonical = "model.language_model.x"
            save_file({canonical: torch.ones(2), "mtp.w": torch.ones(3)}, str(base / "model.safetensors"))
            save_file({prepare_checkpoint.DUP_PREFIX + "x": torch.zeros(2)}, str(sft / "model.safetensors"))
            prepare_checkpoint.prepare(base, sft, out)
            idx = json.loads((out / prepare_checkpoint.INDEX).read_text())
            self.assertEqual(idx["metadata"]["total_size"], 20)
            for name, expected in [(canonical, [0, 0]), ("mtp.w", [1, 1, 1])]:
                self.assertEqual(load_file(str(out / idx["weight_map"][name]))[name].tolist(), expected)
            with self.assertRaises(FileExistsError):
                prepare_checkpoint.prepare(base, sft, out)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "numpy", "PIL")), "needs torch/numpy/Pillow")
    def test_cache(self):
        import fast_mm
        import io
        from PIL import Image
        image = Image.new("RGB", (1024, 576), color="red")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"SCUA_FAST_MM_SHM_DIR": temp}):
            first = fast_mm._get_or_process_image(buf.getvalue())
            second = fast_mm._get_or_process_image(buf.getvalue())
            self.assertFalse(first[5])
            self.assertTrue(second[5])
            self.assertEqual(first[4], 576)
            patch_tensor = fast_mm.ScuaShmFeatureRef(first[0], first[1]).load_cpu()
            self.assertEqual(tuple(patch_tensor.shape), (2304, 1536))
            self.assertEqual(patch_tensor[0, ::512].tolist(), [1., -1., -1.])
            self.assertIsNone(fast_mm._fast_patchify_u16(image.resize((64, 64))))

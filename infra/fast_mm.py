"""Optional per-image CPU preprocessing and shared-memory path for SGLang 0.5.10.post1."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

LRU_MAX_ITEMS = 128

_LUT_BF16_TORCH = ((torch.arange(256, dtype=torch.float32) * (1.0 / 255.0) - 0.5) / 0.5).to(
    torch.bfloat16
)
_LUT_BF16_U16 = _LUT_BF16_TORCH.view(torch.uint16).numpy().copy()

_IMG_LRU: "OrderedDict[str, Tuple[str, Tuple[int, int], Tuple[int, int, int], int, int]]" = (
    OrderedDict()
)

_SCUA_CALLS = 0
_SCUA_IMG_HITS = 0
_SCUA_IMG_MISSES = 0
_SCUA_FALLBACK_LOGGED = 0


def _fb(reason: str) -> None:
    global _SCUA_FALLBACK_LOGGED
    if _SCUA_FALLBACK_LOGGED < 5:
        _SCUA_FALLBACK_LOGGED += 1
        print(f"[SCUA_FAST_MM_CACHE] FALLBACK: {reason}", flush=True)
    return None


@dataclass
class ScuaShmFeatureRef:
    """Pickleable reference to a bfloat16 pixel_values tensor in /dev/shm."""

    shm_path: str
    shape: Tuple[int, int]

    def load_cpu(self) -> torch.Tensor:
        arr_u16 = np.fromfile(self.shm_path, dtype=np.uint16)
        return torch.from_numpy(arr_u16).view(torch.bfloat16).reshape(self.shape)

    def load_to_device(self, device: torch.device) -> torch.Tensor:
        return self.load_cpu().to(device, non_blocking=True)

    def to(self, device: Any, non_blocking: bool = False) -> Any:
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if dev.type == "cpu":
            return self
        return self.load_to_device(dev)


def _fast_patchify_u16(pil_img: Image.Image) -> Optional[Tuple[np.ndarray, Tuple[int, int, int], int]]:
    if pil_img.mode != "RGB" or pil_img.size not in {(1024, 576), (1024, 640)}:
        return None
    W, H = pil_img.size
    P, M, T = 16, 2, 2
    factor = P * M  # 32
    if H % factor != 0 or W % factor != 0:
        return None
    pixels = H * W
    if pixels < 65536 or pixels > 16777216:
        return None

    arr = np.asarray(pil_img, dtype=np.uint8)
    gh, gw = H // P, W // P
    u = arr.reshape(gh // M, M, P, gw // M, M, P, 3)
    u = np.transpose(u, (0, 3, 1, 4, 6, 2, 5))
    b = _LUT_BF16_U16[u]
    b = np.repeat(b[:, :, :, :, :, None, :, :], T, axis=5)
    b_flat = np.ascontiguousarray(b).reshape(gh * gw, 3 * T * P * P)
    num_tokens = (gh // M) * (gw // M)
    return b_flat, (1, gh, gw), num_tokens


def _extract_raw_bytes(item: Any) -> Optional[Tuple[str, bytes, Any]]:
    if isinstance(item, dict) and "url" in item:
        item = item["url"]
    elif hasattr(item, "url") and isinstance(getattr(item, "url"), str):
        item = getattr(item, "url")
    if isinstance(item, bytes):
        key = hashlib.blake2b(item, digest_size=16).hexdigest()
        return key, item, None
    if isinstance(item, str) and item.startswith("data:image/"):
        comma = item.find(",")
        if comma < 0 or ";base64" not in item[:comma]:
            return None
        b64_part = item[comma + 1 :]
        key = hashlib.blake2b(b64_part.encode("ascii"), digest_size=16).hexdigest()
        return key, b"", item
    return None


def _decode_raw_bytes(uri_str: Any, pre_bytes: bytes) -> bytes:
    if pre_bytes:
        return pre_bytes
    assert isinstance(uri_str, str)
    comma = uri_str.find(",")
    return base64.b64decode(uri_str[comma + 1 :])


def _get_or_process_image(
    item: Any,
) -> Optional[Tuple[str, Tuple[int, int], Tuple[int, int, int], int, int, bool]]:
    extracted = _extract_raw_bytes(item)
    if extracted is None:
        return None
    key, pre_bytes, uri_str = extracted

    cached = _IMG_LRU.get(key)
    if cached is not None:
        shm_path = cached[0]
        if os.path.exists(shm_path):
            _IMG_LRU.move_to_end(key)
            return (*cached, True)
        else:
            _IMG_LRU.pop(key, None)

    raw_bytes = _decode_raw_bytes(uri_str, pre_bytes)
    pil_img = Image.open(io.BytesIO(raw_bytes))
    res = _fast_patchify_u16(pil_img)
    if res is None:
        return None
    b_flat, thw, num_tokens = res

    shm_path = str(Path(os.environ["SCUA_FAST_MM_SHM_DIR"]) / f"{key}.bf16")
    tmp_path = f"{shm_path}.{os.getpid()}.tmp"
    try:
        b_flat.tofile(tmp_path)
        os.replace(tmp_path, shm_path)
    except OSError:
        Path(tmp_path).unlink(missing_ok=True)
        return None

    item_hash = int(key[:16], 16) & ((1 << 63) - 1)
    if item_hash == 0:
        item_hash = 1
    entry = (shm_path, (int(b_flat.shape[0]), int(b_flat.shape[1])), thw, item_hash, num_tokens)
    _IMG_LRU[key] = entry
    while len(_IMG_LRU) > LRU_MAX_ITEMS:
        _, old_entry = _IMG_LRU.popitem(last=False)
        try:
            os.unlink(old_entry[0])
        except OSError:
            pass
    return (*entry, False)


def fast_process_mm_data_if_eligible(
    proc_self: Any,
    image_data: List[Union[str, bytes]],
    input_text: Any,
    request_obj: Any,
) -> Optional[Any]:
    """Fast drop-in path for QwenVLImageProcessor.process_mm_data_async when SCUA_FAST_MM_CACHE=1."""
    global _SCUA_CALLS, _SCUA_IMG_HITS, _SCUA_IMG_MISSES
    if os.environ.get("SCUA_FAST_MM_CACHE", "0") != "1":
        return None
    if not image_data or len(image_data) > 8:
        return None
    if getattr(request_obj, "video_data", None) or getattr(request_obj, "audio_data", None):
        return _fb("has_video_or_audio")
    if getattr(proc_self.hf_config, "model_type", "") != "qwen3_5":
        return _fb(f"model_type={getattr(proc_self.hf_config, 'model_type', '')}")
    vision = proc_self.hf_config.vision_config
    if (getattr(vision, "patch_size", None), getattr(vision, "spatial_merge_size", None),
            getattr(vision, "temporal_patch_size", None)) != (16, 2, 2):
        return _fb("unexpected_patch_geometry")
    ip = getattr(proc_self._processor, "image_processor", None)
    if (
        ip is None
        or list(getattr(ip, "image_mean", [])) != [0.5, 0.5, 0.5]
        or list(getattr(ip, "image_std", [])) != [0.5, 0.5, 0.5]
    ):
        return _fb("mean_std_mismatch")

    t0 = time.perf_counter()
    entries = []
    hits_here = 0
    for raw in image_data:
        ent = _get_or_process_image(raw)
        if ent is None:
            return _fb(f"unsupported_image_item type={type(raw).__name__}")
        if ent[5]:
            hits_here += 1
        entries.append(ent)

    img_tok_id = proc_self.mm_tokens.image_token_id
    if isinstance(input_text, list) and input_text and isinstance(input_text[0], int):
        # Expand image tokens without decoding and tokenizing the prompt again.
        expanded_ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        img_idx = 0
        for tok in input_text:
            if tok == img_tok_id:
                if img_idx >= len(entries):
                    return _fb(f"extra_img_tok_in_ids img_idx={img_idx} entries={len(entries)}")
                n_tok = entries[img_idx][4]
                start = len(expanded_ids)
                expanded_ids.extend([img_tok_id] * n_tok)
                offsets.append((start, start + n_tok - 1))
                img_idx += 1
            else:
                expanded_ids.append(tok)
        if img_idx != len(entries):
            return _fb(f"img_tok_count_mismatch ids={img_idx} entries={len(entries)}")
        input_ids = torch.tensor(expanded_ids, dtype=torch.int64)
    elif isinstance(input_text, str):
        img_pad = "<|image_pad|>"
        parts = input_text.split(img_pad)
        if len(parts) - 1 != len(entries):
            return _fb(f"str_pad_mismatch parts={len(parts)-1} entries={len(entries)}")
        out_parts = [parts[0]]
        for idx, ent in enumerate(entries):
            out_parts.append(img_pad * ent[4])
            out_parts.append(parts[idx + 1])
        expanded_text = "".join(out_parts)
        input_ids = proc_self._tokenizer(
            expanded_text,
            return_tensors="pt",
            add_special_tokens=True,
        )["input_ids"].flatten()
        offsets = proc_self.get_mm_items_offset(
            input_ids=input_ids,
            mm_token_id=img_tok_id,
        )
        if len(offsets) != len(entries):
            return _fb(f"str_offsets_mismatch {len(offsets)} vs {len(entries)}")
    else:
        return _fb(f"prompt_type={type(input_text).__name__}")

    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
    from sglang.srt.multimodal.processors.base_processor import MultimodalProcessorOutput

    mm_items = []
    all_thws = []
    for i, (shm_path, pv_shape, thw, item_hash, _num_tokens, _was_hit) in enumerate(entries):
        all_thws.append(list(thw))
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=item_hash,
            offsets=[offsets[i]],
            feature=ScuaShmFeatureRef(shm_path=shm_path, shape=pv_shape),
            model_specific_data={"image_grid_thw": torch.tensor([thw], dtype=torch.int64)},
        )
        item.set_pad_value()
        mm_items.append(item)

    image_grid_thw = torch.tensor(all_thws, dtype=torch.int64)
    mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=proc_self.hf_config.vision_config.spatial_merge_size,
        image_token_id=img_tok_id,
        video_token_id=proc_self.mm_tokens.video_token_id,
        vision_start_token_id=proc_self.vision_start_token_id,
        model_type=proc_self.model_type,
        tokens_per_second=getattr(proc_self.hf_config.vision_config, "tokens_per_second", None),
        input_ids=input_ids.unsqueeze(0),
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        second_per_grid_ts=None,
        use_audio_in_video=False,
        audio_seqlens=None,
        audio_token_id=getattr(proc_self.hf_config, "audio_token_id", None),
        audio_start_token_id=proc_self.audio_start_token_id,
        position_id_per_seconds=getattr(proc_self.hf_config.vision_config, "position_id_per_seconds", None),
    )
    mrope_positions = mrope_positions.squeeze(1)

    _SCUA_CALLS += 1
    _SCUA_IMG_HITS += hits_here
    _SCUA_IMG_MISSES += len(entries) - hits_here
    if _SCUA_CALLS <= 5 or _SCUA_CALLS % 15 == 0:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[SCUA_FAST_MM_CACHE] call={_SCUA_CALLS} imgs={len(entries)} "
            f"(hits={hits_here}, miss={len(entries)-hits_here}) tot_hit={_SCUA_IMG_HITS}/{_SCUA_IMG_HITS+_SCUA_IMG_MISSES} "
            f"dt={dt_ms:.2f}ms",
            flush=True,
        )

    return MultimodalProcessorOutput(
        input_ids=input_ids.tolist(),
        mm_items=mm_items,
        im_start_id=proc_self.vision_start_token_id,
        im_end_id=proc_self.vision_end_token_id,
        im_token_id=img_tok_id,
        video_token_id=proc_self.mm_tokens.video_token_id,
        audio_token_id=proc_self.mm_tokens.audio_token_id,
        mrope_positions=mrope_positions,
        mrope_position_delta=mrope_position_delta,
    )

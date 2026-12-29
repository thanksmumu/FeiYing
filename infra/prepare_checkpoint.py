"""Export a Qwen3.5 full SFT checkpoint with canonical keys and base MTP tensors."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import shutil

INDEX = "model.safetensors.index.json"
DUP_PREFIX = "model.language_model.model.language_model."
FIXED_PREFIX = "model.language_model."
ASSETS = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json", "vocab.json", "merges.txt", "added_tokens.json",
    "special_tokens_map.json",
)


def keys(root: Path) -> dict[str, str]:
    if (root / INDEX).is_file():
        mapping = json.loads((root / INDEX).read_text("utf-8"))["weight_map"]
        for name in set(mapping.values()):
            if Path(name).name != name or not name.endswith(".safetensors") or not (root / name).is_file():
                raise ValueError(f"Invalid or missing model shard {name!r}")
        return mapping
    from safetensors import safe_open
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
        return {key: "model.safetensors" for key in f.keys()}


def prepare(base: Path, sft: Path, out: Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, sft, out = base.resolve(), sft.resolve(), out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if any(out.resolve().is_relative_to(root) for root in (base, sft)):
        raise ValueError("Output must be outside both source directories")
    config = json.loads((base / "config.json").read_text("utf-8"))
    if config.get("model_type") != "qwen3_5":
        raise ValueError("Expected Qwen3.5 dense model")
    originals = keys(base)
    mtp = {name for name in originals if name.startswith("mtp.")}
    if not mtp:
        raise ValueError("Base checkpoint is missing mtp.*")
    names = {}
    groups = defaultdict(list)
    for key, shard in keys(sft).items():
        fixed = FIXED_PREFIX + key[len(DUP_PREFIX):] if key.startswith(DUP_PREFIX) else key
        if fixed in names:
            raise ValueError(f"Duplicate key {fixed}")
        names[fixed] = key
        groups[sft, shard].append(fixed)
    expected = set(originals) - mtp
    if set(names) != expected:
        raise ValueError("Need full SFT without MTP. "
                         f"missing={sorted(expected - set(names))[:3]} extra={sorted(set(names) - expected)[:3]}")
    for key in sorted(mtp):
        names[key] = key
        groups[base, originals[key]].append(key)
    shapes = {}
    for shard in set(originals.values()):
        with safe_open(str(base / shard), framework="pt", device="cpu") as f:
            for key, filename in originals.items():
                if shard == filename:
                    shapes[key] = f.get_slice(key).get_shape()

    # New files only. Publish the index last, after all tensors have passed checks.
    out.mkdir(parents=True, exist_ok=False)
    mapping, size = {}, 0
    for i, ((root, shard), group) in enumerate(groups.items(), 1):
        filename = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        tensors = {}
        with safe_open(str(root / shard), framework="pt", device="cpu") as f:
            for key in group:
                tensor = f.get_tensor(names[key])
                if list(tensor.shape) != shapes[key] or not torch.isfinite(tensor).all():
                    raise ValueError(f"Shape mismatch or non-finite value in {key}")
                tensors[key] = tensor
                mapping[key] = filename
                size += tensor.numel() * tensor.element_size()
            save_file(tensors, str(out / filename), metadata={"format": "pt"})
    for filename in ASSETS:
        if (base / filename).is_file():
            shutil.copyfile(base / filename, out / filename)
    idx = {"metadata": {"total_size": size}, "weight_map": mapping}
    (out / INDEX).write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(mapping)} tensors, including {len(mtp)} base MTP tensors, to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("--base", "--sft", "--out"):
        ap.add_argument(arg, type=Path, required=True)
    args = ap.parse_args()
    prepare(args.base, args.sft, args.out)


if __name__ == "__main__":
    main()

"""Preview or run the single-node FeiYing V3 SFT recipe with ms-swift."""

import argparse
import json
import os
import shlex
import sysconfig
from importlib import metadata
from pathlib import Path

ZERO = Path(__file__).resolve().with_name("zero3.json")
DATA = Path("data")


def check_data(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                messages, images = row["messages"], row["images"]
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages 不能为空")
                if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
                    raise ValueError("最后一条必须为非空 assistant")
                for i, message in enumerate(messages):
                    if message["role"] == "assistant" and message.get("loss") is not (i == len(messages) - 1):
                        raise ValueError("仅最后一条 assistant 的 loss 应为 true，历史 assistant 应为 false")
                if not isinstance(images, list) or len(images) != sum(m["content"].count("<image>") for m in messages):
                    raise ValueError("images 与 <image> 数量不符")
                if any(not Path(image).is_file() for image in images):
                    raise ValueError("缺少本地图像，请核对路径")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path} 第 {count} 行格式错误，{exc}") from exc
    if not count:
        raise ValueError(f"空数据集 {path}")
    return count


def recipe(args):
    devices = args.devices.split(",")
    if not all(d and d.strip() == d for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("请用逗号分隔互不重复的设备编号")
    env = {
        "CUDA_VISIBLE_DEVICES": args.devices, "NPROC_PER_NODE": str(len(devices)),
        "MASTER_PORT": os.getenv("MASTER_PORT", "29529"), "IMAGE_MAX_TOKEN_NUM": "576",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "16", "MKL_NUM_THREADS": "16", "MALLOC_ARENA_MAX": "2",
        "NCCL_P2P_DISABLE": os.getenv("NCCL_P2P_DISABLE", "1"),
        "NCCL_IB_DISABLE": os.getenv("NCCL_IB_DISABLE", "1"),
    }
    options = {
        "model": args.model.resolve(), "tuner_type": "full", "torch_dtype": "bfloat16",
        "freeze_vit": "true", "freeze_aligner": "false", "freeze_llm": "false",
        "dataset": args.train.resolve(), "val_dataset": args.val.resolve(),
        "enable_thinking": "false", "loss_scale": "last_round", "max_length": 8704,
        "attn_impl": "sdpa", "optim": "adamw_torch", "deepspeed": ZERO,
        "gradient_checkpointing": "true", "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1, "learning_rate": "2e-6", "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05, "weight_decay": 0.01, "max_grad_norm": 1.0,
        "dataloader_num_workers": 0, "dataloader_persistent_workers": "false",
        "dataloader_pin_memory": "false", "output_dir": args.output.resolve(),
        "report_to": "none", "eval_strategy": "steps",
    }
    if args.mode == "smoke":
        options.update(max_steps=3, gradient_accumulation_steps=4, logging_steps=1,
                       eval_steps=3, save_strategy="no")
    else:
        options.update(num_train_epochs=1, gradient_accumulation_steps=16, logging_steps=5,
                       eval_steps=100, save_strategy="steps", save_steps=150, save_total_limit=2,
                       save_only_model="true")
    swift = Path(sysconfig.get_path("scripts")) / "swift"
    cmd = [str(swift), "sft"]
    for key, value in options.items():
        cmd.extend([f"--{key}", str(value)])
    return env, cmd


def main():
    parser = argparse.ArgumentParser(description="默认仅打印 V3 配置，无需 GPU 或训练依赖。")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3.5-9B"))
    parser.add_argument("--train", type=Path, default=DATA / "train_v3.jsonl")
    parser.add_argument("--val", type=Path, default=DATA / "val_v3.jsonl")
    parser.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2"))
    parser.add_argument("--output", type=Path, help="请指定尚不存在的输出目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只校验本地数据和配置，不加载模型")
    mode.add_argument("--run", action="store_true", help="校验数据后实际启动训练")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs") / f"v3-{args.mode}"
    try:
        env, cmd = recipe(args)
        if not (args.check or args.run):
            print("# Preview only")
            print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]))
            return
        json.loads(ZERO.read_text(encoding="utf-8"))
        train_count, val_count = check_data(args.train), check_data(args.val)
        if args.train.samefile(args.val):
            raise ValueError("训练集和验证集指向同一文件")
        print(f"数据格式校验通过，训练 {train_count} 条，验证 {val_count} 条", flush=True)
        if args.check:
            return
        if not (args.model / "config.json").is_file():
            raise ValueError("本地模型目录中缺少 config.json")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError(f"拒绝覆盖已有目录或链接 {args.output}")
        for package in ("ms-swift", "deepspeed", "torch"):
            print(f"{package} {metadata.version(package)}", flush=True)
        if not os.access(cmd[0], os.X_OK):
            raise ValueError("当前 Python 环境中缺少 ms-swift 的 swift 可执行文件")
        args.output.mkdir(parents=True, exist_ok=False)
        os.execve(cmd[0], cmd, {**os.environ, **env})
    except (OSError, ValueError, metadata.PackageNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

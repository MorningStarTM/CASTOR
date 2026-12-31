#!/usr/bin/env python
"""Supervised fine-tuning on the grid2op QA corpus.

    # dataset stats only, no model loaded, no training
    python scripts/train_sft.py --dry-run

    # fine-tune a local or Hub checkpoint
    python scripts/train_sft.py --model Qwen/Qwen2.5-1.5B --out-dir runs/sft-qwen1.5b

    # a checkpoint pulled from Kaggle, no LoRA
    python scripts/train_sft.py --model /kaggle/working/checkpoint --no-lora

Needs the `train` extra: pip install -e .[train]
(transformers, peft, accelerate — see pyproject.toml).

Every setting lives in configs/train/sft.yaml. The flags below override
single values for one run; they do not replace the file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castor.train.config import SftConfig, load_config  # noqa: E402
from castor.train.dataset import load_examples, split_examples  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "train" / "sft.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))

    p.add_argument("--dry-run", action="store_true",
                   help="report corpus/split stats, load nothing, train nothing")
    p.add_argument("--resume-from-checkpoint", default=None,
                   help="path to a Trainer checkpoint directory to resume from")

    p.add_argument("--model", default=None, help="override model.path: local dir, "
                   "HF Hub id, or a Kaggle checkpoint path")
    p.add_argument("--data", default=None, help="override data.corpus_path")
    p.add_argument("--max-seq-length", type=int, default=None,
                   help="override model.max_seq_length")
    p.add_argument("--val-fraction", type=float, default=None,
                   help="override data.val_fraction")
    p.add_argument("--seed", type=int, default=None, help="override data.seed and training.seed")

    p.add_argument("--lora", dest="lora", action="store_true", default=None)
    p.add_argument("--no-lora", dest="lora", action="store_false")
    p.add_argument("--lora-r", type=int, default=None, help="override lora.r")

    p.add_argument("--out-dir", default=None, help="override training.output_dir")
    p.add_argument("--epochs", type=float, default=None, help="override training.num_train_epochs")
    p.add_argument("--batch-size", type=int, default=None,
                   help="override training.per_device_train_batch_size")
    p.add_argument("--grad-accum", type=int, default=None,
                   help="override training.gradient_accumulation_steps")
    p.add_argument("--lr", type=float, default=None, help="override training.learning_rate")

    p.add_argument("--push-to-hub", default=None, metavar="REPO_ID",
                   help="set hub.push_to_hub and hub.repo_id")
    return p.parse_args()


def apply_overrides(cfg: SftConfig, args: argparse.Namespace) -> None:
    if args.model:
        cfg.model.path = args.model
    if args.data:
        cfg.data.corpus_path = args.data
    if args.max_seq_length is not None:
        cfg.model.max_seq_length = args.max_seq_length
    if args.val_fraction is not None:
        cfg.data.val_fraction = args.val_fraction
    if args.seed is not None:
        cfg.data.seed = args.seed
        cfg.training.seed = args.seed

    if args.lora is not None:
        cfg.lora.enabled = args.lora
    if args.lora_r is not None:
        cfg.lora.r = args.lora_r

    if args.out_dir:
        cfg.training.output_dir = args.out_dir
    if args.epochs is not None:
        cfg.training.num_train_epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.per_device_train_batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.training.gradient_accumulation_steps = args.grad_accum
    if args.lr is not None:
        cfg.training.learning_rate = args.lr

    if args.push_to_hub:
        cfg.hub.push_to_hub = True
        cfg.hub.repo_id = args.push_to_hub


def dry_run(cfg: SftConfig) -> None:
    examples = load_examples(cfg.data)
    if not examples:
        print(f"no passing rows in {cfg.data.corpus_path}")
        return
    train_examples, val_examples = split_examples(examples, cfg.data.val_fraction, cfg.data.seed)

    pages = {e.page for e in examples}
    with_reasoning = sum(
        1 for e in examples if cfg.data.reasoning_open in e.messages[-1]["content"])

    print(f"corpus:        {cfg.data.corpus_path}")
    print(f"passing rows:  {len(examples)}  ({len(pages)} distinct pages)")
    print(f"with reasoning tag: {with_reasoning}")
    print(f"split:         {len(train_examples)} train / {len(val_examples)} val "
          f"(val_fraction={cfg.data.val_fraction}, seed={cfg.data.seed})")

    if cfg.model.path:
        try:
            from transformers import AutoTokenizer

            from castor.train.sft import tokenize_examples
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model.path, trust_remote_code=cfg.model.trust_remote_code)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            rows, n_dropped = tokenize_examples(tokenizer, examples, cfg.model.max_seq_length)
            lengths = sorted(len(r["input_ids"]) for r in rows)
            if lengths:
                p50 = lengths[len(lengths) // 2]
                p95 = lengths[int(len(lengths) * 0.95) - 1]
                print(f"token lengths: min={lengths[0]} p50={p50} p95={p95} max={lengths[-1]} "
                      f"(max_seq_length={cfg.model.max_seq_length})")
            print(f"dropped as too long: {n_dropped}")
        except ImportError:
            print("(transformers not installed: skipping tokenizer-level stats; "
                  "pip install -e .[train])")
    else:
        print("(no model.path set: skipping tokenizer-level stats)")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    apply_overrides(cfg, args)

    if args.dry_run:
        dry_run(cfg)
        return

    warnings = cfg.validate()
    for w in warnings:
        print(f"warning: {w}")
    if not cfg.model.path:
        print("error: model.path is required (pass --model or set it in the config file)")
        raise SystemExit(1)

    from castor.train.sft import run

    stats = run(cfg, resume_from_checkpoint=args.resume_from_checkpoint)
    print(f"trained on {stats.n_train} rows, evaluated on {stats.n_val} "
          f"({stats.n_dropped_too_long} dropped as too long)")
    print(f"trainable params: {stats.trainable_params:,} / {stats.total_params:,}")
    print(f"saved to {cfg.training.output_dir}")


if __name__ == "__main__":
    main()

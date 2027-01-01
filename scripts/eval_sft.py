#!/usr/bin/env python
"""Score a fine-tuned checkpoint against the held-out slice of the QA corpus.

    # merged standalone checkpoint (local dir or HF Hub id)
    python scripts/eval_sft.py --model ErnestBeckham/grid-qwen-sft

    # base model + unmerged LoRA adapter
    python scripts/eval_sft.py --model Qwen/Qwen2-0.5B --adapter /kaggle/working/grid-qwen-sft

    # quick smoke test on the first 20 held-out rows
    python scripts/eval_sft.py --model ... --limit 20

The held-out rows are whatever data.val_fraction/data.seed in
configs/train/sft.yaml produced during training — the same config the model
was trained with, so this is scoring on rows the model never trained on
without needing a second file to keep in sync.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castor.train.config import load_config  # noqa: E402
from castor.train.eval_sft import evaluate, save_report  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "train" / "sft.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--model", required=True,
                   help="merged checkpoint (local dir or HF Hub id), or the base model "
                        "when --adapter is also given")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir, for an unmerged run")
    p.add_argument("--data", default=None, help="override data.corpus_path")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=None, help="score only the first N held-out rows")
    p.add_argument("--out", default="runs/eval/sft_eval.json",
                   help="where to write the full per-row report")
    return p.parse_args()


def _progress(i: int, total: int, result) -> None:
    mark = "pass" if result.exact_match else f"f1={result.f1:.2f}"
    print(f"[{i + 1}/{total}] {mark}  {result.question[:70]!r}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data:
        cfg.data.corpus_path = args.data

    report = evaluate(
        cfg,
        model_path=args.model,
        adapter_path=args.adapter,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.sample,
        temperature=args.temperature,
        limit=args.limit,
        on_row=_progress,
    )

    print()
    print(f"n={report.n}  exact_match={report.exact_match_rate:.3f}  mean_f1={report.mean_f1:.3f}")
    print("by reasoning_depth:")
    for depth, stats in sorted(report.by_depth.items()):
        print(f"  depth {depth}: n={stats['n']}  exact_match={stats['exact_match_rate']:.3f}  "
              f"mean_f1={stats['mean_f1']:.3f}")
    print("by grounding:")
    for grounding, stats in sorted(report.by_grounding.items()):
        print(f"  {grounding}: n={stats['n']}  exact_match={stats['exact_match_rate']:.3f}  "
              f"mean_f1={stats['mean_f1']:.3f}")

    save_report(report, args.out)
    print(f"\nfull per-row report written to {args.out}")


if __name__ == "__main__":
    main()

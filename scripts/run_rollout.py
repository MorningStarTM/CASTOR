#!/usr/bin/env python
"""Let the SFT model play grid2op and log every step for later LLM reasoning.

Covers every chronic the environment has, one episode per chronic, each run
to its own full duration — the same coverage mechanism as
E:\\github_clone\\Dreamer-V3's dreamer/data_generation/generate.py
(topology_data_generation): chronics are picked deterministically
(env.set_id), and a game-over partway through does not end the episode —
the chronic is resumed from where it crashed so the whole thing still gets
logged.

    # wiring check: random policy, no model loaded, first 2 chronics only
    python scripts/run_rollout.py --dry-run --end-chronic 2

    # real run over every chronic
    python scripts/run_rollout.py --model ErnestBeckham/grid-qwen-sft

    # base model + unmerged LoRA adapter, a slice of chronics
    python scripts/run_rollout.py --model Qwen/Qwen2-0.5B --adapter /kaggle/working/grid-qwen-sft \\
        --start-chronic 0 --end-chronic 50

Every setting lives in configs/interact/rollout.yaml. The flags below
override single values for one run; they do not replace the file. Output is
appended JSONL (data/interact/steps.jsonl by default) — a killed run loses
only the steps after the last one written, and a rerun with the same
--out-dir skips any chronic already fully present in that file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castor.interact.config import InteractConfig, load_config  # noqa: E402
from castor.interact.rollout import run  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "interact" / "rollout.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true",
                   help="random policy instead of a model; validates env/menu/logging wiring")

    p.add_argument("--model", default=None, help="override model.path")
    p.add_argument("--adapter", default=None, help="override model.adapter_path")
    p.add_argument("--env", default=None, help="override env.name")
    p.add_argument("--start-chronic", type=int, default=None, help="override env.start_chronic")
    p.add_argument("--end-chronic", type=int, default=None,
                   help="override env.end_chronic; default (unset) is every chronic the "
                        "environment has")
    p.add_argument("--max-steps", type=int, default=None,
                   help="cap steps per chronic below its own full duration; default runs "
                        "each chronic to env.max_episode_duration()")
    p.add_argument("--menu-size", type=int, default=None, help="override menu.size")
    p.add_argument("--out-dir", default=None, help="override output.dir")
    p.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    p.add_argument("--temperature", type=float, default=None, help="override model.temperature")
    p.add_argument("--seed", type=int, default=None, help="override env.seed and menu.seed")
    return p.parse_args()


def apply_overrides(cfg: InteractConfig, args: argparse.Namespace) -> None:
    if args.model:
        cfg.model.path = args.model
    if args.adapter:
        cfg.model.adapter_path = args.adapter
    if args.env:
        cfg.env.name = args.env
    if args.start_chronic is not None:
        cfg.env.start_chronic = args.start_chronic
    if args.end_chronic is not None:
        cfg.env.end_chronic = args.end_chronic
    if args.max_steps is not None:
        cfg.env.max_steps_per_episode = args.max_steps
    if args.menu_size is not None:
        cfg.menu.size = args.menu_size
    if args.out_dir:
        cfg.output.dir = args.out_dir
    if args.sample:
        cfg.model.do_sample = True
    if args.temperature is not None:
        cfg.model.temperature = args.temperature
    if args.seed is not None:
        cfg.env.seed = args.seed
        cfg.menu.seed = args.seed


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    apply_overrides(cfg, args)

    if not args.dry_run:
        warnings = cfg.validate()
        for w in warnings:
            print(f"warning: {w}")
        if not cfg.model.path:
            print("error: model.path is required (pass --model, or use --dry-run for a "
                  "random-policy wiring check)")
            raise SystemExit(1)

    totals = run(cfg, use_model=not args.dry_run)
    print(f"episodes: {totals['episodes']}  steps: {totals['steps']}  "
          f"fallbacks: {totals['fallbacks']}  illegal: {totals['illegal']}  "
          f"recovered: {totals['recovered']}  skipped (already done): "
          f"{totals['skipped_already_done']}")
    print(f"mean reward per episode: {totals['mean_reward_per_episode']:.3f}")
    print(f"appended to {Path(cfg.output.dir) / cfg.output.steps_file}")


if __name__ == "__main__":
    main()

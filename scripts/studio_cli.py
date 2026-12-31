#!/usr/bin/env python
"""Drive studio.py from a shell, one call per command.

For when the party writing the pairs is running commands directly (a Claude
Code session reading the pages itself) rather than connected over MCP from
Claude Desktop. Same Studio, same on-disk corpus - either front end can be
used interchangeably, including across runs, because the queue is recomputed
from pages.jsonl every time a process opens it.

    python scripts/studio_cli.py peek
    python scripts/studio_cli.py submit --page-id <id> --pairs-file p.json
    python scripts/studio_cli.py skip --page-id <id> --note "too thin"
    python scripts/studio_cli.py status
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castor.rag import load_config  # noqa: E402
from castor.rag.studio import Studio  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "rag" / "rag.yaml"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["peek", "get", "submit", "skip", "status"])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--page-id", default=None)
    p.add_argument("--pairs-file", default=None)
    p.add_argument("--note", default="too thin to support a grounded question")
    p.add_argument("--force", action="store_true",
                   help="claim page-id directly, ignoring queue order - for a worker "
                        "assigned an explicit, disjoint slice of pages")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.out_dir:
        cfg.output.dir = args.out_dir
    studio = Studio.open(cfg)

    if args.command == "peek":
        view = studio.peek()
        if view is None:
            print(json.dumps({"done": True}))
            return 0
        print(json.dumps({
            "page_id": view.page_id, "text": view.text, "references": view.references,
            "chars": view.chars, "source": view.source, "remaining": studio.remaining(),
        }, indent=2, ensure_ascii=False))
        return 0

    if args.command == "get":
        if not args.page_id:
            p.error("get needs --page-id")
        view = studio.get(args.page_id)
        print(json.dumps({
            "page_id": view.page_id, "text": view.text, "references": view.references,
            "chars": view.chars, "source": view.source,
        }, indent=2, ensure_ascii=False))
        return 0

    if args.command == "submit":
        if not args.page_id or not args.pairs_file:
            p.error("submit needs --page-id and --pairs-file")
        pairs = json.loads(Path(args.pairs_file).read_text(encoding="utf-8"))
        result = studio.submit(args.page_id, pairs, force=args.force)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "skip":
        if not args.page_id:
            p.error("skip needs --page-id")
        studio.skip(args.page_id, args.note, force=args.force)
        print(json.dumps({"remaining": studio.remaining()}))
        return 0

    if args.command == "status":
        print(json.dumps(studio.status(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The rollout dataset row, and the JSON lines it is stored as.

One row is one environment step plus everything a later reasoning pass needs
to judge it without re-running the episode: the grid state the model saw
(text and numeric), the menu it chose from, its full generation, which
action it picked, and what happened (reward, legality, the resulting done
flag). Nothing here scores the decision — that is deliberately left for a
judge applied afterward, against this log, not computed live.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class StepRecord:
    episode_id: str
    step: int
    env_name: str
    observation_summary: str
    observation: dict[str, Any]
    menu: list[dict[str, Any]]
    raw_generation: str
    reasoning: str
    answer: str
    chosen_index: int
    chosen_action: dict[str, Any]
    fallback_used: bool
    reward: float
    cumulative_reward: float
    done: bool
    is_illegal: bool
    is_ambiguous: bool
    exception: str = ""

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def append_steps(path: str | Path, records: Iterable[StepRecord]) -> int:
    """Append and fsync, so the file on disk is always complete to a line —
    a rollout killed mid-episode costs partial data, never corrupt data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.as_json(), ensure_ascii=False) + "\n")
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count


def read_steps(path: str | Path) -> Iterator[StepRecord]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield StepRecord(**json.loads(line))
            except (json.JSONDecodeError, TypeError):
                continue


def done_episodes(path: str | Path) -> set[str]:
    """Episode ids already present on disk, so a resumed run doesn't repeat
    episodes that already completed — same idea as castor.rag's done_pages."""
    return {r.episode_id for r in read_steps(path)}

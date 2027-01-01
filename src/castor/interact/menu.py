"""The candidate-action menu offered to the model each step.

Grid2op's action space is combinatorial; no model reads a raw encoded action
reliably. Instead a small pool of concrete, human-readable candidate actions
is built once per environment (independent of any particular state: these
are bus/line configurations, not functions of rho), and a fresh subset is
sampled from it each step. The model always picks by menu index, never by
describing an action in free text, so decoding its choice back to a
grid2op.Action is exact.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .config import MenuConfig


@dataclass
class MenuItem:
    description: str
    action: Any
    serializable: dict[str, Any]


def _menu_item(action: Any) -> MenuItem:
    return MenuItem(
        description=str(action).strip(),
        action=action,
        serializable=action.as_serializable_dict(),
    )


def build_action_pool(action_space: Any, cfg: MenuConfig) -> list[MenuItem]:
    """Do-nothing at index 0, then whatever unitary candidates are enabled.

    Built once per environment and reused across every episode and step —
    the pool doesn't depend on grid state, only on grid topology.
    """
    pool = [_menu_item(action_space({}))]

    candidates: list[Any] = []
    if cfg.include_topology_set:
        candidates += action_space.get_all_unitary_topologies_set(action_space)
    if cfg.include_line_set:
        candidates += action_space.get_all_unitary_line_set(action_space)

    if cfg.max_pool_size and len(candidates) > cfg.max_pool_size:
        candidates = random.Random(cfg.seed).sample(candidates, cfg.max_pool_size)

    pool.extend(_menu_item(a) for a in candidates)
    return pool


def sample_menu(pool: list[MenuItem], size: int, rng: random.Random) -> list[MenuItem]:
    """Do-nothing always present at index 0; the rest is a fresh random
    sample from the pool, so the model sees a different slice of the action
    space each step instead of memorising one fixed menu."""
    do_nothing, rest = pool[0], pool[1:]
    k = min(max(size - 1, 0), len(rest))
    chosen = rng.sample(rest, k) if k else []
    return [do_nothing] + chosen

"""The model's turn: render the menu, generate, decode the menu index.

Reuses castor.train's chat rendering and generation so the rollout prompts
the exact same way the model was fine-tuned: same chat template, same
<reasoning> convention, same generate_one() call the eval stage uses.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from castor.train.eval_sft import generate_one, load_for_eval, parse_generation

from .config import ModelConfig
from .menu import MenuItem

__all__ = ["Decision", "build_messages", "decide", "load_for_eval", "RandomPolicy"]

_ACTION_RE = re.compile(r"action\s*:?\s*#?\s*(\d+)", re.IGNORECASE)


@dataclass
class Decision:
    raw: str
    reasoning: str
    answer: str
    chosen_index: int
    fallback_used: bool


def build_messages(cfg: ModelConfig, observation_text: str, menu: list[MenuItem]) -> list[dict[str, str]]:
    menu_text = "\n".join(f"{i}. {item.description}" for i, item in enumerate(menu))
    user_content = (
        f"Grid state:\n{observation_text}\n\n"
        f"Candidate actions:\n{menu_text}\n\n"
        f"Pick the single best action to reduce overload risk. End your reply "
        f"with exactly one line: ACTION: <index>."
    )
    return [
        {"role": "system", "content": cfg.system_prompt},
        {"role": "user", "content": user_content},
    ]


def _parse_choice(raw: str, answer: str, n_menu: int) -> tuple[int, bool]:
    match = _ACTION_RE.search(answer) or _ACTION_RE.search(raw)
    if not match:
        return 0, True
    idx = int(match.group(1))
    if not (0 <= idx < n_menu):
        return 0, True
    return idx, False


def decide(model: Any, tokenizer: Any, cfg: ModelConfig,
           observation_text: str, menu: list[MenuItem]) -> Decision:
    messages = build_messages(cfg, observation_text, menu)
    raw = generate_one(model, tokenizer, messages, cfg.max_new_tokens, cfg.do_sample, cfg.temperature)
    reasoning, answer = parse_generation(raw, cfg.reasoning_open, cfg.reasoning_close)
    chosen_index, fallback_used = _parse_choice(raw, answer, len(menu))
    return Decision(raw=raw, reasoning=reasoning, answer=answer,
                     chosen_index=chosen_index, fallback_used=fallback_used)


class RandomPolicy:
    """No model loaded: uniform random menu choice, for --dry-run wiring
    checks and for generating a cheap baseline slice of the dataset."""

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def decide(self, observation_text: str, menu: list[MenuItem]) -> Decision:
        idx = self._rng.randrange(len(menu))
        return Decision(raw="", reasoning="", answer=f"ACTION: {idx}",
                         chosen_index=idx, fallback_used=False)

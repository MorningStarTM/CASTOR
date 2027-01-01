"""Configuration for model-in-the-loop grid2op rollouts.

Same pattern as castor.rag.config and castor.train.config: every literal
lives in configs/interact/rollout.yaml, the dataclasses here just give that
file a shape that fails loudly on a misspelled key.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    name: str = "l2rpn_case14_sandbox"
    # grid2op's small bundled environment, no download needed. Set false for
    # a real (downloaded) environment.
    test: bool = True
    seed: int = 0
    # One chronic (grid2op's term for a scenario) is one episode here, picked
    # with env.set_id rather than left to env.reset's own sampling, so a run
    # covers every chronic exactly once instead of a random, possibly
    # repeating or incomplete, subset of them. start_chronic/end_chronic slice
    # which chronics this run covers; end_chronic null means every chronic
    # from start_chronic to the last one the environment has.
    start_chronic: int = 0
    end_chronic: int | None = None
    # A game-over before the chronic's own duration is up does not end the
    # episode here: the same chronic is resumed from the step it crashed at
    # (env.fast_forward_chronics), so the whole chronic still gets covered
    # rather than being cut short by one bad action. null means run each
    # chronic for its own env.max_episode_duration(); set this only to cap a
    # quick test run shorter than that.
    max_steps_per_episode: int | None = None


@dataclass
class MenuConfig:
    # Candidate actions offered per step, do-nothing included.
    size: int = 6
    include_topology_set: bool = True
    include_line_set: bool = True
    # The candidate pool (built once per env, independent of the episode) is
    # capped here before per-step sampling, so a large grid's combinatorial
    # action set doesn't all need holding at once.
    max_pool_size: int = 300
    seed: int = 0


@dataclass
class ModelConfig:
    # A local directory or HF Hub id: a merged checkpoint on its own, or the
    # base model when adapter_path is also set.
    path: str = ""
    adapter_path: str = ""
    trust_remote_code: bool = False
    system_prompt: str = (
        "You control substation topology in a power grid to prevent "
        "overloads and cascading failures. You are shown the current grid "
        "state and a numbered menu of candidate actions. Think inside "
        "<reasoning> tags about which action best reduces overload risk, "
        "then end your reply with exactly one line: ACTION: <index>."
    )
    reasoning_open: str = "<reasoning>"
    reasoning_close: str = "</reasoning>"
    max_new_tokens: int = 300
    do_sample: bool = False
    temperature: float = 0.7


@dataclass
class OutputConfig:
    dir: str = "data/interact"
    steps_file: str = "steps.jsonl"


@dataclass
class InteractConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    menu: MenuConfig = field(default_factory=MenuConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> list[str]:
        warnings: list[str] = []
        if not self.model.path:
            warnings.append("model.path is empty: pass --model or set it in the config file "
                             "(only needed for a real run, not --dry-run)")
        if self.menu.size < 1:
            warnings.append("menu.size must be at least 1 (do-nothing alone)")
        if self.env.start_chronic < 0:
            warnings.append("env.start_chronic must be at least 0")
        if self.env.end_chronic is not None and self.env.end_chronic <= self.env.start_chronic:
            warnings.append("env.end_chronic must be greater than env.start_chronic")
        if self.env.max_steps_per_episode is not None and self.env.max_steps_per_episode < 1:
            warnings.append("env.max_steps_per_episode must be at least 1 when set")
        return warnings


_SECTIONS = {f.name: f.type for f in dataclasses.fields(InteractConfig)}
_CLASSES = {
    "env": EnvConfig, "menu": MenuConfig, "model": ModelConfig, "output": OutputConfig,
}


def _build(name: str, raw: dict[str, Any]) -> Any:
    cls = _CLASSES[name]
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"interact config: unknown key(s) {sorted(unknown)} under '{name}'")
    return cls(**raw)


def load_config(path: str | Path) -> InteractConfig:
    """Read rollout.yaml into an InteractConfig, rejecting keys the code does not read."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"interact config: unknown section(s) {sorted(unknown)} in {path}")
    return InteractConfig(**{name: _build(name, raw[name] or {}) for name in raw})

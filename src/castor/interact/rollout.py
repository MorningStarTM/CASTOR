"""Drives full-chronic coverage: one episode per chronic, every step logged.

The episode/coverage mechanism follows E:\\github_clone\\Dreamer-V3's
dreamer/data_generation/generate.py (topology_data_generation): a chronic is
picked deterministically with env.set_id rather than left to env.reset's own
sampling, so a run covers every chronic exactly once instead of a random,
possibly repeating or incomplete, subset. Each chronic runs for its own
env.max_episode_duration(); a game-over before that duration is up does not
end the episode — the same chronic is resumed from the step it crashed at
with env.fast_forward_chronics(i - 1), so the rest of the chronic still gets
covered rather than being cut short by one bad action. A transient grid2op
exception (no forecast available, an illegal simulate, ...) is recovered the
same way: reset, fast-forward back to where it was, keep going.

Every step is appended (with fsync) as it happens, so a killed run costs
only the steps after the last one written, and the data is always valid
JSONL to read back, never a half-written line.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .agent import Decision, RandomPolicy, decide, load_for_eval
from .config import InteractConfig
from .menu import build_action_pool, sample_menu
from .observation import describe_observation, observation_payload
from .schema import StepRecord, append_steps, done_episodes


def _menu_payload(menu) -> list[dict[str, Any]]:
    return [{"index": i, "description": m.description, "action": m.serializable}
            for i, m in enumerate(menu)]


def _decide(policy: Any, cfg: InteractConfig, observation_text: str, menu) -> Decision:
    if isinstance(policy, RandomPolicy):
        return policy.decide(observation_text, menu)
    model, tokenizer = policy
    return decide(model, tokenizer, cfg.model, observation_text, menu)


def run_chronic(
    env: Any, chronic_id: int, pool, policy: Any, cfg: InteractConfig,
    out_path: Path, rng: random.Random,
) -> dict[str, int | float]:
    """One episode = one grid2op chronic, run to its own full duration.

    i is the step index within the chronic, not within this function call:
    on a game-over it keeps counting from where the chronic was, across the
    reset-and-fast-forward, exactly as Dreamer-V3's generator does.
    """
    from grid2op.Exceptions import Grid2OpException

    episode_id = f"ep-{chronic_id:05d}"

    env.set_id(chronic_id)
    obs = env.reset()
    duration = cfg.env.max_steps_per_episode or env.max_episode_duration()

    cumulative_reward = 0.0
    n_fallback = 0
    n_illegal = 0
    n_recovered = 0
    n_logged = 0

    i = 0
    while i < duration:
        try:
            menu = sample_menu(pool, cfg.menu.size, rng)
            observation_text = describe_observation(obs)
            decision = _decide(policy, cfg, observation_text, menu)

            action = menu[decision.chosen_index].action
            next_obs, reward, done, info = env.step(action)
            cumulative_reward += reward

            exception = info.get("exception") or []
            record = StepRecord(
                episode_id=episode_id,
                step=i,
                env_name=cfg.env.name,
                observation_summary=observation_text,
                observation=observation_payload(obs),
                menu=_menu_payload(menu),
                raw_generation=decision.raw,
                reasoning=decision.reasoning,
                answer=decision.answer,
                chosen_index=decision.chosen_index,
                chosen_action=menu[decision.chosen_index].serializable,
                fallback_used=decision.fallback_used,
                reward=float(reward),
                cumulative_reward=float(cumulative_reward),
                done=bool(done),
                is_illegal=bool(info.get("is_illegal", False)),
                is_ambiguous=bool(info.get("is_ambiguous", False)),
                exception=str(exception[0]) if exception else "",
            )
            append_steps(out_path, [record])

            n_fallback += int(decision.fallback_used)
            n_illegal += int(record.is_illegal)
            n_logged += 1
            obs = next_obs
            i += 1

            if done and i < duration:
                # Game over before the chronic's own duration is up: resume
                # the same chronic where it crashed instead of ending the
                # episode, so the rest of it still gets covered.
                env.set_id(chronic_id)
                obs = env.reset()
                env.fast_forward_chronics(i - 1)
                n_recovered += 1

        except Grid2OpException:
            # A transient fault (no forecast available, an illegal simulate,
            # ...), not a reason to lose the rest of the chronic: reset and
            # fast-forward back to where it was, keep going.
            env.set_id(chronic_id)
            obs = env.reset()
            env.fast_forward_chronics(max(i - 1, 0))
            n_recovered += 1
            continue

    return {
        "steps": n_logged,
        "fallbacks": n_fallback,
        "illegal": n_illegal,
        "recovered": n_recovered,
        "final_reward": cumulative_reward,
    }


def run(cfg: InteractConfig, use_model: bool = True) -> dict[str, Any]:
    import grid2op

    env = grid2op.make(cfg.env.name, test=cfg.env.test)
    try:
        pool = build_action_pool(env.action_space, cfg.menu)

        out_path = Path(cfg.output.dir) / cfg.output.steps_file
        already_done = done_episodes(out_path)

        if use_model:
            policy = load_for_eval(cfg.model.path, cfg.model.adapter_path or None,
                                    cfg.model.trust_remote_code)
        else:
            policy = RandomPolicy(cfg.menu.seed)

        rng = random.Random(cfg.menu.seed)
        n_chronics = len(env.chronics_handler.subpaths)
        end_chronic = cfg.env.end_chronic if cfg.env.end_chronic is not None else n_chronics

        totals = {"episodes": 0, "steps": 0, "fallbacks": 0, "illegal": 0,
                  "recovered": 0, "reward_sum": 0.0, "skipped_already_done": 0}

        for chronic_id in range(cfg.env.start_chronic, end_chronic):
            episode_id = f"ep-{chronic_id:05d}"
            if episode_id in already_done:
                totals["skipped_already_done"] += 1
                continue

            stats = run_chronic(env, chronic_id, pool, policy, cfg, out_path, rng)
            totals["episodes"] += 1
            totals["steps"] += stats["steps"]
            totals["fallbacks"] += stats["fallbacks"]
            totals["illegal"] += stats["illegal"]
            totals["recovered"] += stats["recovered"]
            totals["reward_sum"] += stats["final_reward"]

        totals["mean_reward_per_episode"] = totals["reward_sum"] / max(1, totals["episodes"])
        return totals
    finally:
        env.close()

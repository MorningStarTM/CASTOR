"""Grid2op observation -> text the model reads, and a compact numeric record
of the same observation for the dataset.

Two views of one observation on purpose: the text is what the model actually
saw (so a later reasoning pass can check a claim against exactly that), the
numeric payload is what a script can recompute statistics from without
re-deriving them from prose.
"""

from __future__ import annotations

from typing import Any


def describe_observation(obs: Any) -> str:
    rho = obs.rho
    n_line = len(rho)
    overloaded = [i for i in range(n_line) if rho[i] > 1.0]
    disconnected = [i for i in range(n_line) if not obs.line_status[i]]
    top_loaded = sorted(range(n_line), key=lambda i: -rho[i])[:5]
    top_loaded_desc = ", ".join(f"line {i} (rho={rho[i]:.2f})" for i in top_loaded)

    lines = [
        f"step {int(obs.current_step)}/{int(obs.max_step)}",
        f"max line loading (rho): {float(rho.max()):.2f}, mean: {float(rho.mean()):.2f}",
        f"overloaded lines (rho > 1.0): {overloaded if overloaded else 'none'}",
        f"disconnected lines: {disconnected if disconnected else 'none'}",
        f"most loaded lines: {top_loaded_desc}",
        f"total load: {float(obs.load_p.sum()):.1f} MW, total generation: "
        f"{float(obs.gen_p.sum()):.1f} MW",
    ]
    return "\n".join(lines)


def observation_payload(obs: Any) -> dict[str, Any]:
    """A curated numeric subset, not obs.to_dict() whole: enough to recompute
    statistics or re-render the text view later, without the dataset
    carrying every redundant array grid2op's full observation exposes."""
    return {
        "step": int(obs.current_step),
        "max_step": int(obs.max_step),
        "rho": [round(float(x), 4) for x in obs.rho],
        "line_status": [bool(x) for x in obs.line_status],
        "topo_vect": [int(x) for x in obs.topo_vect],
        "load_p": [round(float(x), 3) for x in obs.load_p],
        "gen_p": [round(float(x), 3) for x in obs.gen_p],
    }

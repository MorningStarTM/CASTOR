"""Model-in-the-loop grid2op rollouts: generate data for later reasoning.

    config        YAML to dataclasses
    observation   grid2op observation -> text + numeric payload
    menu          the candidate-action menu the model picks from
    agent         prompt, generate, decode the chosen menu index
    schema        the rollout dataset row
    rollout       drives episodes, appends every step

The SFT model (from castor.train) plays grid2op through a fixed menu of
concrete candidate actions rather than free-form action text, so its choice
always decodes to an exact grid2op.Action. Every step — state, menu offered,
full generation, choice, reward, legality — is logged to
data/interact/steps.jsonl. Nothing here scores a decision: that is a
separate pass over this log, done later, once there is something to judge
the choices against (an LLM reasoning about action vs. reward, reading this
file, not re-running the episode).

Driven by configs/interact/rollout.yaml.
"""

from .config import InteractConfig, load_config
from .rollout import run
from .schema import StepRecord, read_steps

__all__ = ["InteractConfig", "load_config", "run", "StepRecord", "read_steps"]

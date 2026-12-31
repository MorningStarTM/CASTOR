"""Phase 3: supervised fine-tuning on the grid2op QA corpus.

    config    YAML to dataclasses
    dataset   corpus rows -> chat examples -> train/val split
    sft       label-masked tokenization + transformers.Trainer

Driven by configs/train/sft.yaml. Nothing here hard-codes a model path, a
schedule or a dataset location.
"""

from .config import SftConfig, load_config
from .dataset import SftExample, load_examples, split_examples
from .sft import RunStats, run

__all__ = [
    "SftConfig", "load_config",
    "SftExample", "load_examples", "split_examples",
    "RunStats", "run",
]

"""Phase 3: supervised fine-tuning on the grid2op QA corpus.

    config        YAML to dataclasses
    dataset       corpus rows -> chat examples -> train/val split
    chat_template chat rendering shared by training and eval
    sft           label-masked tokenization + transformers.Trainer
    eval_sft      score a checkpoint on the held-out split

Driven by configs/train/sft.yaml. Nothing here hard-codes a model path, a
schedule or a dataset location.
"""

from .config import SftConfig, load_config
from .dataset import SftExample, load_examples, split_examples
from .eval_sft import EvalReport, RowResult, evaluate, save_report
from .sft import RunStats, run

__all__ = [
    "SftConfig", "load_config",
    "SftExample", "load_examples", "split_examples",
    "RunStats", "run",
    "EvalReport", "RowResult", "evaluate", "save_report",
]

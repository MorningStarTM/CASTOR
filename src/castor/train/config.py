"""Configuration for the SFT stage.

Same pattern as castor.rag.config: every literal lives in
configs/train/sft.yaml, the dataclasses here just give that file a shape that
fails loudly on a misspelled key.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    # A local directory, a Hugging Face Hub id, or a path to a checkpoint
    # pulled from Kaggle — anything AutoModelForCausalLM.from_pretrained
    # accepts. Left blank in the file; the run refuses to start without one.
    path: str = ""
    trust_remote_code: bool = False
    max_seq_length: int = 2048
    # "auto" lets transformers pick from the checkpoint's own dtype.
    dtype: str = "auto"
    # e.g. "flash_attention_2"; empty lets transformers pick.
    attn_implementation: str = ""


@dataclass
class DataConfig:
    corpus_path: str = "data/rag/grid2op_qa.jsonl"
    system_prompt: str = (
        "You are CASTOR, a reasoning assistant for the grid2op power-grid "
        "simulator. Answer from what the question actually gives you; if you "
        "reason step by step, put the reasoning inside <reasoning> tags "
        "before the final answer."
    )
    reasoning_open: str = "<reasoning>"
    reasoning_close: str = "</reasoning>"
    val_fraction: float = 0.05
    seed: int = 0


@dataclass
class LoraConfig:
    enabled: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # Empty means "all-linear": every Linear peft can find. Set explicit
    # names (e.g. ["q_proj", "v_proj"]) to narrow it for a specific arch.
    target_modules: list[str] = field(default_factory=list)


@dataclass
class TrainingConfig:
    output_dir: str = "runs/sft"
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 2
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 0


@dataclass
class HubConfig:
    push_to_hub: bool = False
    repo_id: str = ""
    private: bool = True


@dataclass
class SftConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    hub: HubConfig = field(default_factory=HubConfig)

    def validate(self) -> list[str]:
        """Problems worth telling the operator about before a run starts."""
        warnings: list[str] = []
        if not self.model.path:
            warnings.append("model.path is empty: pass --model or set it in the config file")
        if not Path(self.data.corpus_path).exists():
            warnings.append(f"data.corpus_path does not exist: {self.data.corpus_path}")
        if not (0.0 <= self.data.val_fraction < 1.0):
            warnings.append("data.val_fraction must be in [0, 1)")
        if self.hub.push_to_hub and not self.hub.repo_id:
            warnings.append("hub.push_to_hub is set but hub.repo_id is empty")
        if self.training.bf16 and self.training.fp16:
            warnings.append("training.bf16 and training.fp16 are both set; bf16 wins")
        return warnings


_SECTIONS = {f.name: f.type for f in dataclasses.fields(SftConfig)}
_CLASSES = {
    "model": ModelConfig, "data": DataConfig, "lora": LoraConfig,
    "training": TrainingConfig, "hub": HubConfig,
}


def _build(name: str, raw: dict[str, Any]) -> Any:
    cls = _CLASSES[name]
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"sft config: unknown key(s) {sorted(unknown)} under '{name}'")
    return cls(**raw)


def load_config(path: str | Path) -> SftConfig:
    """Read sft.yaml into an SftConfig, rejecting keys the code does not read."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"sft config: unknown section(s) {sorted(unknown)} in {path}")
    return SftConfig(**{name: _build(name, raw[name] or {}) for name in raw})

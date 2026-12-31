"""Stage 3: supervised fine-tuning on the grid2op QA corpus.

Uses transformers.Trainer, not a hand-rolled loop: AutoModelForCausalLM /
AutoTokenizer load whatever is at model.path (a local directory, a Hugging
Face Hub id, or a Kaggle checkpoint pulled onto disk), peft wraps it in LoRA
when enabled, and Trainer drives the optimizer, schedule and checkpointing.

The one piece every "use an HF Trainer" setup still has to get right by hand
is label masking: a chat example is tokenized whole, then everything up to
and including the assistant turn's header is set to -100 so the loss is
computed only on the assistant's own tokens, never on the prompt it was
given.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LoraConfig, ModelConfig, SftConfig
from .dataset import SftExample, load_examples, split_examples


@dataclass
class RunStats:
    n_total: int
    n_train: int
    n_val: int
    n_dropped_too_long: int
    trainable_params: int
    total_params: int


def _render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Chat template if the tokenizer has one, a plain fallback otherwise.

    The fallback's add_generation_prompt output must be a literal prefix of
    its own non-prompt rendering (header, then content) so that tokenizing
    the two separately and using the prompt's token count as the label-mask
    boundary is valid. The same property holds for most HF chat templates,
    which is why this trick is standard for Trainer-based SFT rather than
    something only trl's formatter can do.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def tokenize_examples(
    tokenizer: Any, examples: list[SftExample], max_seq_length: int
) -> tuple[list[dict[str, list[int]]], int]:
    """Chat examples -> {input_ids, labels}, dropping any over max_seq_length.

    Truncating instead of dropping would risk cutting off the answer itself
    and training the model to stop mid-sentence; dropping costs a few rows
    instead of teaching a bad habit.
    """
    tokenized: list[dict[str, list[int]]] = []
    n_dropped = 0
    eos_id = tokenizer.eos_token_id
    for example in examples:
        full_text = _render_chat(tokenizer, example.messages, add_generation_prompt=False)
        prompt_text = _render_chat(tokenizer, example.messages[:-1], add_generation_prompt=True)
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
            full_ids = full_ids + [eos_id]
        if len(full_ids) > max_seq_length:
            n_dropped += 1
            continue
        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(full_ids))
        for i in range(prompt_len):
            labels[i] = -100
        tokenized.append({"input_ids": full_ids, "labels": labels})
    return tokenized, n_dropped


class _TorchDataset:
    """Thin wrapper so Trainer gets __len__/__getitem__ without a datasets
    dependency: tokenization already happened, there is nothing left for
    datasets' Arrow backend to buy here."""

    def __init__(self, rows: list[dict[str, list[int]]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.rows[idx]


class _PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_model_and_tokenizer(cfg: ModelConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not cfg.path:
        raise ValueError("model.path is empty: pass --model or set it in the config file")

    tokenizer = AutoTokenizer.from_pretrained(cfg.path, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "trust_remote_code": cfg.trust_remote_code,
        "torch_dtype": cfg.dtype if cfg.dtype == "auto" else getattr(torch, cfg.dtype),
    }
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(cfg.path, **kwargs)
    return model, tokenizer


def apply_lora(model: Any, cfg: LoraConfig) -> Any:
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model

    peft_cfg = PeftLoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules or "all-linear",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_cfg)


def _param_counts(model: Any) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def _training_args(cfg: SftConfig):
    """Build TrainingArguments defensively against installs where a kwarg has
    been renamed or dropped between transformers versions (warmup_ratio vs.
    nothing, eval_strategy vs. evaluation_strategy, ...). Rather than pin to
    one version's exact signature, this introspects whatever is actually
    installed and only passes what it accepts, warning about the rest."""
    import inspect

    from transformers import TrainingArguments

    t = cfg.training
    eval_enabled = cfg.data.val_fraction > 0

    kwargs: dict[str, Any] = dict(
        output_dir=t.output_dir,
        num_train_epochs=t.num_train_epochs,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_ratio=t.warmup_ratio,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        logging_steps=t.logging_steps,
        eval_steps=t.eval_steps,
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        bf16=t.bf16,
        fp16=t.fp16,
        gradient_checkpointing=t.gradient_checkpointing,
        seed=t.seed,
        report_to=[],
        push_to_hub=cfg.hub.push_to_hub,
        hub_model_id=cfg.hub.repo_id or None,
        hub_private_repo=cfg.hub.private,
        remove_unused_columns=False,
    )

    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" in accepted:
        kwargs["eval_strategy"] = "steps" if eval_enabled else "no"
    elif "evaluation_strategy" in accepted:
        kwargs["evaluation_strategy"] = "steps" if eval_enabled else "no"

    dropped = sorted(k for k in kwargs if k not in accepted)
    for k in dropped:
        kwargs.pop(k)
    if dropped:
        print(f"warning: this transformers install's TrainingArguments does not "
              f"accept {dropped} — dropping them and using its defaults instead")
    return TrainingArguments(**kwargs)


def run(cfg: SftConfig, resume_from_checkpoint: str | None = None) -> RunStats:
    warnings = cfg.validate()
    if any("model.path is empty" in w or "does not exist" in w for w in warnings):
        raise ValueError("config not runnable: " + "; ".join(warnings))

    examples = load_examples(cfg.data)
    if not examples:
        raise ValueError(f"no passing rows in {cfg.data.corpus_path}")
    train_examples, val_examples = split_examples(examples, cfg.data.val_fraction, cfg.data.seed)

    model, tokenizer = load_model_and_tokenizer(cfg.model)
    if cfg.lora.enabled:
        model = apply_lora(model, cfg.lora)
        model.print_trainable_parameters()
    if cfg.training.gradient_checkpointing:
        model.config.use_cache = False

    train_rows, n_dropped_train = tokenize_examples(tokenizer, train_examples, cfg.model.max_seq_length)
    val_rows, n_dropped_val = tokenize_examples(tokenizer, val_examples, cfg.model.max_seq_length)
    if not train_rows:
        raise ValueError(
            f"every training example exceeded max_seq_length={cfg.model.max_seq_length}")

    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=_training_args(cfg),
        train_dataset=_TorchDataset(train_rows),
        eval_dataset=_TorchDataset(val_rows) if val_rows else None,
        data_collator=_PadCollator(tokenizer.pad_token_id),
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    Path(cfg.training.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(cfg.training.output_dir)
    tokenizer.save_pretrained(cfg.training.output_dir)
    if cfg.hub.push_to_hub:
        trainer.push_to_hub()

    trainable, total = _param_counts(model)
    return RunStats(
        n_total=len(examples),
        n_train=len(train_rows),
        n_val=len(val_rows),
        n_dropped_too_long=n_dropped_train + n_dropped_val,
        trainable_params=trainable,
        total_params=total,
    )

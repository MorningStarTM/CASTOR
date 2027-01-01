"""Stage 4: score a fine-tuned checkpoint against the held-out QA split.

Held out the same way training held it out: load_examples + split_examples
with the same data.seed and data.val_fraction from sft.yaml. No separate
held-out file to keep in sync — whatever the model trained on and what this
evaluates are a deterministic function of one config.

Two metrics per row, both computed only on the final answer (the part after
</reasoning>, or the whole reply if the row has no reasoning): exact match
after light normalisation, and token-level F1 for partial credit on answers
that are numbers-in-a-sentence rather than single words. Neither metric
checks whether the reasoning trace itself makes sense — that needs a judge,
which is exactly the thing this project dropped along with OpenRouter.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .chat_template import render_chat
from .config import SftConfig
from .dataset import SftExample, load_examples, split_examples


@dataclass
class RowResult:
    page: str
    question: str
    gold_answer: str
    gold_reasoning: str
    reasoning_depth: int
    grounding: str
    generated_raw: str
    generated_answer: str
    generated_reasoning: str
    exact_match: bool
    f1: float


@dataclass
class EvalReport:
    n: int
    exact_match_rate: float
    mean_f1: float
    by_depth: dict[Any, dict[str, float]] = field(default_factory=dict)
    by_grounding: dict[str, dict[str, float]] = field(default_factory=dict)
    rows: list[RowResult] = field(default_factory=list)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = _normalise(pred).split()
    gold_tokens = _normalise(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_generation(text: str, reasoning_open: str, reasoning_close: str) -> tuple[str, str]:
    """Inverse of QARow.as_chat: pull the reasoning block back out if the
    model produced one, leaving the final answer on its own."""
    if reasoning_open in text and reasoning_close in text:
        start = text.index(reasoning_open) + len(reasoning_open)
        end = text.index(reasoning_close)
        reasoning = text[start:end].strip()
        answer = text[end + len(reasoning_close):].strip()
        return reasoning, answer
    return "", text.strip()


def load_for_eval(model_path: str, adapter_path: str | None = None, trust_remote_code: bool = False):
    """model_path is anything AutoModelForCausalLM.from_pretrained accepts:
    a merged local/Hub checkpoint on its own, or the base model paired with
    adapter_path for an unmerged LoRA run."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path or model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype="auto", trust_remote_code=trust_remote_code)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_one(
    model: Any, tokenizer: Any, prompt_messages: list[dict[str, str]],
    max_new_tokens: int = 256, do_sample: bool = False, temperature: float = 0.0,
) -> str:
    import torch

    prompt = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        do_sample=do_sample,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def evaluate(
    cfg: SftConfig,
    model_path: str,
    adapter_path: str | None = None,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.0,
    limit: int | None = None,
    on_row: Any = None,
) -> EvalReport:
    """on_row, if given, is called after each row is scored — (index, total,
    RowResult) -> None — so a long run can report progress."""
    examples = load_examples(cfg.data)
    if not examples:
        raise ValueError(f"no passing rows in {cfg.data.corpus_path}")
    _, val_examples = split_examples(examples, cfg.data.val_fraction, cfg.data.seed)
    if limit is not None:
        val_examples = val_examples[:limit]
    if not val_examples:
        raise ValueError("val split is empty: raise data.val_fraction or pass more rows")

    model, tokenizer = load_for_eval(model_path, adapter_path, cfg.model.trust_remote_code)

    rows: list[RowResult] = []
    for i, ex in enumerate(val_examples):
        prompt_messages = ex.messages[:-1]  # everything but the gold assistant turn
        raw = generate_one(model, tokenizer, prompt_messages, max_new_tokens, do_sample, temperature)
        reasoning, answer = parse_generation(raw, cfg.data.reasoning_open, cfg.data.reasoning_close)
        result = RowResult(
            page=ex.page, question=ex.question, gold_answer=ex.answer,
            gold_reasoning=ex.reasoning, reasoning_depth=ex.reasoning_depth,
            grounding=ex.grounding, generated_raw=raw, generated_answer=answer,
            generated_reasoning=reasoning,
            exact_match=_normalise(answer) == _normalise(ex.answer),
            f1=token_f1(answer, ex.answer),
        )
        rows.append(result)
        if on_row:
            on_row(i, len(val_examples), result)

    return _summarise(rows)


def _bucket_stats(rows: list[RowResult]) -> dict[str, float]:
    n = len(rows)
    return {
        "n": n,
        "exact_match_rate": sum(r.exact_match for r in rows) / n,
        "mean_f1": sum(r.f1 for r in rows) / n,
    }


def _summarise(rows: list[RowResult]) -> EvalReport:
    by_depth = {
        depth: _bucket_stats([r for r in rows if r.reasoning_depth == depth])
        for depth in sorted({r.reasoning_depth for r in rows})
    }
    by_grounding = {
        grounding: _bucket_stats([r for r in rows if r.grounding == grounding])
        for grounding in sorted({r.grounding for r in rows})
    }
    overall = _bucket_stats(rows)
    return EvalReport(
        n=overall["n"], exact_match_rate=overall["exact_match_rate"],
        mean_f1=overall["mean_f1"], by_depth=by_depth, by_grounding=by_grounding, rows=rows,
    )


def save_report(report: EvalReport, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": report.n,
        "exact_match_rate": report.exact_match_rate,
        "mean_f1": report.mean_f1,
        "by_depth": report.by_depth,
        "by_grounding": report.by_grounding,
        "rows": [asdict(r) for r in report.rows],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

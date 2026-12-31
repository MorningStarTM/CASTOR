"""The QA corpus as chat examples.

Reuses QARow.as_chat() from castor.rag.schema: a row with reasoning trains
as question -> <reasoning>...</reasoning> -> answer, a row without trains as
a plain question -> answer. Rows that didn't pass verification are dropped
here, not upstream, so the corpus on disk keeps stating its own error rate.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from castor.rag.schema import read_rows

from .config import DataConfig


@dataclass
class SftExample:
    page: str
    messages: list[dict[str, str]]


def load_examples(cfg: DataConfig) -> list[SftExample]:
    """Passing rows from corpus_path, as chat examples. Order as read."""
    examples: list[SftExample] = []
    for row in read_rows(cfg.corpus_path):
        if not row.passed:
            continue
        chat = row.as_chat(cfg.system_prompt, cfg.reasoning_open, cfg.reasoning_close)
        examples.append(SftExample(page=row.page, messages=chat["messages"]))
    return examples


def split_examples(
    examples: list[SftExample], val_fraction: float, seed: int
) -> tuple[list[SftExample], list[SftExample]]:
    """A seeded random split, not a held-out-by-page split.

    The leak audit in castor.rag already keeps held-out environments out of
    the corpus; this split is only about an honest training curve, not about
    preventing simulator leakage.
    """
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    n_val = round(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]


def to_hf_dataset(examples: list[SftExample]):
    """list[SftExample] -> datasets.Dataset with a single "messages" column."""
    from datasets import Dataset

    return Dataset.from_list([{"messages": e.messages} for e in examples])

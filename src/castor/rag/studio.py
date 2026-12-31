"""Stage 3-7, driven by whoever is calling the MCP tools instead of by an API.

The OpenRouter teacher and judge are gone from this path entirely: no
client.py, no bundling, no fallback chain, no daily allowance. One page at a
time is handed to the caller as plain text, the caller (a model reasoning
over it directly, in a chat turn) writes the pairs, and this module does the
one check that does not need a second model: does the quoted span actually
appear in what the caller was shown.

What this does NOT do is entailment or reasoning verification. Those checks
exist specifically because a model grading its own output agrees with itself,
so the fix is a different model family, not a better prompt. Skipping that
check is a deliberate, disclosed trade: every row from this path is written
and span-checked by the same party, and the "verifier" field on each row
records that plainly rather than naming a model that never looked at it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import augment as augment_stage
from . import index as index_stage
from . import pages as pages_stage
from .config import RagConfig
from .schema import (
    FAIL_SPAN, PASS, PageRecord, QARow, SPAN_NONE, append_pages, append_rows,
    done_pages, make_id, next_row_number,
)
from .verify import span_match

# The only entry from prompts.yaml this path needs: how a resolved reference,
# an external name, and "nothing resolved" render in the prompt a caller
# reads. Generation and verification prompts are not needed - there is no
# second request to build one for.
_REFERENCE_TEMPLATES = {
    "reference_entry": "--- {name} ---\n{text}\n",
    "reference_external": "--- {name} (EXTERNAL - name only, do not describe) ---\n",
    "reference_none": "(no resolved references for this page)",
}

# Written to QARow.verifier on every row this path produces, so a reader of
# the corpus can tell at a glance which rows never had an independent judge.
SELF_ATTESTED = "self-attested (no independent verifier)"


@dataclass
class PageView:
    page_id: str
    text: str
    references: str
    chars: int
    source: str
    resolved_refs: list[str] = field(default_factory=list)


@dataclass
class Studio:
    """One open session over the page queue. Lives for as long as the MCP
    server process does; the queue and the output files are the only state
    that must survive a restart, and both are read back from disk."""

    cfg: RagConfig
    by_id: dict[str, Any]
    index: Any
    order: list[str]
    total_pages: int = 0
    cursor: int = 0
    row_number: int = 0
    _augmented_cache: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(cls, cfg: RagConfig) -> "Studio":
        root = pages_stage.locate_package(cfg.source.package)
        all_pages = pages_stage.build(cfg.pages, cfg.source)
        index = index_stage.build(cfg.index, cfg.source, root)
        done = done_pages(cfg.output.pages_path)
        order = [p.id for p in all_pages if p.id not in done]
        return cls(cfg=cfg, by_id={p.id: p for p in all_pages}, index=index,
                   order=order, total_pages=len(all_pages),
                   row_number=next_row_number(cfg.output.corpus_path))

    def _augmented(self, page_id: str):
        if page_id not in self._augmented_cache:
            page = self.by_id[page_id]
            self._augmented_cache[page_id] = augment_stage.augment(
                page, self.index, self.cfg.augment, _REFERENCE_TEMPLATES,
                self.cfg.index.bare_fallback_for_qualified)
        return self._augmented_cache[page_id]

    def remaining(self) -> int:
        return max(0, len(self.order) - self.cursor)

    def peek(self) -> PageView | None:
        """The next unclaimed page. Does not advance the queue: calling this
        twice without submitting shows the same page, so a caller that reads
        before deciding how many pairs to write does not skip anything."""
        if self.cursor >= len(self.order):
            return None
        page_id = self.order[self.cursor]
        page = self.by_id[page_id]
        augmented = self._augmented(page_id)
        return PageView(page_id=page.id, text=page.text, references=augmented.references,
                        chars=page.chars, source=page.source, resolved_refs=augmented.refs)

    def get(self, page_id: str) -> PageView:
        """A specific page by id, regardless of queue position.

        For a caller that owns a pre-agreed slice of the page list (several
        parallel workers splitting the corpus, each assigned disjoint page
        ids up front) rather than pulling from the shared cursor. Safe
        precisely because the assignment is disjoint: two workers never call
        this with the same id, so there is nothing here that needs a lock.
        """
        if page_id not in self.by_id:
            raise ValueError(f"no such page: {page_id!r}")
        page = self.by_id[page_id]
        augmented = self._augmented(page_id)
        return PageView(page_id=page.id, text=page.text, references=augmented.references,
                        chars=page.chars, source=page.source, resolved_refs=augmented.refs)

    def skip(self, page_id: str, note: str, force: bool = False) -> None:
        """Mark a page done with nothing written: it was read and judged too
        thin, not merely not-yet-attempted. Must match the page currently at
        the front of the queue - skipping by id, not by position, so a stale
        caller cannot skip the wrong page. force=True skips that check, for a
        caller using get() against an explicitly assigned slice instead of
        the shared queue."""
        if not force:
            self._advance(page_id)
        append_pages(self.cfg.output.pages_path,
                    [PageRecord(id=page_id, chars=self.by_id[page_id].chars, note=note)])

    def submit(self, page_id: str, pairs: list[dict[str, Any]], force: bool = False) -> dict[str, Any]:
        """Write pairs for the page at the front of the queue, or for any
        page_id when force=True (see get()).

        Each pair must carry question, answer, support, and may carry
        reasoning, grounding, reasoning_depth. The support span is checked
        against exactly what peek()/get() returned for this page - the page
        text and its resolved references - nothing else. A pair whose span
        is not found there is written as FAIL_SPAN rather than dropped, so a
        corpus reader sees the failure rate instead of a silently smaller
        dataset.
        """
        if not force:
            self._advance(page_id)
        page = self.by_id[page_id]
        augmented = self._augmented(page_id)

        rows: list[QARow] = []
        n_pass = n_fail = 0
        for item in pairs:
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            support = str(item.get("support", "")).strip()
            if not question or not answer:
                continue
            ok, source = span_match(support, page.text, augmented.references,
                                    self.cfg.verification)
            verdict = PASS if ok else FAIL_SPAN
            n_pass += ok
            n_fail += not ok
            checks = QARow.new_checks()
            checks["span"] = ok
            self.row_number += 1
            rows.append(QARow(
                id=make_id(self.row_number),
                question=question,
                reasoning=str(item.get("reasoning", "")).strip(),
                answer=answer,
                support=support,
                grounding=str(item.get("grounding", "generative")).strip().lower(),
                reasoning_depth=int(item.get("reasoning_depth", 0) or 0),
                verdict=verdict,
                checks=checks,
                reason="" if ok else "quoted span not found in the page or its references",
                page=page.id,
                refs=augmented.refs,
                source=page.source,
                model="claude (studio)",
                verifier=SELF_ATTESTED,
                span_source=source or SPAN_NONE,
            ))

        append_rows(self.cfg.output.corpus_path, rows)
        append_pages(self.cfg.output.pages_path, [PageRecord(
            id=page_id, chars=page.chars, refs=augmented.refs,
            n_pairs=len(rows), n_pass=n_pass, n_fail=n_fail,
            note="" if rows else "no usable pairs submitted")])
        return {"written": len(rows), "pass": n_pass, "fail_span": n_fail,
               "remaining": self.remaining()}

    def _advance(self, page_id: str) -> None:
        if self.cursor >= len(self.order) or self.order[self.cursor] != page_id:
            raise ValueError(
                f"{page_id!r} is not the page currently at the front of the queue "
                f"(call peek/next_page to see which one is)")
        self.cursor += 1

    def status(self) -> dict[str, Any]:
        from .schema import summarise
        totals = summarise(self.cfg.output.corpus_path)
        totals["pages_remaining"] = self.remaining()
        totals["pages_total"] = self.total_pages
        return totals

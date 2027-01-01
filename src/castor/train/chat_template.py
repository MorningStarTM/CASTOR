"""One chat rendering, shared by training and eval.

Training needs this to find the label-mask boundary (tokenize the prompt
alone, tokenize the full example, mask the shared prefix). Eval needs the
exact same rendering to build the generation prompt. If the two diverged —
say, eval used the tokenizer's chat template but training fell back to the
plain format because the template was missing at save time — the model would
be scored on a prompt shape it was never trained on.
"""

from __future__ import annotations

from typing import Any


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Chat template if the tokenizer has one, a plain fallback otherwise.

    The fallback's add_generation_prompt output must be a literal prefix of
    its own non-prompt rendering (header, then content) so that tokenizing
    the two separately and using the prompt's token count as the label-mask
    boundary is valid. The same property holds for most HF chat templates,
    which is why this trick works for plain Trainer-based SFT and not only
    for trl's formatter.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)

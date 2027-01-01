"""The two measurements: sample from the target, then score a draft on those samples."""

from __future__ import annotations

import torch
from transformers import DynamicCache

from specdec import overlap, to_probs


@torch.inference_mode()
def sample_batch(
    target, prompt: torch.Tensor, n: int, *, max_new_tokens: int, vocab_size: int,
    temperature: float, eos_token_id: int, generator: torch.Generator,
) -> list[list[int]]:
    """Draw n continuations of one prompt. Each ends at its first EOS, which is kept."""
    cache = DynamicCache()
    feed = prompt[None].expand(n, -1)
    done = torch.zeros(n, dtype=torch.bool, device=prompt.device)
    steps = []
    for _ in range(max_new_tokens):
        logits = target(input_ids=feed, past_key_values=cache, use_cache=True).logits
        probs = to_probs(logits[:, -1, :vocab_size], temperature)
        feed = torch.multinomial(probs, 1, generator=generator)
        steps.append(feed)
        done |= feed[:, 0] == eos_token_id
        if done.all():
            break
    rows = torch.cat(steps, dim=1).tolist()
    return [r[: r.index(eos_token_id) + 1] if eos_token_id in r else r for r in rows]


@torch.inference_mode()
def score_draft(
    target, draft, prompt: torch.Tensor, new: torch.Tensor, *, vocab_size: int, temperature: float,
) -> dict:
    """Compare p and q at every position where the target chose one of the `new` tokens."""
    ids = torch.cat([prompt, new])[None, :-1]  # the last token is predicted, never read
    rows = slice(prompt.shape[0] - 1, None)
    p_logits = target(input_ids=ids, use_cache=False).logits[0, rows, :vocab_size]
    q_logits = draft(input_ids=ids, use_cache=False).logits[0, rows, :vocab_size]
    p, q = to_probs(p_logits, temperature), to_probs(q_logits, temperature)
    log_p, log_q = p.clamp_min(1e-30).log(), q.clamp_min(1e-30).log()
    return {
        "overlap": [round(x, 5) for x in overlap(p, q).tolist()],
        "top1_match": (p_logits.argmax(-1) == q_logits.argmax(-1)).int().tolist(),
        "target_entropy": float(-(p * log_p).sum(-1).mean()),
        "draft_entropy": float(-(q * log_q).sum(-1).mean()),
        "kl_target_draft": float((p * (log_p - log_q)).sum(-1).mean()),
    }

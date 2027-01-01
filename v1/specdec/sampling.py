"""The probability rules of speculative sampling, free of any model code.

p is the target distribution and q the draft distribution at the same position.
See Leviathan et al. (2023) and Chen et al. (2023).
"""

from __future__ import annotations

from typing import Optional

import torch


def to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Turn logits into probabilities. Temperature 0 gives a one-hot argmax (greedy)."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()  # half precision is too coarse for p - q
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    return torch.softmax(logits / temperature, dim=-1)


def overlap(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Probability of accepting a token drawn from q: sum(min(p, q)) = 1 - TV(p, q)."""
    return torch.minimum(p, q).sum(-1)


def residual(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Distribution of the replacement token after a rejection: normalized max(0, p - q)."""
    r = (p - q).clamp_min(0)
    mass = r.sum(-1, keepdim=True)
    # Zero mass means p == q up to rounding, where p itself is the right answer.
    return torch.where(mass > 0, r / mass.clamp_min(torch.finfo(r.dtype).tiny), p)


def verify(
    p: torch.Tensor,
    q: torch.Tensor,
    drafted: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> tuple[int, torch.Tensor]:
    """Accept a prefix of the drafted tokens, then choose the token that follows it.

    Args:
        p: target probabilities, shape (k + 1, vocab). Row i is for drafted[i];
            the last row is for the position after all k drafted tokens.
        q: draft probabilities, shape (k, vocab).
        drafted: the k drafted token ids.

    Returns:
        The number accepted, and the next token (shape (1,)). It comes from the
        residual after a rejection, or from the last row of p if all were accepted.
    """
    k = drafted.shape[0]
    if p.shape[0] != k + 1 or q.shape[0] != k:
        raise ValueError(f"need {k + 1} target rows and {k} draft rows")

    n_accepted = 0
    if k:
        index = drafted[:, None]
        u = torch.rand(k, generator=generator, device=p.device, dtype=p.dtype)
        # u < p/q, written without the division
        accepted = u * q.gather(1, index)[:, 0] < p.gather(1, index)[:, 0]
        n_accepted = int(accepted.long().cumprod(0).sum())

    dist = p[k] if n_accepted == k else residual(p[n_accepted], q[n_accepted])
    return n_accepted, torch.multinomial(dist, 1, generator=generator)

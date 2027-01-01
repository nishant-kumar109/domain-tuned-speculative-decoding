"""Autoregressive and speculative generation for one sequence, both with KV caching."""

from __future__ import annotations

import time
from typing import Optional

import torch
from transformers import DynamicCache

from .sampling import overlap, to_probs, verify
from .stats import DecodeStats


class CachedModel:
    """A causal LM plus the KV cache for the tokens it has already read."""

    def __init__(self, model, vocab_size: int, temperature: float):
        self.model = model
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.cache = DynamicCache()
        self.length = 0
        self.passes = 0

    def probs(self, tokens: torch.Tensor, last: int = 1) -> torch.Tensor:
        """Next-token distributions after each of the final `last` tokens.

        `tokens` is the whole sequence; only the part not yet cached is read.
        """
        new = tokens[self.length :]
        if new.shape[0] < last:
            raise RuntimeError("cache already covers a position whose output is needed")
        out = self.model(input_ids=new[None], past_key_values=self.cache, use_cache=True)
        self.length = tokens.shape[0]
        self.passes += 1
        return to_probs(out.logits[0, -last:, : self.vocab_size], self.temperature)

    def rollback(self, length: int) -> None:
        """Forget everything after the first `length` tokens."""
        if length < self.length:
            self.cache.crop(length)
            self.length = length


def _check_inputs(input_ids: torch.Tensor, vocab_size: int, max_new_tokens: int) -> torch.Tensor:
    if input_ids.dim() == 2 and input_ids.shape[0] == 1:
        input_ids = input_ids[0]
    if input_ids.dim() != 1 or input_ids.shape[0] == 0:
        raise ValueError("input_ids must be one non-empty sequence")
    if int(input_ids.max()) >= vocab_size:
        raise ValueError("the prompt has token ids outside the shared vocabulary")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    return input_ids


def _now(device: torch.device) -> float:
    """Wall-clock time, after waiting for queued GPU work to finish."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def autoregressive_generate(
    target,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    vocab_size: int,
    temperature: float = 1.0,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, DecodeStats]:
    """Ordinary decoding: the baseline for both output distribution and speed."""
    tokens = _check_inputs(input_ids, vocab_size, max_new_tokens)
    prompt_len = tokens.shape[0]
    model = CachedModel(target, vocab_size, temperature)
    start = _now(tokens.device)

    for _ in range(max_new_tokens):
        token = torch.multinomial(model.probs(tokens)[0], 1, generator=generator)
        tokens = torch.cat([tokens, token])
        if eos_token_id is not None and int(token) == eos_token_id:
            break

    elapsed = _now(tokens.device) - start
    new = tokens[prompt_len:]
    return new, DecodeStats(
        tokens=new.shape[0], target_passes=model.passes, elapsed_s=elapsed
    )


@torch.inference_mode()
def speculative_generate(
    target,
    draft,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    vocab_size: int,
    gamma: int = 5,
    temperature: float = 1.0,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, DecodeStats]:
    """Speculative decoding with the same output distribution as autoregressive_generate.

    `vocab_size` is the vocabulary both models share. Larger ids are removed from
    both models, here and in the baseline.
    """
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    tokens = _check_inputs(input_ids, vocab_size, max_new_tokens)
    prompt_len = tokens.shape[0]
    target_model = CachedModel(target, vocab_size, temperature)
    draft_model = CachedModel(draft, vocab_size, temperature)
    stats = DecodeStats()
    start = _now(tokens.device)

    while tokens.shape[0] - prompt_len < max_new_tokens:
        n = tokens.shape[0]
        # A round emits at most k + 1 tokens, so never draft past the limit.
        k = min(gamma, max_new_tokens - (n - prompt_len) - 1)

        candidate = tokens
        q_rows = []
        for _ in range(k):
            q_row = draft_model.probs(candidate)
            q_rows.append(q_row)
            candidate = torch.cat([candidate, torch.multinomial(q_row[0], 1, generator=generator)])

        # One target pass scores all k drafted tokens and the position after them.
        p = target_model.probs(candidate, last=k + 1)
        q = torch.cat(q_rows) if k else p[:0]
        n_accepted, next_token = verify(p, q, candidate[n:], generator)
        stats.record_round(overlap(p[:k], q).tolist(), n_accepted)

        tokens = torch.cat([candidate[: n + n_accepted], next_token])
        # Drop rejected tokens. next_token has not been read by either model yet.
        target_model.rollback(n + n_accepted)
        draft_model.rollback(n + n_accepted)

        if eos_token_id is not None:
            hits = (tokens[n:] == eos_token_id).nonzero()
            if hits.numel():
                tokens = tokens[: n + int(hits[0]) + 1]
                break

    stats.elapsed_s = _now(tokens.device) - start
    new = tokens[prompt_len:]
    stats.tokens = new.shape[0]
    stats.target_passes = target_model.passes
    stats.draft_passes = draft_model.passes
    return new, stats

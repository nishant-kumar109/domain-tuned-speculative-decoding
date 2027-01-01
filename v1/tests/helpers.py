"""Small models and exact probabilities used by the tests."""

from __future__ import annotations

import itertools
from collections import Counter
from types import SimpleNamespace

import torch
from scipy.stats import chisquare
from transformers import LlamaConfig, LlamaForCausalLM

from specdec import to_probs


class TableLM:
    """A fast fake LM whose output depends on the last two tokens and the position.

    It reads earlier tokens only from the KV cache, so a stale or misaligned cache
    changes its output and fails the distribution tests.
    """

    def __init__(self, vocab_size: int, seed: int, scale: float = 1.5):
        g = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.table = scale * torch.randn(vocab_size, vocab_size, vocab_size, generator=g).double()
        self.by_position = scale * torch.randn(3, vocab_size, generator=g).double()

    def __call__(self, input_ids, past_key_values, use_cache=True):
        new = input_ids[:, None, :, None]
        seen = past_key_values.update(new, new, 0)[0][0, 0, :, 0]
        previous = torch.cat([seen[:1], seen[:-1]])
        position = torch.arange(seen.shape[0]) % 3
        logits = self.table[previous, seen] + self.by_position[position]
        return SimpleNamespace(logits=logits[None, -input_ids.shape[1] :])


def tiny_llama(vocab_size: int, seed: int, layers: int = 2, scale: float = 1.0):
    """A randomly initialized Llama in float64, so cached and uncached results agree."""
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=None,
        eos_token_id=None,
    )
    model = LlamaForCausalLM(config).double().eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(scale)
    return model


def exact_distribution(next_probs, vocab_size: int, length: int, eos=None) -> dict:
    """Probability of every output, from next_probs(generated_tokens) -> distribution."""
    done, frontier = {}, {(): 1.0}
    for _ in range(length):
        grown = {}
        for seq, mass in frontier.items():
            dist = next_probs(seq).tolist()
            for token in range(vocab_size):
                out = done if token == eos else grown
                out[seq + (token,)] = mass * dist[token]
        frontier = grown
    return {**done, **frontier}


def table_next_probs(model: TableLM, prompt, vocab_size: int, temperature: float):
    """Next-token distribution of a TableLM, written out without any cache."""

    def next_probs(seq):
        tokens = list(prompt) + list(seq)
        last = len(tokens) - 1
        row = model.table[tokens[max(last - 1, 0)], tokens[last]] + model.by_position[last % 3]
        return to_probs(row[:vocab_size], temperature)

    return next_probs


def llama_next_probs(model, prompt, vocab_size: int, temperature: float):
    @torch.inference_mode()
    def next_probs(seq):
        ids = torch.tensor([list(prompt) + list(seq)])
        return to_probs(model(ids, use_cache=False).logits[0, -1, :vocab_size], temperature)

    return next_probs


def goodness_of_fit(samples: Counter, expected: dict, min_count: float = 5.0) -> float:
    """Chi-square p-value of samples against exact probabilities. Rare outcomes are pooled."""
    n = sum(samples.values())
    unknown = set(samples) - set(expected)
    if unknown:
        raise AssertionError(f"impossible outputs: {sorted(unknown)[:3]}")
    observed, wanted, rare_observed, rare_wanted = [], [], 0, 0.0
    for seq, mass in expected.items():
        if mass * n >= min_count:
            observed.append(samples[seq])
            wanted.append(mass * n)
        else:
            rare_observed += samples[seq]
            rare_wanted += mass * n
    if rare_wanted >= min_count or not observed:
        observed.append(rare_observed)
        wanted.append(rare_wanted)
    else:  # too little to stand alone: join the smallest cell
        i = min(range(len(wanted)), key=wanted.__getitem__)
        observed[i] += rare_observed
        wanted[i] += rare_wanted
    total = sum(wanted)
    return float(chisquare(observed, [w * n / total for w in wanted]).pvalue)


def sample_many(generate, n: int, seed: int) -> Counter:
    g = torch.Generator().manual_seed(seed)
    return Counter(tuple(generate(g)[0].tolist()) for _ in range(n))

"""Does speculative decoding sample from the target's distribution?

Each test draws many outputs and compares them with the exact probability of every
possible output. Seeds are fixed, so results are repeatable.
"""

import unittest
from unittest import mock

import torch

from specdec import autoregressive_generate, speculative_generate
from tests.helpers import (
    TableLM,
    exact_distribution,
    goodness_of_fit,
    llama_next_probs,
    sample_many,
    table_next_probs,
    tiny_llama,
)

VOCAB, LENGTH, PROMPT = 4, 4, [1, 2, 0]
P_MIN = 1e-3


class TableModels(unittest.TestCase):
    N = 12_000

    def setUp(self):
        # The target has 2 extra tokens that must never be produced.
        self.target, self.draft = TableLM(VOCAB + 2, seed=10), TableLM(VOCAB, seed=11)
        self.prompt = torch.tensor(PROMPT)

    def p_value(self, temperature=1.0, eos=None, seed=0, generate=None, **kw):
        expected = exact_distribution(
            table_next_probs(self.target, PROMPT, VOCAB, temperature), VOCAB, LENGTH, eos
        )
        kw = dict(max_new_tokens=LENGTH, vocab_size=VOCAB, temperature=temperature, eos_token_id=eos, **kw)
        if generate is None:
            def generate(g):
                return speculative_generate(self.target, self.draft, self.prompt, generator=g, **kw)
        return goodness_of_fit(sample_many(generate, self.N, seed), expected)

    def test_speculative_matches_target(self):
        for gamma, temperature in ((1, 1.0), (2, 0.8), (3, 1.0), (6, 1.5)):
            with self.subTest(gamma=gamma, temperature=temperature):
                self.assertGreater(self.p_value(gamma=gamma, temperature=temperature), P_MIN)

    def test_speculative_matches_target_with_eos(self):
        self.assertGreater(self.p_value(gamma=3, eos=2), P_MIN)

    def test_autoregressive_baseline_matches_target(self):
        def generate(g):
            return autoregressive_generate(
                self.target, self.prompt, max_new_tokens=LENGTH, vocab_size=VOCAB, generator=g
            )
        self.assertGreater(self.p_value(generate=generate), P_MIN)

    def test_this_check_catches_the_v0_rejection_bug(self):
        # v0 computed relu(p - p) and then fell back to sampling from p.
        with mock.patch("specdec.sampling.residual", lambda p, q: p):
            self.assertLess(self.p_value(gamma=3), 1e-10)

    def test_this_check_catches_a_cache_that_is_not_rolled_back(self):
        def keep_rejected_tokens(model, length):
            model.length = min(model.length, length)
        with mock.patch("specdec.decoder.CachedModel.rollback", keep_rejected_tokens):
            self.assertLess(self.p_value(gamma=3), 1e-10)

    def test_acceptance_agrees_with_measured_overlap(self):
        g = torch.Generator().manual_seed(0)
        _, s = speculative_generate(
            self.target, self.draft, self.prompt,
            max_new_tokens=15_000, vocab_size=VOCAB, gamma=4, generator=g,
        )
        tested = sum(s.tested_at)
        standard_error = (s.alpha * (1 - s.alpha) / tested) ** 0.5
        self.assertLess(abs(s.alpha - s.mean_overlap), 4 * standard_error)


class RealLlama(unittest.TestCase):
    def test_speculative_matches_target(self):
        target = tiny_llama(VOCAB + 2, seed=3, scale=4.0)
        draft = tiny_llama(VOCAB, seed=4, layers=1, scale=4.0)
        expected = exact_distribution(llama_next_probs(target, PROMPT, VOCAB, 1.0), VOCAB, 3)

        def generate(g):
            return speculative_generate(
                target, draft, torch.tensor(PROMPT),
                max_new_tokens=3, vocab_size=VOCAB, gamma=2, generator=g,
            )
        self.assertGreater(goodness_of_fit(sample_many(generate, 3_000, 0), expected), P_MIN)


if __name__ == "__main__":
    unittest.main()

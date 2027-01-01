"""Deterministic checks of the decoding loop and its KV cache, on real Llama code."""

import unittest

import torch

from specdec import autoregressive_generate, speculative_generate
from tests.helpers import TableLM, tiny_llama

VOCAB = 40


class GreedyMatchesExactly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # As with CodeLlama and TinyLlama, the target has a few extra tokens.
        cls.target = tiny_llama(VOCAB + 4, seed=0, layers=3)
        # Mostly agrees with the target, so rounds mix acceptance and rejection.
        cls.draft = tiny_llama(VOCAB + 4, seed=0, layers=3)
        torch.manual_seed(1)
        with torch.no_grad():
            for w in cls.draft.parameters():
                w.add_(0.05 * w.std() * torch.randn_like(w))
        cls.prompts = [
            torch.randint(VOCAB, (n,), generator=torch.Generator().manual_seed(n))
            for n in (1, 2, 7, 20)
        ]

    def uncached_greedy(self, prompt, steps):
        ids = prompt
        with torch.inference_mode():
            for _ in range(steps):
                logits = self.target(ids[None], use_cache=False).logits[0, -1, :VOCAB]
                ids = torch.cat([ids, logits.argmax()[None]])
        return ids[len(prompt) :].tolist()

    def test_speculative_equals_cached_and_uncached_greedy(self):
        accepted = drafted = 0
        for prompt in self.prompts:
            expected = self.uncached_greedy(prompt, 40)
            kw = dict(max_new_tokens=40, vocab_size=VOCAB, temperature=0)
            self.assertEqual(autoregressive_generate(self.target, prompt, **kw)[0].tolist(), expected)
            for gamma in (1, 2, 5, 8):
                with self.subTest(prompt_len=len(prompt), gamma=gamma):
                    out, s = speculative_generate(self.target, self.draft, prompt, gamma=gamma, **kw)
                    self.assertEqual(out.tolist(), expected)
                    accepted += s.accepted
                    drafted += s.drafted
        # Guard against a vacuous pass: both outcomes must really have happened.
        self.assertGreater(accepted, 0.2 * drafted)
        self.assertLess(accepted, 0.98 * drafted)


class LoopBehaviour(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = TableLM(8, seed=0), TableLM(8, seed=1)
        self.prompt = torch.tensor([1, 2])

    def run_spec(self, draft=None, seed=0, **kw):
        kw = {"max_new_tokens": 24, "vocab_size": 8, "gamma": 5, **kw}
        g = torch.Generator().manual_seed(seed)
        return speculative_generate(self.target, draft or self.draft, self.prompt, generator=g, **kw)

    def test_perfect_draft_emits_gamma_plus_one_tokens_per_target_pass(self):
        _, s = self.run_spec(draft=self.target)
        self.assertEqual((s.alpha, s.target_passes, s.tokens_per_target_pass), (1.0, 4, 6.0))
        self.assertAlmostEqual(s.mean_overlap, 1.0)

    def test_one_target_pass_per_round_even_when_tokens_are_rejected(self):
        for seed in range(20):
            out, s = self.run_spec(seed=seed)
            self.assertLess(s.accepted, s.drafted)
            # every round emits its accepted tokens plus exactly one more
            self.assertEqual(s.tokens, s.accepted + s.target_passes)
            self.assertEqual(s.draft_passes, s.drafted)

    def test_length_limit_is_exact(self):
        for limit in range(1, 15):
            self.assertEqual(len(self.run_spec(max_new_tokens=limit)[0]), limit)

    def test_stops_at_the_first_eos(self):
        stopped = 0
        for seed in range(50):
            out = self.run_spec(seed=seed, eos_token_id=3)[0].tolist()
            self.assertNotIn(3, out[:-1])
            stopped += out[-1] == 3
        self.assertGreater(stopped, 10)

    def test_bad_inputs_are_rejected(self):
        for kw in ({"gamma": 0}, {"max_new_tokens": 0}, {"vocab_size": 2}, {"temperature": -1}):
            with self.subTest(kw), self.assertRaises(ValueError):
                self.run_spec(**kw)


if __name__ == "__main__":
    unittest.main()

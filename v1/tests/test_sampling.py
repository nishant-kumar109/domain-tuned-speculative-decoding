import unittest
from types import SimpleNamespace

import torch

from specdec import DecodeStats, check_shared_vocab, overlap, residual, to_probs, verify


def random_dists(n, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(2 * torch.randn(n, vocab, generator=g).double(), -1)


class SamplingRules(unittest.TestCase):
    def test_accept_or_replace_recovers_the_target_exactly(self):
        # P(x) = min(p, q) + P(reject) * residual must equal p. This is the theorem.
        p, q = random_dists(200, 50, 0), random_dists(200, 50, 1)
        emitted = torch.minimum(p, q) + (1 - overlap(p, q))[:, None] * residual(p, q)
        torch.testing.assert_close(emitted, p, atol=1e-12, rtol=0)

    def test_overlap_is_one_minus_total_variation(self):
        p, q = random_dists(200, 50, 2), random_dists(200, 50, 3)
        torch.testing.assert_close(overlap(p, q), 1 - 0.5 * (p - q).abs().sum(-1))

    def test_residual_of_identical_distributions_is_the_target(self):
        p = random_dists(5, 10, 4)
        torch.testing.assert_close(residual(p, p), p)

    def test_zero_temperature_is_greedy(self):
        probs = to_probs(torch.tensor([[0.1, 3.0, 2.0]]), 0)
        self.assertEqual(probs.tolist(), [[0.0, 1.0, 0.0]])

    def test_half_precision_logits_are_upcast(self):
        self.assertEqual(to_probs(torch.ones(1, 3, dtype=torch.bfloat16), 1.0).dtype, torch.float32)

    def test_tokens_the_target_forbids_are_never_accepted(self):
        p = torch.tensor([[0.0, 1.0], [0.5, 0.5]]).double()
        q = torch.tensor([[1.0, 0.0]]).double()
        for seed in range(200):
            g = torch.Generator().manual_seed(seed)
            n_accepted, token = verify(p, q, torch.tensor([0]), g)
            self.assertEqual((n_accepted, int(token)), (0, 1))

    def test_acceptance_stops_at_the_first_rejection(self):
        # Token 2 would be accepted, but token 1 before it is impossible.
        p = torch.eye(3).double()[[0, 0, 2, 1]]
        q = torch.eye(3).double()[[0, 1, 2]]
        n_accepted, token = verify(p, q, torch.tensor([0, 1, 2]))
        self.assertEqual((n_accepted, int(token)), (1, 0))

    def test_full_acceptance_adds_the_bonus_token(self):
        p = torch.eye(3).double()[[0, 1, 2]]
        n_accepted, token = verify(p, p[:2], torch.tensor([0, 1]))
        self.assertEqual((n_accepted, int(token)), (2, 2))


class Stats(unittest.TestCase):
    def test_positions_after_a_rejection_are_not_counted_as_tested(self):
        s = DecodeStats()
        s.record_round([0.9, 0.5, 0.1], n_accepted=1)
        s.record_round([0.7, 0.5, 0.3], n_accepted=3)
        self.assertEqual(s.tested_at, [2, 2, 1])
        self.assertEqual(s.accepted_at, [2, 1, 1])
        self.assertAlmostEqual(s.alpha, 4 / 5)
        self.assertAlmostEqual(s.mean_overlap, (0.9 + 0.5 + 0.7 + 0.5 + 0.3) / 5)
        self.assertAlmostEqual(s.draft_utilization, 4 / 6)

    def test_merge_adds_runs_with_different_gamma(self):
        a, b = DecodeStats(tokens=3), DecodeStats(tokens=4)
        a.record_round([0.5], 1)
        b.record_round([0.5, 0.25], 1)
        a.merge(b)
        self.assertEqual((a.tokens, a.tested_at, a.accepted_at), (7, [2, 1], [2, 0]))


class SharedVocab(unittest.TestCase):
    @staticmethod
    def tokenizer(words):
        return SimpleNamespace(convert_ids_to_tokens=lambda ids: [words[i] for i in ids])

    def test_extra_target_tokens_are_fine_but_a_mismatch_is_not(self):
        target = self.tokenizer(["a", "b", "c", "<extra>"])
        check_shared_vocab(target, self.tokenizer(["a", "b", "c"]), 3)
        with self.assertRaisesRegex(ValueError, "1 of 3 token ids differ"):
            check_shared_vocab(target, self.tokenizer(["a", "X", "c"]), 3)


if __name__ == "__main__":
    unittest.main()

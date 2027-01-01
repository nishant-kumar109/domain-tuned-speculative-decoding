"""Run the whole pilot on tiny local models, and check its parts."""

import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from pilot import analyze, run
from pilot.lora import merge_adapter
from pilot.measure import sample_batch, score_draft
from pilot.store import ResultFile, load_humaneval
from tests.helpers import exact_distribution, goodness_of_fit, llama_next_probs, tiny_llama

R, ALPHA = 2, 6
MODULES = [f"model.layers.{i}.self_attn.{m}" for i in range(2) for m in ("q_proj", "v_proj")]


def save_adapter(folder, model, base, seed=0, **config):
    folder.mkdir(parents=True, exist_ok=True)
    g, tensors = torch.Generator().manual_seed(seed), {}
    for name in MODULES:
        out, inp = model.get_submodule(name).weight.shape
        prefix = f"base_model.model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = 0.2 * torch.randn(R, inp, generator=g)
        tensors[f"{prefix}.lora_B.weight"] = 0.2 * torch.randn(out, R, generator=g)
    save_file(tensors, folder / "adapter_model.safetensors")
    config = {"peft_type": "LORA", "r": R, "lora_alpha": ALPHA, "bias": "none",
              "base_model_name_or_path": str(base), **config}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    return tensors


def save_model(folder, vocab, seed, extra_tokens=0):
    chars = sorted(pre_tokenizers.ByteLevel.alphabet())
    words = ["</s>", *chars, *(f"<extra{i}>" for i in range(extra_tokens))]
    tok = Tokenizer(models.BPE(vocab={w: i for i, w in enumerate(words)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="</s>").save_pretrained(folder)
    model = tiny_llama(vocab, seed=seed).float()
    model.config.max_position_embeddings = 4096
    model.save_pretrained(folder)
    return model


class Lora(unittest.TestCase):
    def test_merge_equals_running_the_adapter_alongside(self):
        with tempfile.TemporaryDirectory() as tmp:
            merged, plain = tiny_llama(20, seed=0), tiny_llama(20, seed=0)
            tensors = save_adapter(Path(tmp), plain, "base")
            merge_adapter(merged, Path(tmp))
            for name in MODULES:
                a = tensors[f"base_model.model.{name}.lora_A.weight"].double()
                b = tensors[f"base_model.model.{name}.lora_B.weight"].double()
                plain.get_submodule(name).register_forward_hook(
                    lambda _, x, y, a=a, b=b: y + ALPHA / R * (x[0] @ a.T @ b.T)
                )
            ids = torch.arange(12)[None]
            with torch.inference_mode():
                before = tiny_llama(20, seed=0)(ids).logits
                torch.testing.assert_close(merged(ids).logits, plain(ids).logits)
                self.assertGreater((merged(ids).logits - before).abs().max(), 0.01)

    def test_anything_but_plain_lora_is_refused(self):
        model = tiny_llama(20, seed=0)
        for config in ({"use_dora": True}, {"peft_type": "IA3"}, {"r": 4}):
            with self.subTest(config), tempfile.TemporaryDirectory() as tmp:
                save_adapter(Path(tmp), model, "base", **config)
                with self.assertRaises(ValueError):
                    merge_adapter(model, Path(tmp))


class Measurements(unittest.TestCase):
    def test_batch_sampling_matches_the_target(self):
        target, prompt = tiny_llama(6, seed=3, scale=4.0), [1, 2, 0]
        expected = exact_distribution(llama_next_probs(target, prompt, 4, 1.0), 4, 3, eos=2)
        rows = sample_batch(
            target, torch.tensor(prompt), 4000, max_new_tokens=3, vocab_size=4, temperature=1.0,
            eos_token_id=2, generator=torch.Generator().manual_seed(0),
        )
        self.assertGreater(goodness_of_fit(Counter(map(tuple, rows)), expected), 1e-3)

    def test_scores_use_the_right_positions(self):
        target, draft = tiny_llama(6, seed=3, scale=4.0), tiny_llama(6, seed=4, scale=4.0)
        prompt, new = [1, 2, 0], [3, 1, 1, 2]
        got = score_draft(
            target, draft, torch.tensor(prompt), torch.tensor(new), vocab_size=5, temperature=0.9
        )
        p = llama_next_probs(target, prompt, 5, 0.9)
        q = llama_next_probs(draft, prompt, 5, 0.9)
        want = [float(torch.minimum(p(new[:i]), q(new[:i])).sum()) for i in range(len(new))]
        np.testing.assert_allclose(got["overlap"], want, atol=1e-5)
        kl = np.mean([float((p(new[:i]) * (p(new[:i]) / q(new[:i])).log()).sum()) for i in range(4)])
        self.assertAlmostEqual(got["kl_target_draft"], kl)

    def test_a_model_scored_against_itself_is_perfect(self):
        m = tiny_llama(6, seed=3)
        got = score_draft(
            m, m, torch.tensor([1]), torch.tensor([2, 3]), vocab_size=6, temperature=1.0
        )
        self.assertEqual((got["overlap"], got["top1_match"]), ([1.0, 1.0], [1, 1]))


class Storage(unittest.TestCase):
    def test_humaneval_is_complete(self):
        self.assertEqual(len(load_humaneval()), 164)

    def test_half_written_line_is_dropped_and_redone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            ResultFile(path, ("k",)).add({"k": 1}, {"k": 2})
            with open(path, "a") as f:
                f.write('{"k": 3, "va')
            f = ResultFile(path, ("k",))
            self.assertEqual(sorted(f.records), [(1,), (2,)])
            f.add({"k": 3})
            self.assertEqual(len(ResultFile(path, ("k",)).records), 3)


class Analysis(unittest.TestCase):
    def test_decision_rule(self):
        for ci, verdict in (
            ((0.001, 0.05), "closer to the target"), ((-0.05, -0.001), "further from the target"),
            ((-0.01, 0.015), "no meaningful change"), ((-0.01, 0.03), "inconclusive"),
            ((0.001, 0.015), "closer to the target, but too small to matter"),
            ((-0.015, -0.001), "further from the target, but too small to matter"),
        ):
            self.assertEqual(analyze.decide(*ci), verdict)

    def fake_run(self, tmp, effect, seed):
        rng, out = np.random.default_rng(seed), Path(tmp)
        (out / "manifest.json").write_text(
            json.dumps({"settings": {"adapters": {"100pct": "x"}, "samples": 2}})
        )
        base = rng.normal(0.6, 0.1, 164)          # problems differ in difficulty
        shift = effect + rng.normal(0, 0.05, 164)  # and in how much tuning helps
        for name, mean in (("generic", base), ("100pct", base + shift)):
            ResultFile(out / f"alignment_{name}.jsonl", ("task_id", "sample")).add(*(
                {"task_id": f"T/{t}", "sample": s, "overlap": [float(mean[t])] * 10,
                 "top1_match": [1] * 10, "target_entropy": 1.0, "draft_entropy": 1.0,
                 "kl_target_draft": 0.1}
                for t in range(164) for s in range(2)
            ))
        return analyze.analyze(out)

    def test_recovers_known_effects(self):
        for effect, verdict in (
            (0.03, "closer to the target"), (-0.03, "further from the target"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                s = self.fake_run(tmp, effect, seed=1)
                v = s["drafts"]["100pct"]["vs_generic"]
                self.assertTrue(s["complete"])
                self.assertEqual(v["verdict"], verdict)
                self.assertLess(v["ci"][0], effect)
                self.assertGreater(v["ci"][1], effect)

    def test_interval_covers_the_truth_about_95_percent_of_the_time(self):
        hits = 0
        with mock.patch.object(analyze, "RESAMPLES", 1000):
            for seed in range(100):
                with tempfile.TemporaryDirectory() as tmp:
                    ci = self.fake_run(tmp, 0.01, seed)["drafts"]["100pct"]["vs_generic"]["ci"]
                    hits += ci[0] < 0.01 < ci[1]
        self.assertGreaterEqual(hits, 88)


class EndToEnd(unittest.TestCase):
    def test_interrupted_run_resumes_to_identical_results(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            tmp = Path(tmp)
            save_model(tmp / "target", 261, seed=0, extra_tokens=4)
            base = save_model(tmp / "draft", 257, seed=1)
            save_adapter(tmp / "adapter", base, tmp / "draft")

            def args(out, *extra):
                return [
                    "--out", str(tmp / out), "--device", "cpu", "--dtype", "float32",
                    "--target", str(tmp / "target"), "--draft", str(tmp / "draft"),
                    "--adapter", f"100pct={tmp / 'adapter'}", "--samples", "2",
                    "--max-new-tokens", "12", "--speed-prompts", "82", "--speed-tokens", "8", *extra,
                ]

            run.main(args("whole", "--limit", "4"))

            # Crash while scoring the second draft, then run again.
            real, calls = run.score_draft, []

            def crash(*a, **k):
                calls.append(1)
                if len(calls) == 11:
                    raise KeyboardInterrupt
                return real(*a, **k)

            with mock.patch.object(run, "score_draft", crash), self.assertRaises(KeyboardInterrupt):
                run.main(args("resumed", "--limit", "4"))
            run.main(args("resumed", "--limit", "4"))

            for name in ("samples.jsonl", "alignment_generic.jsonl", "alignment_100pct.jsonl"):
                whole, resumed = ((tmp / d / name).read_text() for d in ("whole", "resumed"))
                self.assertEqual(whole, resumed, name)
                self.assertEqual(len(whole.splitlines()), 8)

            s = analyze.analyze(tmp / "resumed")
            self.assertFalse(s["complete"])
            self.assertEqual(s["problems"], 4)
            self.assertEqual(s["drafts"]["generic"]["speed"]["prompts"], 2)
            self.assertNotEqual(s["drafts"]["100pct"]["vs_generic"]["difference"], 0)
            self.assertIn("INCOMPLETE", analyze.report(s))

            with self.assertRaisesRegex(ValueError, "temperature"):
                run.main(args("resumed", "--temperature", "0.5"))
            with mock.patch.object(run, "code_fingerprint", lambda: "edited"):
                with self.assertRaisesRegex(ValueError, "code"):
                    run.main(args("resumed", "--limit", "4"))

            def broken(*a, **k):
                return {**real(*a, **k), "kl_target_draft": float("nan")}

            with mock.patch.object(run, "score_draft", broken):
                with self.assertRaisesRegex(RuntimeError, "invalid numbers"):
                    run.main(args("broken", "--limit", "1"))


if __name__ == "__main__":
    unittest.main()

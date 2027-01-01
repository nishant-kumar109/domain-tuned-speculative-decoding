"""Run the pilot. See PILOT.md for the design. Safe to stop and rerun at any time."""

from __future__ import annotations

import argparse
import gc
import math
import platform
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from specdec import autoregressive_generate, check_shared_vocab, speculative_generate

from .lora import merge_adapter, read_adapter
from .measure import sample_batch, score_draft
from .store import (
    HUMANEVAL_SHA256, ResultFile, code_fingerprint, load_humaneval, open_manifest,
)

TARGET = "codellama/CodeLlama-7b-hf"
DRAFT = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
ADAPTERS = {
    "10pct": "nishant-k/tinyllama-code-specdraft",
    "50pct": "nishant-k/tinyllama-code-specdraft-50pct",
    "100pct": "nishant-k/tinyllama-code-specdraft-100pct",
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="results folder; use Drive on Colab")
    p.add_argument("--limit", type=int, help="only the first N problems; a later full run continues")
    p.add_argument("--samples", type=int, default=4, help="target samples per problem")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gamma", type=int, default=5)
    p.add_argument("--speed-prompts", type=int, default=20)
    p.add_argument("--speed-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--target", default=TARGET)
    p.add_argument("--draft", default=DRAFT)
    p.add_argument("--adapter", action="append", metavar="NAME=REPO", help="replaces v0's adapters")
    args = p.parse_args(argv)
    args.adapters = dict(a.split("=", 1) for a in args.adapter) if args.adapter else ADAPTERS
    if "generic" in args.adapters:
        p.error("'generic' is reserved for the draft without an adapter")
    return args


class Pilot:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        args.out.mkdir(parents=True, exist_ok=True)
        self.problems = load_humaneval()[: args.limit]
        self.dtype = getattr(torch, args.dtype)
        self.device = torch.device(args.device)

        settings = {
            k: getattr(args, k)
            for k in ("samples", "max_new_tokens", "temperature", "gamma", "speed_prompts",
                      "speed_tokens", "seed", "dtype", "target", "draft", "adapters")
        }
        settings["humaneval_sha256"] = HUMANEVAL_SHA256
        settings["code"] = code_fingerprint()
        self.gpu = torch.cuda.get_device_name() if self.device.type == "cuda" else self.device.type
        self.manifest = open_manifest(args.out / "manifest.json", settings, self._resolve)
        self.samples = ResultFile(args.out / "samples.jsonl", ("task_id", "sample"))

    # ---- loading -------------------------------------------------------------

    def _resolve(self) -> dict:
        """Freeze model revisions, and check every adapter before any GPU time is spent."""
        repos = [self.args.target, self.args.draft, *self.args.adapters.values()]
        revisions = {r: None if Path(r).is_dir() else HfApi().model_info(r).sha for r in repos}
        adapters = {}
        for name, repo in self.args.adapters.items():
            _, _, adapters[name] = read_adapter(self._adapter_dir(repo, revisions[repo]))
            base = adapters[name]["base_model"]
            if base != self.args.draft:
                raise ValueError(f"adapter {name} was trained on {base}, not {self.args.draft}")
        return {
            "revisions": revisions,
            "adapters": adapters,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": self.gpu,
            },
        }

    @staticmethod
    def _adapter_dir(repo: str, revision) -> Path:
        if Path(repo).is_dir():
            return Path(repo)
        files = ["adapter_config.json", "adapter_model.safetensors"]
        return Path(snapshot_download(repo, revision=revision, allow_patterns=files))

    def _load(self, repo: str, dtype):
        revision = self.manifest["revisions"][repo]
        return AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype).eval()

    def load_draft(self, name: str):
        if name == "generic":
            return self._load(self.args.draft, self.dtype).to(self.device)
        model = self._load(self.args.draft, torch.float32)  # merge at full precision
        repo = self.args.adapters[name]
        merge_adapter(model, self._adapter_dir(repo, self.manifest["revisions"][repo]))
        return model.to(self.device, self.dtype)

    def load_target(self) -> None:
        a, rev = self.args, self.manifest["revisions"]
        self.tokenizer = AutoTokenizer.from_pretrained(a.target, revision=rev[a.target])
        draft_tokenizer = AutoTokenizer.from_pretrained(a.draft, revision=rev[a.draft])
        self.target = self._load(a.target, self.dtype).to(self.device)
        # Only the ids that both models have. Checked, because v0 assumed it.
        self.vocab_size = min(len(draft_tokenizer), self.target.config.vocab_size)
        check_shared_vocab(self.tokenizer, draft_tokenizer, self.vocab_size)
        self.eos = self.tokenizer.eos_token_id

    def generator(self, *parts: int) -> torch.Generator:
        """A seed that depends only on the work item, so resuming changes nothing."""
        seed = self.args.seed
        for part in parts:
            seed = seed * 100_003 + part + 1
        return torch.Generator(self.device).manual_seed(seed % 2**63)

    def encode(self, problem: dict) -> torch.Tensor:
        return torch.tensor(self.tokenizer(problem["prompt"]).input_ids, device=self.device)

    def free(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- stages --------------------------------------------------------------

    def check_precision(self) -> None:
        """Use the target as its own draft. Overlap should be 1; the gap is rounding error."""
        losses = []
        for i, problem in enumerate(self.problems[:3]):
            _, stats = speculative_generate(
                self.target, self.target, self.encode(problem), max_new_tokens=64,
                vocab_size=self.vocab_size, gamma=self.args.gamma,
                temperature=self.args.temperature, generator=self.generator(1, i),
            )
            losses.append(1 - stats.mean_overlap)
        loss = max(losses)
        print(f"precision check: the target disagrees with itself by {loss:.4f}")
        if loss > 0.01:
            raise RuntimeError("rounding error is too large to measure 0.02 differences; try float32")

    def generate(self) -> None:
        a = self.args
        todo = [
            (i, p) for i, p in enumerate(self.problems)
            if any((p["task_id"], s) not in self.samples for s in range(a.samples))
        ]
        for i, problem in progress("sampling from the target", todo):
            prompt = self.encode(problem)
            rows = sample_batch(
                self.target, prompt, a.samples, max_new_tokens=a.max_new_tokens,
                vocab_size=self.vocab_size, temperature=a.temperature,
                eos_token_id=self.eos, generator=self.generator(2, i),
            )
            # Decode with the prompt attached. Alone, the first token loses a leading
            # space, which is what broke v0's HumanEval scores.
            head = self.tokenizer.decode(prompt, skip_special_tokens=True)
            records = []
            for s, new in enumerate(rows):
                text = self.tokenizer.decode(prompt.tolist() + new, skip_special_tokens=True)
                if not text.startswith(head):
                    raise RuntimeError(f"cannot separate prompt and completion for {problem['task_id']}")
                records.append({
                    "task_id": problem["task_id"], "sample": s, "prompt_ids": prompt.tolist(),
                    "new_ids": new, "completion": text[len(head):],
                })
            self.samples.add(*records)

    def score(self, name: str, draft) -> None:
        results = ResultFile(self.args.out / f"alignment_{name}.jsonl", ("task_id", "sample"))
        tasks = {p["task_id"] for p in self.problems}
        todo = [r for k, r in self.samples.records.items() if k[0] in tasks and k not in results]
        for r in progress(f"scoring {name}", todo):
            row = score_draft(
                self.target, draft,
                torch.tensor(r["prompt_ids"], device=self.device),
                torch.tensor(r["new_ids"], device=self.device),
                vocab_size=self.vocab_size, temperature=self.args.temperature,
            )
            if not all(map(math.isfinite, [*row["overlap"], row["kl_target_draft"]])):
                raise RuntimeError(f"{name} gave invalid numbers on {r['task_id']}; try float32")
            results.add({"task_id": r["task_id"], "sample": r["sample"], **row})

    def speed(self, name: str, draft) -> None:
        """Time both decoders back to back on each prompt, alternating which goes first."""
        a = self.args
        results = ResultFile(a.out / f"speed_{name}.jsonl", ("task_id",))
        every = max(1, len(load_humaneval()) // a.speed_prompts) if a.speed_prompts else 1
        chosen = [(i, p) for i, p in enumerate(self.problems) if i % every == 0][: a.speed_prompts]
        todo = [(i, p) for i, p in chosen if (p["task_id"],) not in results]
        kw = dict(max_new_tokens=a.speed_tokens, vocab_size=self.vocab_size, temperature=a.temperature)

        def autoregressive(prompt, seed):
            return autoregressive_generate(self.target, prompt, generator=seed, **kw)[1]

        def speculative(prompt, seed):
            return speculative_generate(
                self.target, draft, prompt, gamma=a.gamma, generator=seed, **kw
            )[1]

        if todo:  # warm up, so the first timing is not penalized
            warm = self.encode(todo[0][1])
            autoregressive(warm, self.generator(3))
            speculative(warm, self.generator(3))
        for i, problem in progress(f"timing {name}", todo):
            prompt, stats = self.encode(problem), {}
            order = [("autoregressive", autoregressive), ("speculative", speculative)]
            for label, run in order if i // every % 2 else reversed(order):
                stats[label] = run(prompt, self.generator(4, i))
            results.add({
                "task_id": problem["task_id"],
                "gpu": self.gpu,
                **{
                    label: {
                        "tokens": s.tokens, "elapsed_s": s.elapsed_s,
                        "target_passes": s.target_passes, "draft_passes": s.draft_passes,
                        "tested_at": s.tested_at, "accepted_at": s.accepted_at,
                        "overlap_at": s.overlap_at,
                    }
                    for label, s in stats.items()
                },
            })

    def run(self) -> None:
        self.load_target()
        self.check_precision()
        self.generate()
        for name in ("generic", *self.args.adapters):
            draft = self.load_draft(name)
            self.score(name, draft)
            self.speed(name, draft)
            del draft
            self.free()


def progress(label: str, items: list):
    """Yield items, printing progress and the time left about every 20 seconds."""
    if not items:
        print(f"{label}: already done", flush=True)
    start = shown = time.time()
    for n, item in enumerate(items, 1):
        yield item
        if time.time() - shown > 20 or n == len(items):
            shown = time.time()
            spent = shown - start
            left = spent / n * (len(items) - n) / 60
            print(f"{label}: {n}/{len(items)} in {spent:.1f}s, about {left:.0f} min left", flush=True)


def main(argv=None) -> None:
    Pilot(parse_args(argv)).run()
    print("done")


if __name__ == "__main__":
    main()

# specdec: speculative decoding, v1

A small decoder that replaces the v0 loops. It samples from exactly the target model's
distribution, caches keys and values in both models, and measures draft–target alignment
directly. [PILOT.md](PILOT.md) describes the first experiment built on it.

## Usage

```python
from specdec import autoregressive_generate, speculative_generate

tokens, stats = speculative_generate(
    target, draft, input_ids,
    vocab_size=32000,      # the vocabulary both models share
    gamma=5, temperature=1.0, max_new_tokens=256,
)
baseline_tokens, baseline = autoregressive_generate(
    target, input_ids, vocab_size=32000, temperature=1.0, max_new_tokens=256,
)
speedup = stats.tokens_per_s / baseline.tokens_per_s
```

Both models must be Hugging Face causal LMs on the same device. Decoding is one sequence
at a time. Before using a new model pair, run `check_shared_vocab` on the two tokenizers.
Merge LoRA adapters first, or the draft pays for them on every pass.

## What changed from v0

| v0 | v1 |
|---|---|
| Replacement token drawn from `relu(target − target)` | Drawn from `relu(target − draft)` |
| Extra target pass after every rejection | One target pass per round |
| No bonus token when every draft is accepted | Bonus token taken from the same target pass |
| Whole sequence recomputed on every pass | KV cache in both models, rolled back after a rejection |
| "Acceptance rate" = accepted / drafted | `alpha` = accepted / tested, plus `mean_overlap` = 1 − TV |
| "Speedup" = tokens per target pass | Wall-clock tokens/s against a cached baseline |

`draft_utilization` and `tokens_per_target_pass` keep the two v0 metrics under accurate names.

## Tests

Needs `torch`, `transformers` and `scipy`. Nothing is downloaded. They take
1.5 to 3 minutes. Run from this folder:

```bash
python3 -m unittest discover -s tests -t . -v
```

- **`test_sampling.py`**: the probability rules, including the identity that makes speculative sampling lossless.
- **`test_decoder.py`**: greedy output equals uncached greedy output token for token; limits, EOS and pass counts.
- **`test_lossless.py`**: thousands of sampled outputs against the exact probability of every possible output. Two of these tests put a bug back in (v0's rejection step, and a cache that is not rolled back) and require the check to catch it.
- **`test_pilot.py`**: the whole pilot on tiny models, including a crash and resume, LoRA merging, and whether the analysis recovers known effects.

`data/HumanEval.jsonl.gz` is from [openai/human-eval](https://github.com/openai/human-eval) (MIT license).

On a GPU in half precision, greedy outputs can occasionally differ from the baseline when two
tokens are nearly tied, because cached and batched passes round differently.

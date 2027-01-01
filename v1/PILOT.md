# Pilot: did domain tuning move the draft closer to CodeLlama?

Design and decision rule written on 1 January 2027, before any pilot data was collected.
If either changes after that, record the change and the reason at the bottom.

## Question

v0 fine-tuned TinyLlama on CodeSearchNet, hoping CodeLlama would accept more of its tokens.
Its measurements were too noisy to tell (see `v0-audit.md`, C3). The pilot asks the same
question of the same four drafts, without training anything:

- `generic`: TinyLlama as released
- `10pct`, `50pct`, `100pct`: v0's three adapters, merged into TinyLlama

## Measurement

1. Sample 4 continuations of each of the 164 HumanEval prompts from CodeLlama, up to 256
   tokens, at temperature 1.0.
2. At every generated token, compute the overlap between CodeLlama's distribution *p* and
   the draft's distribution *q*: `sum(min(p, q)) = 1 − TV(p, q)`. This is the exact
   probability that a token drafted there would be accepted.
3. Average over tokens. This is the draft's **acceptance**.

Every draft is scored on the same tokens, and no draft token is ever sampled, so two large
sources of v0's noise are gone. Step 2 is the average over text CodeLlama writes. Live
speculative decoding weights positions slightly differently, so the timing runs report
their own acceptance as `alpha_while_decoding` in `summary.json`.

Speed is measured separately on 20 prompts, against a cached autoregressive baseline run
back to back on the same GPU.

## Decision rule

The primary comparison is **`100pct` minus `generic`**. The 95% interval comes from
resampling whole problems (10,000 times), because tokens in one problem are not independent.
Changes smaller than **0.02** are treated as not worth having: near an acceptance of 0.70
with γ = 5, 0.02 is worth only about 4.5% more tokens per target pass.

| 95% interval of the difference | Verdict | What v1 does |
|---|---|---|
| Entirely above 0 | Closer to the target | Keep the v0 idea and ask how far it goes |
| Entirely below 0 | Further from the target | Explain why, and test distillation as the fix |
| Includes 0, entirely within ±0.02 | No meaningful change | Change the draft, the data or the question |
| Anything else | Inconclusive | Use `problems_needed` to size a larger run |

An interval can exclude 0 and still be smaller than 0.02. That counts as a real but
unimportant effect and must be reported that way.

`10pct` and `50pct` are exploratory. They cannot replace the primary result, and they
differ from `100pct` in batch size as well as data (audit, M5). Speed is descriptive.

## Running it

The GPU needs about 17 GB for the two models plus working memory, so plan for 24 GB (L4,
A10) or 40 GB (A100). A 16 GB T4 is too small. All models and adapters are public, so no login is needed.

On Colab, open `pilot_colab.ipynb` and run its cells in order. It runs the commands below.

```bash
pip install -r requirements-pilot.txt
```

Smoke test on 3 problems first. It checks the models, adapters, tokenizers and precision,
and prints timings that show how long the full run will take:

```bash
python -m pilot.run --out /content/drive/MyDrive/specdec-pilot --limit 3
```

Then the full run, into the same folder. It continues from the smoke test, and after a
disconnect the same command continues from where it stopped. If the code has changed since the
folder was created, it refuses to continue, so one folder never mixes versions:

```bash
python -m pilot.run --out /content/drive/MyDrive/specdec-pilot
```

The analysis needs no GPU:

```bash
python -m pilot.analyze --out /content/drive/MyDrive/specdec-pilot
```

Do not read the verdict until the run is complete. The report says so if it is not.

## Output files

| File | Contents |
|---|---|
| `manifest.json` | Settings, code fingerprint, exact model revisions, adapter details, GPU and library versions |
| `samples.jsonl` | CodeLlama's continuations, with correctly decoded text |
| `alignment_<draft>.jsonl` | Overlap at every token, plus entropy, KL and top-1 agreement |
| `speed_<draft>.jsonl` | Timings and pass counts for both decoders |
| `summary.json` | The analysis |

## Limits

- One target, one draft architecture, one benchmark, one temperature.
- HumanEval is short Python functions. The result may not carry over to other code.
- It measures alignment and speed, not whether the code is correct.

## Changes to this plan

None.

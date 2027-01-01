"""Turn pilot results into the numbers and the decision defined in PILOT.md. CPU only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .store import ResultFile

MARGIN = 0.02  # smallest change in acceptance worth caring about, fixed before the pilot ran
PRIMARY = "100pct"
RESAMPLES = 10_000


def decide(low: float, high: float) -> str:
    small = ", but too small to matter" if -MARGIN < low and high < MARGIN else ""
    if low > 0:
        return "closer to the target" + small
    if high < 0:
        return "further from the target" + small
    if -MARGIN < low and high < MARGIN:
        return "no meaningful change"
    return "inconclusive"


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def load_scores(path: Path) -> dict[tuple, dict]:
    return ResultFile(path, ("task_id", "sample")).records


def analyze(out: Path, seed: int = 0) -> dict:
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    names = ["generic", *manifest["settings"]["adapters"]]
    scores = {n: load_scores(out / f"alignment_{n}.jsonl") for n in names}
    missing = [n for n in names if not scores[n]]
    if missing:
        raise SystemExit(f"no alignment results yet for {missing}")

    # Compare only samples that every draft has scored.
    shared = sorted(set.intersection(*(set(s) for s in scores.values())))
    tasks = sorted({task for task, _ in shared})
    row = {task: i for i, task in enumerate(tasks)}
    total = {n: np.zeros(len(tasks)) for n in names}
    count = np.zeros(len(tasks))
    for key in shared:
        count[row[key[0]]] += len(scores["generic"][key]["overlap"])
        for n in names:
            total[n][row[key[0]]] += sum(scores[n][key]["overlap"])

    # Resample whole problems: tokens within a problem are not independent.
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(tasks), size=(RESAMPLES, len(tasks)))
    boot = {n: total[n][pick].sum(1) / count[pick].sum(1) for n in names}
    alpha = {n: float(total[n].sum() / count.sum()) for n in names}

    drafts = {}
    for n in names:
        rows = [scores[n][k] for k in shared]
        weight = np.array([len(r["overlap"]) for r in rows])
        drafts[n] = {
            "alpha": alpha[n],
            "alpha_ci": interval(boot[n]),
            "top1_match": sum(sum(r["top1_match"]) for r in rows) / int(weight.sum()),
            **{
                k: float(np.average([r[k] for r in rows], weights=weight))
                for k in ("draft_entropy", "target_entropy", "kl_target_draft")
            },
        }
        if n != "generic":
            diff = boot[n] - boot["generic"]
            low, high = interval(diff)
            per_task = (total[n] - total["generic"]) / count
            drafts[n]["vs_generic"] = {
                "difference": alpha[n] - alpha["generic"],
                "ci": [low, high],
                "verdict": decide(low, high),
                "problems_needed": int(np.ceil((2.8 * per_task.std(ddof=1) / MARGIN) ** 2))
                if len(tasks) > 1 else None,
            }
        speed = list(ResultFile(out / f"speed_{n}.jsonl", ("task_id",)).records.values())
        if speed:
            drafts[n]["speed"] = summarize_speed(speed, rng)

    gpus = {
        r["gpu"] for n in names
        for r in ResultFile(out / f"speed_{n}.jsonl", ("task_id",)).records.values()
    }
    return {
        "speed_gpus": sorted(gpus),
        "problems": len(tasks),
        "samples": len(shared),
        "tokens": int(count.sum()),
        "complete": len(tasks) == 164
        and all(len(s) == 164 * manifest["settings"]["samples"] for s in scores.values()),
        "margin": MARGIN,
        "primary": PRIMARY,
        "drafts": drafts,
    }


def summarize_speed(rows: list[dict], rng) -> dict:
    def column(label, field):
        return np.array([r[label][field] for r in rows], dtype=float)

    ar_tokens, ar_time = column("autoregressive", "tokens"), column("autoregressive", "elapsed_s")
    sd_tokens, sd_time = column("speculative", "tokens"), column("speculative", "elapsed_s")
    pick = rng.integers(len(rows), size=(RESAMPLES, len(rows)))
    boot = (sd_tokens[pick].sum(1) / sd_time[pick].sum(1)) / (
        ar_tokens[pick].sum(1) / ar_time[pick].sum(1)
    )
    tested = sum(sum(r["speculative"]["tested_at"]) for r in rows)
    accepted = sum(sum(r["speculative"]["accepted_at"]) for r in rows)
    return {
        "prompts": len(rows),
        "autoregressive_tokens_per_s": float(ar_tokens.sum() / ar_time.sum()),
        "speculative_tokens_per_s": float(sd_tokens.sum() / sd_time.sum()),
        "speedup": float((sd_tokens.sum() / sd_time.sum()) / (ar_tokens.sum() / ar_time.sum())),
        "speedup_ci": interval(boot),
        "alpha_while_decoding": accepted / tested if tested else None,
    }


def report(s: dict) -> str:
    lines = [
        f"{s['problems']} problems, {s['samples']} samples, {s['tokens']:,} tokens"
        + ("" if s["complete"] else "  ** INCOMPLETE RUN: do not draw conclusions **"),
        "",
        "| Draft | Acceptance (95% CI) | Change vs generic (95% CI) | Verdict | Speedup (95% CI) |",
        "|---|---|---|---|---|",
    ]
    for name, d in s["drafts"].items():
        v, t = d.get("vs_generic"), d.get("speed")
        label = f"**{name}** (primary)" if name == s["primary"] else name
        lines.append("| " + " | ".join([
            label,
            f"{d['alpha']:.3f} ({d['alpha_ci'][0]:.3f} to {d['alpha_ci'][1]:.3f})",
            f"{v['difference']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})" if v else "—",
            v["verdict"] if v else "—",
            f"{t['speedup']:.2f}x ({t['speedup_ci'][0]:.2f} to {t['speedup_ci'][1]:.2f})" if t else "—",
        ]) + " |")
    if len(s["speed_gpus"]) > 1:
        lines += ["", f"Speed was measured on different GPUs ({', '.join(s['speed_gpus'])}): not comparable."]
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="the folder given to pilot.run")
    args = p.parse_args(argv)
    summary = analyze(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(report(summary))


if __name__ == "__main__":
    main()

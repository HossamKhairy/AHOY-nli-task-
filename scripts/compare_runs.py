"""Compare experiments over seeds with the official scorer outputs (dev set).

Usage:
  python scripts/compare_runs.py ablation_3_deberta_v3_small_sym_aug exp4a_a3_negweight2 exp4b_a3_negweight3
The first experiment is the reference; the table shows mean +/- std (population std) over the seeds that have
results/dev_track1_<exp>_seed<k>_scores/scores.json, and the change of the mean relative to the reference.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    ("weighted_f1", "Weighted F1"),
    ("classification.macro_f1", "Macro F1"),
    ("soft_cons", "SoftCons"),
    ("hard_cons", "HardCons"),
    ("classification.per_label.NEGATIVE_OTHER.f1", "F1 NEGATIVE_OTHER"),
    ("classification.per_label.EQUIVALENCE.f1", "F1 EQUIVALENCE"),
    ("classification.per_label.FORWARD_ENTAILMENT.f1", "F1 FORWARD"),
    ("classification.per_label.BACKWARD_ENTAILMENT.f1", "F1 BACKWARD"),
]


def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield pre + k, float(v)


def load(exp):
    runs = {}
    for d in sorted((ROOT / "results").glob(f"dev_track1_{exp}_seed*_scores")):
        m = re.match(rf"dev_track1_{re.escape(exp)}_seed(\d+)_scores$", d.name)
        if m and (d / "scores.json").exists():
            runs[int(m.group(1))] = dict(flat(json.load(open(d / "scores.json"))))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    args = ap.parse_args()
    data = {e: load(e) for e in args.experiments}
    for e, r in data.items():
        if not r:
            raise SystemExit(f"no scored runs for {e}: run scripts/score_dev.py --name {e}_seed<k> first")
        print(f"{e}: seeds {sorted(r)}")
    ref = args.experiments[0]
    print()
    print("| Experiment | " + " | ".join(n for _, n in METRICS) + " |")
    print("|---|" + "---|" * len(METRICS))
    for e in args.experiments:
        cells = []
        for key, _ in METRICS:
            v = [r[key] for r in data[e].values()]
            cell = f"{np.mean(v):.4f} ± {np.std(v):.4f}"
            if e != ref:
                cell += f" ({np.mean(v) - np.mean([r[key] for r in data[ref].values()]):+.4f})"
            cells.append(cell)
        print(f"| {e} | " + " | ".join(cells) + " |")
    print("\nValues in brackets: change of the mean relative to", ref)


if __name__ == "__main__":
    main()

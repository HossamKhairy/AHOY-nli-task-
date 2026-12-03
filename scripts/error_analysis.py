"""Error analysis for the DiCo-NLI ablations on the dev set (Track 1, English).

Usage: python scripts/error_analysis.py [--data_root PATH/final_data] [--seed 2027]
Writes results/error_analysis_{confusion_A3,errors_A3,inconsistent_pairs_A3,twin_consistency}.csv
"""
import argparse
import os
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

REPO = Path(__file__).resolve().parent.parent
LABELS = ["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "EQUIVALENCE", "NEGATIVE_OTHER"]
REV = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT", "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
       "EQUIVALENCE": "EQUIVALENCE", "NEGATIVE_OTHER": "NEGATIVE_OTHER"}
VARIANTS = {"A1": "ablation_1_deberta_v3_small_ce", "A2": "ablation_2_deberta_v3_small_rev_cons",
            "A3": "ablation_3_deberta_v3_small_sym_aug"}
SEEDS = [42, 100, 2027]


def load(dev, res, exp, seed):
    p = pd.read_csv(res / f"dev_track1_{exp}_seed{seed}_predictions.csv").rename(columns={"label": "pred"})
    return dev.merge(p, on="instance_id")


def twins(d):
    d = d.copy()
    d["base"] = d["instance_id"].str.replace(r"__(original|flipped)$", "", regex=True)
    d["side"] = d["instance_id"].str.extract(r"__(original|flipped)$")[0]
    o = d[d.side == "original"].set_index("base")
    f = d[d.side == "flipped"].set_index("base")
    idx = o.index.intersection(f.index)
    return o.loc[idx], f.loc[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("DICO_DATA_ROOT", str(REPO.parent / "SemEval-2027-Task-2-DiCo-NLI" / "final_data")))
    ap.add_argument("--seed", type=int, default=2027, help="seed of the submitted system")
    args = ap.parse_args()
    res = REPO / "results"
    dev = pd.read_csv(Path(args.data_root) / "dev/dico_nli_dev_track1_participant_labeled.csv")

    d3 = load(dev, res, VARIANTS["A3"], args.seed)
    d1 = load(dev, res, VARIANTS["A1"], args.seed)
    d3["correct"] = d3["label"] == d3["pred"]
    print(f"A3 seed {args.seed}: accuracy {d3['correct'].mean():.4f} on {len(d3)} dev instances\n")
    print(classification_report(d3["label"], d3["pred"], labels=LABELS, digits=3))

    cm = pd.DataFrame(confusion_matrix(d3["label"], d3["pred"], labels=LABELS),
                      index=[f"true:{l[:8]}" for l in LABELS], columns=[f"pred:{l[:8]}" for l in LABELS])
    print(cm, "\n")
    cm.to_csv(res / "error_analysis_confusion_A3.csv")

    err = d3[~d3["correct"]]
    print("Top confusions (true -> predicted):")
    print(err.groupby(["label", "pred"]).size().sort_values(ascending=False).head(6), "\n")
    err.to_csv(res / "error_analysis_errors_A3.csv", index=False)

    c1 = (d1["label"] == d1["pred"]).values
    c3 = d3["correct"].values
    print(f"Fixed by A3: {int((~c1 & c3).sum())} | Broken by A3: {int((c1 & ~c3).sum())} | Both wrong: {int((~c1 & ~c3).sum())}")
    cm1 = confusion_matrix(d1["label"], d1["pred"], labels=LABELS)
    cm3 = confusion_matrix(d3["label"], d3["pred"], labels=LABELS)
    print(f"Direction flips (FORWARD<->BACKWARD): A1 {cm1[0, 1] + cm1[1, 0]} | A3 {cm3[0, 1] + cm3[1, 0]}\n")

    o, f = twins(d3)
    consistent = f["pred"] == o["pred"].map(REV)
    print(f"Twin pairs: {len(o)} | consistent under reversal: {consistent.mean():.3f}")
    bad = pd.DataFrame({"text1": o["text1"], "text2": o["text2"], "gold_orig": o["label"],
                        "pred_orig": o["pred"], "gold_flip": f["label"], "pred_flip": f["pred"]})[~consistent]
    bad.to_csv(res / "error_analysis_inconsistent_pairs_A3.csv")
    print(f"Saved {len(bad)} inconsistent pairs\n")

    rows = []
    for v, exp in VARIANTS.items():
        for s in SEEDS:
            o, f = twins(load(dev, res, exp, s))
            rows.append((v, s, len(o), (f["pred"] == o["pred"].map(REV)).mean(),
                         ((o["pred"] == o["label"]) & (f["pred"] == f["label"])).mean()))
    df = pd.DataFrame(rows, columns=["variant", "seed", "twin_pairs", "reversal_consistency", "both_sides_correct"])
    df.to_csv(res / "error_analysis_twin_consistency.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(df.groupby("variant")[["reversal_consistency", "both_sides_correct"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()

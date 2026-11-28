"""Explore DiCo-NLI Track 1 train/dev data. Never uses ids as model inputs;
ids are inspected here only to document a data artifact."""
import argparse
from pathlib import Path
import pandas as pd

REV = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}


def load(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / split / f"dico_nli_{split}_track1_participant_labeled.csv"
    # keep_default_na=False: phrases like "None" or "NA" must stay strings
    return pd.read_csv(path, keep_default_na=False)


def describe(df: pd.DataFrame, name: str) -> None:
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    print("\nlabel counts:\n", df["label"].value_counts())
    print("\nphrase length in words (text1 / text2):")
    print(df["text1"].str.split().str.len().describe()[["mean", "50%", "max"]].round(2).to_dict())
    print(df["text2"].str.split().str.len().describe()[["mean", "50%", "max"]].round(2).to_dict())

    sizes = df.groupby("pair_id").size().value_counts().to_dict()
    print("\ninstances per pair_id (size: count):", sizes)

    # Check the deterministic reversal rule inside each 2-instance group
    ok = bad = 0
    for _, g in df.groupby("pair_id"):
        if len(g) != 2:
            continue
        a, b = g["label"].tolist()
        if a in REV and REV[a] == b:
            ok += 1
        else:
            bad += 1
    print(f"reversal rule holds in {ok} groups, violated in {bad} groups")

    # Document the id artifact (NOT a feature)
    suffix = df["instance_id"].str.extract(r"__(original|flipped)$")[0].fillna("none")
    print("\nid-suffix vs label (artifact; do NOT use as a feature):")
    print(pd.crosstab(suffix, df["label"]))

    print("\nrandom examples:")
    print(df.sample(8, random_state=0)[["text1", "text2", "label"]].to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True,
                   help="path to the organizers' final_data folder")
    args = p.parse_args()
    data_dir = Path(args.data_dir)

    train, dev = load(data_dir, "train"), load(data_dir, "dev")
    describe(train, "TRAIN track1")
    describe(dev, "DEV track1")

    overlap = set(train["pair_id"]) & set(dev["pair_id"])
    print("\npair_id overlap train/dev:", len(overlap), "(expected 0)")
    texts_train = set(zip(train["text1"], train["text2"]))
    texts_dev = set(zip(dev["text1"], dev["text2"]))
    print("identical (text1,text2) pairs in both splits:", len(texts_train & texts_dev))


if __name__ == "__main__":
    main()
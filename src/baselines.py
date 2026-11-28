"""Baselines for DiCo-NLI Track 1. Inputs: text1/text2 only (no ids, no pair_id)."""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def load(data_dir: Path, split: str) -> pd.DataFrame:
    p = data_dir / split / f"dico_nli_{split}_track1_participant_labeled.csv"
    return pd.read_csv(p, keep_default_na=False)


def diff_text(a: str, b: str) -> tuple[str, str]:
    """Words only in a, words only in b (lowercased)."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return " ".join(sorted(wa - wb)), " ".join(sorted(wb - wa))


def views(df: pd.DataFrame):
    t1 = df["text1"].str.lower().tolist()
    t2 = df["text2"].str.lower().tolist()
    d = [diff_text(a, b) for a, b in zip(df["text1"], df["text2"])]
    only1 = [x[0] for x in d]
    only2 = [x[1] for x in d]
    return t1, t2, only1, only2


def write_preds(df: pd.DataFrame, labels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": df["instance_id"], "label": labels}).to_csv(path, index=False)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out_dir)

    train, dev = load(data_dir, "train"), load(data_dir, "dev")

    # 1) Majority class
    majority = train["label"].value_counts().idxmax()
    write_preds(dev, [majority] * len(dev), out / "dev_track1_majority_predictions.csv")

    # 2) TF-IDF + logistic regression
    vecs = [TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1) for _ in range(4)]
    tr_views, dv_views = views(train), views(dev)
    X_tr = hstack([v.fit_transform(x) for v, x in zip(vecs, tr_views)]).tocsr()
    X_dv = hstack([v.transform(x) for v, x in zip(vecs, dv_views)]).tocsr()

    clf = LogisticRegression(max_iter=2000, C=5.0, random_state=SEED)
    clf.fit(X_tr, train["label"])
    write_preds(dev, clf.predict(X_dv), out / "dev_track1_tfidf_predictions.csv")
    print("majority class used:", majority)


if __name__ == "__main__":
    main()
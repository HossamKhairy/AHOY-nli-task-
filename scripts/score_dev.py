"""Score a dev prediction file with the organizers' official scorer.
Usage: python scripts/score_dev.py --name majority
Expects results/dev_track1_<name>_predictions.csv"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="e.g. majority, tfidf")
    ap.add_argument("--organizers-dir", default="../SemEval-2027-Task-2-DiCo-NLI",
                    help="path to the cloned organizers' repo")
    args = ap.parse_args()

    org = (ROOT / args.organizers_dir).resolve()
    gold = org / "final_data" / "dev" / "dico_nli_dev_track1_reference.csv"
    pred = ROOT / "results" / f"dev_track1_{args.name}_predictions.csv"
    out = ROOT / "results" / f"dev_track1_{args.name}_scores"

    subprocess.run(
        [sys.executable, "-m", "evaluation_functions",
         "--gold", str(gold), "--predictions", str(pred), "--output-dir", str(out)],
        cwd=org, check=True,
    )
    print("\nscore files in:", out)


if __name__ == "__main__":
    main()
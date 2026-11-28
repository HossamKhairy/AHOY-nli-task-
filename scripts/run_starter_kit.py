"""Run the organizers' starter kit (patched copy in third_party/) on Track 1:
train on train, evaluate on dev, and score with the official scorer.
Reference run only; cite the organizers' starter kit in the paper.
Usage: python scripts/run_starter_kit.py --model distilbert-base-multilingual-cased --tag distilbert"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--tag", required=True, help="short name for the results folder")
    ap.add_argument("--organizers-dir", default="../SemEval-2027-Task-2-DiCo-NLI")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", default="5e-5")
    args = ap.parse_args()

    org = (ROOT / args.organizers_dir).resolve()
    data = org / "final_data"
    train = data / "train" / "dico_nli_train_track1_participant_labeled.csv"
    dev = data / "dev" / "dico_nli_dev_track1_participant_labeled.csv"
    ref = data / "dev" / "dico_nli_dev_track1_reference.csv"
    out = ROOT / "results" / f"starterkit_{args.tag}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", "main.py",
        "--model_path", args.model, "--tokenizer_path", args.model,
        "--do_train", "--train_path", str(train),
        "--do_dev", "--dev_path", str(dev),
        "--no-do_test",
        "--seed", str(args.seed),
        "--dropout", "0.1", "--warmup_pcrt", "0.01",
        "--lr", str(args.lr), "--batch_size", str(args.batch_size),
        "--wd", "1e-5", "--num_epochs", str(args.epochs),
        "--no-is_optuna_trial", "--max_length", "64",
        "--results_dir", str(out), "--reference_path", str(ref),
    ]

    # Make the organizers' evaluation_functions package importable by the kit
    env = dict(os.environ)
    env["PYTHONPATH"] = str(org) + os.pathsep + env.get("PYTHONPATH", "")

    subprocess.run(cmd, cwd=ROOT / "third_party" / "starter_kit", env=env, check=True)
    print("\nresults in:", out)


if __name__ == "__main__":
    main()
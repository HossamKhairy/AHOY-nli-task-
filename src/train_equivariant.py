import argparse, json, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score

sys.path.append(str(Path(__file__).resolve().parent))
from losses import ReversalEquivariantLoss

LABEL_LIST = ["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "EQUIVALENCE", "NEGATIVE_OTHER"]
LABEL_MAP = {l: i for i, l in enumerate(LABEL_LIST)}
REPO = Path(__file__).resolve().parent.parent


def default_data_root():
    """Organizers' data: $DICO_DATA_ROOT if set, else the sibling folder ../SemEval-2027-Task-2-DiCo-NLI/final_data."""
    env = os.environ.get("DICO_DATA_ROOT")
    return Path(env) if env else REPO.parent / "SemEval-2027-Task-2-DiCo-NLI" / "final_data"


DATA_ROOT = default_data_root()

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_config(path):
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(open(path))
    return json.load(open(path))

class DiCoDataset(Dataset):
    def __init__(self, df, tok, max_length, paired):
        self.t1 = df["text1"].astype(str).tolist()
        self.t2 = df["text2"].astype(str).tolist()
        self.ids = df["instance_id"].tolist()
        self.y = df["label"].map(LABEL_MAP).tolist() if "label" in df else [-1] * len(df)
        self.tok, self.max_length, self.paired = tok, max_length, paired

    def _enc(self, a, b):
        e = self.tok(a, b, truncation=True, max_length=self.max_length,
                     padding="max_length", return_tensors="pt")
        return e["input_ids"].squeeze(0), e["attention_mask"].squeeze(0)

    def __len__(self): return len(self.ids)

    def __getitem__(self, i):
        ids, mask = self._enc(self.t1[i], self.t2[i])
        item = {"input_ids": ids, "attention_mask": mask,
                "label": torch.tensor(self.y[i]), "instance_id": self.ids[i]}
        if self.paired:  # reversed view: swap the two texts
            r_ids, r_mask = self._enc(self.t2[i], self.t1[i])
            item["rev_input_ids"], item["rev_attention_mask"] = r_ids, r_mask
        return item

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", default=str(DATA_ROOT))
    ap.add_argument("--out_dir", default=str(REPO / "results"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = cfg["experiment_name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experiment: {name} | device: {device}")

    root = Path(args.data_root)
    train_df = pd.read_csv(root / "train/dico_nli_train_track1_participant_labeled.csv")
    dev_df = pd.read_csv(root / "dev/dico_nli_dev_track1_participant_labeled.csv")
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])

    paired = bool(cfg["use_paired_batch"])
    rev_on_ce = bool(cfg["train_on_reversed_twins"])
    perm = torch.tensor(cfg["rev_perm"], device=device)

    # Optional loss options (absent in the ablation configs, so A1-A3 are unchanged)
    cw = cfg.get("class_weights")           # 4 floats in LABEL_LIST order, e.g. [1, 1, 1, 2]
    if cw is not None:
        assert len(cw) == 4, "class_weights needs 4 values in LABEL_LIST order"
        assert cw[0] == cw[1], "BACKWARD and FORWARD weights must be equal (the reversed view swaps them)"
        cw = torch.tensor(cw, dtype=torch.float)
        print("class weights:", dict(zip(LABEL_LIST, cw.tolist())))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))

    train_ds = DiCoDataset(train_df, tok, cfg["max_length"], paired)
    dev_ds = DiCoDataset(dev_df, tok, cfg["max_length"], False)
    dev_loader = DataLoader(dev_ds, batch_size=cfg["batch_size"], shuffle=False)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    for seed in cfg["seeds"]:
        print(f"\n--- {name} | seed {seed} ---")
        seed_everything(seed)
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g)

        model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=4).to(device)
        crit = ReversalEquivariantLoss(rev_perm=cfg["rev_perm"], neg_label_id=cfg["neg_label_id"],
                                       lambda_cons=cfg["lambda_cons"], class_weights=cw,
                                       label_smoothing=label_smoothing).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        total = len(train_loader) * cfg["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

        for epoch in range(1, cfg["epochs"] + 1):
            model.train(); run = 0.0
            for b in train_loader:
                opt.zero_grad()
                y = b["label"].to(device)
                lo = model(input_ids=b["input_ids"].to(device),
                           attention_mask=b["attention_mask"].to(device)).logits
                loss = crit.ce(lo, y)
                if paired:
                    lr_ = model(input_ids=b["rev_input_ids"].to(device),
                                attention_mask=b["rev_attention_mask"].to(device)).logits
                    y_rev = perm[y]  # forward<->backward, others unchanged
                    cons = crit.consistency_loss(lo, lr_, y, y_rev)
                    sup = 0.5 * (loss + crit.ce(lr_, y_rev)) if rev_on_ce else loss
                    loss = sup + cfg["lambda_cons"] * cons
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); run += loss.item()
            print(f"Epoch {epoch}/{cfg['epochs']} | loss {run/len(train_loader):.4f}")

        model.eval(); preds, ids, tgts = [], [], []
        with torch.no_grad():
            for b in dev_loader:
                lo = model(input_ids=b["input_ids"].to(device),
                           attention_mask=b["attention_mask"].to(device)).logits
                preds += lo.argmax(-1).cpu().tolist()
                tgts += b["label"].tolist(); ids += b["instance_id"]
        print(f"Seed {seed} dev accuracy: {accuracy_score(tgts, preds):.4f}")

        out = out_dir / f"dev_track1_{name}_seed{seed}_predictions.csv"
        pd.DataFrame({"instance_id": ids, "label": [LABEL_LIST[p] for p in preds]}).to_csv(out, index=False)
        print("Saved", out)
        del model, opt; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

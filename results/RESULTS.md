# Dev results, Track 1 (English)

Official scorer, dev set: 660 instances, 277 reversible pairs. Our systems are mean ± std (population std) over seeds 42, 100 and 2027.

## Baselines (single runs)

| System | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Majority class (always FORWARD_ENTAILMENT) | 0.129 | 0.000 | 0.000 |
| TF-IDF + logistic regression | 0.501 | 0.809 | 0.520 |
| Starter kit, DistilBERT-multilingual, 1 epoch, seed 42 (CPU, ~11 min) | 0.417 | 0.386 | 0.292 |
| Starter kit, DistilBERT-multilingual, 3 epochs, seed 42 (Colab T4, ~1.5 min) | 0.610 | 0.693 | 0.599 |

The organizers did not publish baseline scores that we could find, so the starter-kit rows are our own runs of the organizers' starter kit.

## Our system: DeBERTa-v3-small ablations (3 seeds)

| Variant | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| A1 (CE only) | 0.7448 ± 0.0281 | 0.8111 ± 0.0145 | 0.7449 ± 0.0207 |
| A2 (CE + consistency) | 0.7565 ± 0.0246 | 0.8568 ± 0.0139 | 0.7786 ± 0.0168 |
| A3 (CE on both views + consistency) | 0.7718 ± 0.0115 | 0.8640 ± 0.0034 | 0.7882 ± 0.0061 |

## Submitted system on Codabench (dev phase)

A3, seed 2027 (submission ID 1080246, 2026-12-03): weighted F1 0.7874, SoftCons 0.8664, HardCons 0.7942. These match the local official scorer.

## Commands
- `python src/baselines.py --data-dir ../SemEval-2027-Task-2-DiCo-NLI/final_data`
- `python scripts/score_dev.py --name majority`
- `python scripts/score_dev.py --name tfidf`
- Ablations: see the README, section "Reproducing the results".

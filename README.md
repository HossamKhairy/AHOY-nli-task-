# SemEval-2027 Task 2: DiCo-NLI (Track 1, English)

Course project (NLP, Fall 2026). We fine-tune DeBERTa-v3-small for directional, reversal-consistent NLI between dictionary definitions, and compare three training variants.

## Contents
- [Approach](#approach)
- [Setup](#setup)
- [Data](#data)
- [Reproducing the results](#reproducing-the-results)
- [Results](#results)
- [Submission](#submission)
- [Registration](#registration)
- [AI-assistant declaration](#ai-assistant-declaration)
- [Contribution table](#contribution-table)
- [References](#references)

## Approach
Backbone: `microsoft/deberta-v3-small` with a 4-way classification head (BACKWARD_ENTAILMENT, FORWARD_ENTAILMENT, EQUIVALENCE, NEGATIVE_OTHER). The reversed view of a pair is built on the fly by swapping the two texts; FORWARD and BACKWARD labels swap, the others stay.

Three controlled variants (all other hyperparameters identical):
- **A1:** cross-entropy on the original view only.
- **A2:** A1 + symmetric-KL consistency loss between the original view and the reversed view (lambda = 0.5). The reversed view is used only for the consistency term.
- **A3:** A2 + cross-entropy on the reversed view as well.

At inference time each pair is classified independently, without twin IDs or order information. Fixed seeds: 42, 100, 2027 (in `configs/`).

## Setup
Python 3.12 and a CUDA GPU (we used a Colab T4) are required for training in reasonable time.
```bash
git clone https://github.com/HossamKhairy/dico-nli-semeval2027
cd dico-nli-semeval2027
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Dependencies are pinned in `requirements.txt` (torch 2.4.1, transformers 4.48.3, numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.2, pyyaml).

## Data
Clone the organizers' repository; the training script reads `final_data/` from it:
```bash
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI /content/SemEval-2027-Task-2-DiCo-NLI
```
The default data location is `/content/SemEval-2027-Task-2-DiCo-NLI/final_data`. To use another location pass `--data_root <path>/final_data` to the training script.

## Reproducing the results
Each command trains all three seeds of one variant and writes one dev predictions file per seed to `results/dev_track1_<experiment>_seed<k>_predictions.csv`:
```bash
python src/train_equivariant.py --config configs/ablation_1_deberta_v3_small_ce.yaml
python src/train_equivariant.py --config configs/ablation_2_deberta_v3_small_rev_cons.yaml
python src/train_equivariant.py --config configs/ablation_3_deberta_v3_small_sym_aug.yaml
```
Score each run with the official scorer (writes `results/dev_track1_<name>_scores/`):
```bash
for e in ablation_1_deberta_v3_small_ce ablation_2_deberta_v3_small_rev_cons ablation_3_deberta_v3_small_sym_aug; do
  for s in 42 100 2027; do python scripts/score_dev.py --name ${e}_seed${s}; done
done
python scripts/check_project.py --no-fetch
```
Expected runtime on a T4: roughly 30-60 minutes for all nine runs. GPU nondeterminism can change numbers in the last decimal places.

## Results
Dev set, mean ± std over 3 seeds (population std, ddof=0), official scorer. Test/leaderboard results are reported in the paper.

| Variant | Consistency weight (lambda) | CE on reversed view | Weighted F1 | Macro F1 | Soft | Hard |
|---|---|---|---|---|---|---|
| A1 (CE only) | 0.0 | No | 0.7448 ± 0.0281 | 0.7162 ± 0.0325 | 0.8111 ± 0.0145 | 0.7449 ± 0.0207 |
| A2 (CE + consistency) | 0.5 | No | 0.7565 ± 0.0246 | 0.7285 ± 0.0280 | 0.8568 ± 0.0139 | 0.7786 ± 0.0168 |
| A3 (CE on both views + consistency) | 0.5 | Yes | 0.7718 ± 0.0115 | 0.7467 ± 0.0114 | 0.8640 ± 0.0034 | 0.7882 ± 0.0061 |

Baselines (majority class, TF-IDF + linear model, organizers' DistilBERT starter kit) are in `results/RESULTS.md`.

## Submission
`submissions/dev_phase_submission.zip` contains `track1_predictions.csv` from variant A3, seed 2027 (the A3 seed with the highest dev weighted F1). Seed selection used dev data only.

## Registration
Codabench team name: **<FILL IN: exact registered team name>**. Registration proof: **<FILL IN: screenshot path or link>**.

## AI-assistant declaration
Google Colab Gemini and Anthropic Claude were used for coding assistance, debugging, and drafting documentation. The team reviewed and is responsible for all submitted code, results and text. <FILL IN: edit if this does not match what you actually used each tool for>

## Contribution table
| Member | Code and experiments owned |
|---|---|
| <FILL IN: name> | <FILL IN: experiments run, model/loss design, ablations, error analysis> |

## References
- Organizers' starter kit and data: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI
- He, P., Liu, X., Gao, J., & Chen, W. (2021). DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR 2021 (arXiv:2006.03654).
- He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543.

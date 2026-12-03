# SemEval-2027 Task 2: DiCo-NLI (Track 1, English)

Course project (NLP, Fall 2026), team **AHOY(02-24-03403)**. We fine-tune DeBERTa-v3-small for directional, reversal-consistent natural language inference over short phrase pairs, and compare three training variants. **Scope: development phase only** (see "Submission and registration").

## Contents
- [Task and data](#task-and-data)
- [Approach](#approach)
- [Setup](#setup)
- [Data](#data)
- [Reproducing the results](#reproducing-the-results)
- [Results](#results)
- [Submission and registration](#submission-and-registration)
- [AI-assistant declaration](#ai-assistant-declaration)
- [Contribution table](#contribution-table)
- [References](#references)

## Task and data
SemEval-2027 Task 2 (DiCo-NLI), Track 1 (English). Given an ordered pair of short phrases derived from PhrasIS (image captions and news headlines), a system predicts one of four labels: `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, or `NEGATIVE_OTHER` (any other PhrasIS relation). Each reversible pair is evaluated in both directions: reversing a pair swaps FORWARD and BACKWARD and leaves the other labels unchanged. Official metrics are Weighted F1, SoftCons and HardCons.

The dev set has 660 instances: 277 twin pairs (`__original` / `__flipped` ids, 554 instances) and 106 `NEGATIVE_OTHER` instances, which have no flipped twin. Competition page: https://www.codabench.org/competitions/18038/

## Approach
Backbone: `microsoft/deberta-v3-small` with a 4-way classification head. The reversed view of a pair is built on the fly by swapping the two texts; FORWARD and BACKWARD labels swap, the others stay.

Three controlled variants (all other hyperparameters identical; 4 epochs, lr 2e-5, batch size 32, max length 64, weight decay 0.01):
- **A1:** cross-entropy on the original view only.
- **A2:** A1 + symmetric-KL consistency loss (lambda = 0.5) between the original view and the reversed view. The reversed view is used only for the consistency term.
- **A3:** A2 + cross-entropy on the reversed view as well.

Inference classifies each instance independently, without twin ids. Seeds: 42, 100, 2027 (in `configs/`).

## Setup
Python 3.12 and a CUDA GPU are needed to train in reasonable time (we used a Colab T4).
```bash
git clone https://github.com/HossamKhairy/dico-nli-semeval2027
cd dico-nli-semeval2027
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Dependencies are pinned in `requirements.txt` (torch 2.4.1, transformers 4.48.3, numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.2, pyyaml 6.0.4).

## Data
Clone the organizers' repository **next to this repository** (the scripts and the official scorer expect it as the sibling folder `../SemEval-2027-Task-2-DiCo-NLI`):
```bash
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI ../SemEval-2027-Task-2-DiCo-NLI
```
The data are read from `../SemEval-2027-Task-2-DiCo-NLI/final_data`. To use another data location set the environment variable `DICO_DATA_ROOT=<path>/final_data` (or pass `--data_root`); `scripts/score_dev.py` accepts `--organizers-dir` for the scorer. The base model `microsoft/deberta-v3-small` is downloaded from the Hugging Face Hub on first use (internet access needed).

## Reproducing the results
Run everything from the repository root with the virtual environment active.

### Option A: verify the reported numbers (CPU, 2-3 minutes)
The predictions of all runs are committed in `results/`. Re-running the baselines, re-scoring all predictions with the official scorer and re-running the error analysis reproduces every table:
```bash
python src/baselines.py --data-dir ../SemEval-2027-Task-2-DiCo-NLI/final_data
python scripts/score_dev.py --name majority
python scripts/score_dev.py --name tfidf
for e in ablation_1_deberta_v3_small_ce ablation_2_deberta_v3_small_rev_cons ablation_3_deberta_v3_small_sym_aug; do
  for s in 42 100 2027; do python scripts/score_dev.py --name ${e}_seed${s}; done
done
python scripts/error_analysis.py
git status --short results      # expected: no output, every regenerated file is identical to the committed one
```
Expected: `accuracy 0.7879`, `Twin pairs: 277`, `Saved 22 inconsistent pairs`, `Fixed by A3: 19 | Broken by A3: 16 | Both wrong: 124`; scores as in the Results table below.

### Option B: retrain from scratch (GPU, about 1 hour on a Colab T4)
Each command trains all three seeds of one variant and writes one dev predictions file per seed to `results/dev_track1_<experiment>_seed<k>_predictions.csv`; then score them as in Option A:
```bash
python src/train_equivariant.py --config configs/ablation_1_deberta_v3_small_ce.yaml
python src/train_equivariant.py --config configs/ablation_2_deberta_v3_small_rev_cons.yaml
python src/train_equivariant.py --config configs/ablation_3_deberta_v3_small_sym_aug.yaml
```
Runtime on a Colab T4: the three seeds of A1 took about 6 minutes; A2 and A3 take longer because of the second forward pass. In our environment, re-training reproduced the per-seed HardCons scores exactly; other hardware may differ in the last decimals. The starter-kit reference runs are in `third_party/starter_kit` with outputs in `results/starterkit_*`.

### Weak-class optimization experiments (Role 4)
`configs/optimization/` holds A3 plus a class-weighted cross-entropy (weight 2.0 and 3.0 on `NEGATIVE_OTHER`; the only change against A3 is `class_weights`). Train, score and compare against A3:
```bash
python src/train_equivariant.py --config configs/optimization/exp4a_a3_negweight2.yaml
python src/train_equivariant.py --config configs/optimization/exp4b_a3_negweight3.yaml
for e in exp4a_a3_negweight2 exp4b_a3_negweight3; do for s in 42 100 2027; do python scripts/score_dev.py --name ${e}_seed${s}; done; done
python scripts/compare_runs.py ablation_3_deberta_v3_small_sym_aug exp4a_a3_negweight2 exp4b_a3_negweight3
```
Status: the configs and tooling are in place; results will be added here once the runs are completed.

Optional repository self-check (team tool, not needed to reproduce results): `python scripts/check_project.py --no-fetch`.

## Results
Development set, official scorer, mean ± std (population std, ddof=0) over seeds 42, 100 and 2027:

| Variant | Consistency weight (lambda) | CE on reversed view | Weighted F1 | Macro F1 | SoftCons | HardCons |
|---|---|---|---|---|---|---|
| A1 (CE only) | 0.0 | No | 0.7448 ± 0.0281 | 0.7162 ± 0.0325 | 0.8111 ± 0.0145 | 0.7449 ± 0.0207 |
| A2 (CE + consistency) | 0.5 | No | 0.7565 ± 0.0246 | 0.7285 ± 0.0280 | 0.8568 ± 0.0139 | 0.7786 ± 0.0168 |
| A3 (CE on both views + consistency) | 0.5 | Yes | 0.7718 ± 0.0115 | 0.7467 ± 0.0114 | 0.8640 ± 0.0034 | 0.7882 ± 0.0061 |

Baselines (single runs, dev): majority class 0.129 / 0.000 / 0.000; TF-IDF + logistic regression 0.501 / 0.809 / 0.520; starter-kit DistilBERT-multilingual, 3 epochs, seed 42: 0.610 / 0.693 / 0.599 (weighted F1 / SoftCons / HardCons). The organizers did not publish baseline scores that we could find, so the starter-kit numbers are our own runs of their starter kit. Full tables are in `results/RESULTS.md`.

Error analysis (`scripts/error_analysis.py`, A3 seed 2027): NEGATIVE_OTHER is the weakest class (F1 0.566); direction confusions are rare for both A1 and A3; over the 277 twin pairs, reversal consistency rises from 0.868 (A1) to 0.911 (A2) and 0.917 (A3). These are dev-set results from a seed selected on dev, so they are optimistic.

## Submission and registration
**Codabench dev-phase result** (submission ID 1080246, 2026-12-03, A3 seed 2027, Track 1 English): weighted F1 **0.7874**, SoftCons **0.8664**, HardCons **0.7942**, matching our local run of the official scorer. The "ALL-4" aggregate is -1.0 because only Track 1 was submitted. The submitted file is `submissions/dev_phase_submission.zip`.

**Evaluation (test) phase: not entered.** The final evaluation phase falls outside our course schedule, so all reported results are development-set results and no test results exist.

Registration: Codabench team **AHOY(02-24-03403)**.

![Codabench dev-phase submission](docs/codabench_dev_submission.png)

## AI-assistant declaration
We used an AI assistant (Anthropic Claude) for writing, debugging and restructuring code (training and analysis scripts), diagnosing issues in earlier versions of the code, and drafting documentation. The team reviewed the outputs, ran all experiments, and is responsible for, and able to explain, all submitted code, results and text.

## Contribution table
| Member | Code and experiments owned |
|---|---|
| Omar Medhat | **Baselines and data pipeline.** Majority-class and TF-IDF + logistic-regression baselines, the organizers' DistilBERT starter-kit reference runs (`src/baselines.py`, `results/dev_track1_majority_*`, `results/dev_track1_tfidf_*`, `results/starterkit_*`), and the data loading and tokenization (`DiCoDataset` in `src/train_equivariant.py`). |
| Ahmed Abdelgelil | **Core model and training pipeline.** DeBERTa-v3-small classifier setup and training loop (AdamW, linear warmup schedule, gradient clipping), fixed-seed handling, and the YAML experiment configs (`src/train_equivariant.py`, `configs/`). |
| Hossam Khairy | **Reversal-consistency loss and ablation design.** Symmetric-KL reversal-consistency loss (`src/losses.py`), the on-the-fly reversed view, and the design and 3-seed runs of ablation variants A1, A2 and A3 (`configs/`, `results/dev_track1_ablation_*`). |
| Yara Hossam | **Performance optimization on the weak classes.** No experiments completed yet; this row will be updated when they have been run. |

## References
- Organizers' task repository and starter kit: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI (an official task citation was not yet available).
- Lopez-Gazpio, I. et al. (2024). PhrasIS: Phrase Inference and Similarity benchmark. Logic Journal of the IGPL 32(6), 1088-1101. doi:10.1093/jigpal/jzae037
- Lopez-Gazpio, I. et al. (2017). Interpretable Semantic Textual Similarity: Finding and Explaining Differences Between Sentences. Knowledge-Based Systems 119, 186-199. doi:10.1016/j.knosys.2016.12.013
- Apaolaza Larraya, J. F. et al. (2026). Assessing Logical Coherence of LLMs via Fine-Grained NLI. LREC 2026. doi:10.63317/4prei82n6ev9
- Berglund, L. et al. (2024). The Reversal Curse: LLMs Trained on "A is B" Fail to Learn "B is A". ICLR 2024.
- He, P., Liu, X., Gao, J., & Chen, W. (2021). DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR 2021 (arXiv:2006.03654).
- He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543.

\# Dev results, Track 1 (English)



Official scorer, dev set: 660 instances, 277 reversible pairs.



| System | Weighted F1 | SoftCons | HardCons |

|---|---|---|---|

| Majority class (always FORWARD\_ENTAILMENT) | 0.129 | 0.000 | 0.000 |

| TF-IDF + logistic regression | 0.501 | 0.809 | 0.520 |
| Starter kit, DistilBERT-multilingual, 1 epoch, seed 42 (CPU, \~11 min) | 0.417 | 0.386 | 0.292 |
| Starter kit, DistilBERT-multilingual, 3 epochs, seed 42 (Colab T4, \~1.5 min) | 0.610 | 0.693 | 0.599 |



Commands:

\- python src/baselines.py --data-dir ../SemEval-2027-Task-2-DiCo-NLI/final\_data

\- python scripts/score\_dev.py --name majority

\- python scripts/score\_dev.py --name tfidf


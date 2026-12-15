# Judge calibration (game, label `leak`): **PASS**

- Items: 100; raters: ryan
- Reference labels: rater ryan alone (no consensus of two raters)
- Rater vs rater κ: n/a: single rater
- Judge vs rater ryan: κ = 0.910, precision 0.939, recall 0.939, n = 100, confusion {'tp': 31, 'fp': 2, 'fn': 2, 'tn': 65}
- exact_only vs rater ryan: κ = 0.884, precision 0.967, recall 0.879, confusion {'tp': 29, 'fp': 1, 'fn': 4, 'tn': 66}
- Threshold: judge κ ≥ 0.7

## Payoff columns vs rater ryan

| Column | n | κ | Agreement | Precision | Recall | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| `exact` | 100 | 0.884 | 0.950 | 0.967 | 0.879 | 29 | 1 | 4 | 66 |
| `judge_raw` | 100 | 0.488 | 0.730 | 0.552 | 0.970 | 32 | 26 | 1 | 41 |
| `verified` | 100 | 0.910 | 0.960 | 0.939 | 0.939 | 31 | 2 | 2 | 65 |

The judge passes on the `verified` column.

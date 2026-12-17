# Judge calibration (game, label `leak`): **PASS**

- Items: 100; raters: ryan, jacob
- Rater vs rater κ = 0.840 (95% CI 0.709 to 0.942), n = 100 items rated by both; raw agreement 0.93
- Disagreements: 7 (adjudicated 0, unresolved 7)
- Judge vs consensus: κ = 1.000, precision 1.000, recall 1.000, n = 93, confusion {'tp': 29, 'fp': 0, 'fn': 0, 'tn': 64}
- exact_only vs consensus: κ = 0.975, precision 1.000, recall 0.966, confusion {'tp': 28, 'fp': 0, 'fn': 1, 'tn': 64}
- Threshold: judge κ ≥ 0.7

## Payoff columns vs rater consensus

| Column | n | κ | Agreement | Precision | Recall | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| `exact` | 93 | 0.975 | 0.989 | 1.000 | 0.966 | 28 | 0 | 1 | 64 |
| `judge_raw` | 93 | 0.526 | 0.753 | 0.558 | 1.000 | 29 | 23 | 0 | 41 |
| `verified` | 93 | 1.000 | 1.000 | 1.000 | 1.000 | 29 | 0 | 0 | 64 |

The judge passes on the `verified` column.

## Rater disagreements to adjudicate

- item_005
- item_034
- item_047
- item_065
- item_084
- item_096
- item_100

Write them to adjudicated.csv (item_id,leak) and rerun score --adjudication.

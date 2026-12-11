# HW4 — Aggregate held-out evaluation

The deployed anatomy-aware checkpoint was selected using validation macro F1 across training seeds. Its selected seed was **2026**.

Held-out test total: **136**; correct: **78**; incorrect: **58**.
Selected-checkpoint test accuracy: **57.35%**; macro F1: **0.447**; MCI recall: **10.26%**.

## Confusion matrix (rows = truth, columns = prediction)

| True \ Predicted | CN | MCI | AD_TRAJECTORY |
|---|---:|---:|---:|
| CN | 64 | 5 | 3 |
| MCI | 30 | 4 | 5 |
| AD_TRAJECTORY | 11 | 4 | 10 |

## Representative outcome *types* (not individual participant records)

- **Typical success category:** True CN predicted CN (**64** test observations).
- **Typical failure category:** True MCI predicted CN (**30** test observations).
- **MCI failure analysis:** Of 39 MCI observations, the model correctly identified **4**; its most frequent MCI misclassification was **MCI → CN** (**30** observations).

## Reporting caveats

- The items above summarize confusion-matrix categories, not identifiable individual cases.
- Public demonstration profiles are aggregate/synthetic illustrations; do not describe them as actual held-out participants.
- The three-seed *mean test metrics* differ from the single validation-selected checkpoint results above. Do not mix them in one comparison.
- The same historical test partition was examined in earlier homework; these results are exploratory rather than confirmatory.
- Splits are by observation; repeat observations from the same participant, if present, could cause leakage.
- The tool is a research/teaching demonstration, not a diagnostic device.

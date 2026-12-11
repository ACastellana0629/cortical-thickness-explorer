# HW4 — Anatomy-aware cortical-thickness classifier

Run from the repository root, in the existing `cortical-hw3` Python environment:

```bash
python -m hw4.model
python -m hw4.run_experiments
cat hw4/results/summary.csv
```

## Design rationale

The HW2 baseline mixes 68 cortical-thickness inputs in one MLP. Our new
architecture first groups *paired* left/right cortical measurements into five
broad anatomical categories (frontal, temporal, parietal, occipital,
cingulate/insula). Each group uses the **same encoder** for left and right
hemispheres, then combines both learned representations. A shared classifier
combines all group embeddings. **No gates** or attention layers are used.

We hypothesize that the grouping acts as a useful inductive bias: regional
patterns can be learned within anatomical categories before exchanging
information globally. This hypothesis could fail if predictive patterns span
multiple categories or if 633 training observations are insufficient.

## Ablation

`random_groups` uses the **identical network structure and parameter count**,
but fixes a different random assignment of each left/right region pair to
groups of the same sizes. If both models perform similarly, that weakens the
claim that the anatomical organization is useful, even if either beats HW2.

Group assignments are coarse and pragmatic, not a definitive neuroanatomical
parcellation. For example, fusiform and paracentral regions can span customary
lobe boundaries.

## Experiment controls

- Fixed stratified 70%/15%/15% row-level split (seed 42).
- Train-only input scaling; never refit scaling on validation/test.
- Seeds: 42, 123, 2026 for random initialization/dropout/minibatches.
- AdamW 0.001, weight decay 0.0001, batch size 64, cross-entropy objective.
- Early stopping on validation loss, patience 40, max 300 epochs.
- Metrics: overall accuracy, balanced accuracy, macro F1, MCI recall,
  and aggregate confusion matrices.
- The best anatomy-aware checkpoint is selected by **validation macro F1**,
  not test performance.

## Outputs

- `hw4/results/per_seed.csv` — results for all nine training runs.
- `hw4/results/summary.csv` — means and sample SDs across seeds.
- `hw4/results/evaluation.json` — aggregate confusion matrices and caveats.
- `hw4/results/loss_curves_seed42.png` — loss curves from first seed.
- `hw4/models/anatomy_model.pt` — trained weights for app integration.
- `hw4/models/anatomy_preprocessing.json` — train-derived standardizer.

Training needs your local `private_data/` folder. **Never commit the private
research inputs** or participant-level scans. The scripts only write aggregate
results, trained model parameters, and train-derived scaling statistics.

## Limitations

A row-level split may not separate repeated scans from the same participant;
this can overestimate generalization. The test set has been viewed in earlier
assignments, so comparisons are exploratory. These predictions are research
prototypes, not clinical diagnoses. Use a participant-level split and an
independent cohort before making any scientific or clinical claims.

## Next phase

Once trained, integrate the saved model into the FastAPI backend behind a new
`/predict-hw4` endpoint while preserving the existing `/predict` route.
Then let the frontend switch between the HW2 and HW4 models, display class
probabilities and aggregate evaluation, and validate inputs/errors.

# HW4 application integration (additive)

Run from the repository root with your HW4 training completed:

```bash
conda activate cortical-hw3
python -m hw4.integrate_app
```

The installer modifies only `backend/app.py` and `src/components/PredictionPanel.jsx`, after validating both insertion points and backing them up under `hw4/backups/`.

- Keeps the existing HW2 `/predict` route.
- Adds HW4 `/predict-hw4`, `/hw4/model-info`, and `/hw4/comparison` routes.
- Adds an HW2/HW4 model selector and experimental performance table to the existing React Prediction Panel.
- Uses only aggregate demo profiles. Does not expose the participant-level training data.

With the two development servers still running:

```bash
curl http://127.0.0.1:8000/hw4/model-info
curl http://127.0.0.1:8000/hw4/comparison
```

Open http://localhost:5173 and select the HW4 model in the prediction panel.

If the integration fails to match your newer local React code, it stops *before* making changes. Send the error rather than overwriting your edits.

## Important limitations

- Aggregate demonstration inputs lack individual ground-truth diagnoses; they illustrate model workflow, **not** success/failure validation cases.
- The fixed row-level split can share participants between sets if multiple sessions exist. Repeated test inspection across homework assignments makes comparisons exploratory.
- Selection of the anatomy checkpoint uses validation macro F1 among its three training seeds; it does not select the overall best architecture by test performance.
- Model output probabilities are not clinically calibrated risk estimates.
- No clinical deployment should be inferred.

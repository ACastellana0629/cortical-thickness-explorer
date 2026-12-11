# DS7400 HW4 finishing checklist

## Evaluate without exporting participant data

From the project root, run `python -m hw4.analyze_errors`. Use `hw4/results/selected_checkpoint_confusion.png` and `hw4/results/selected_checkpoint_error_analysis.md` for the report's failure analysis. These provide aggregate outcome *types*, not per-person case records.

Keep the difference clear between **three-seed means** (`hw4/results/summary.csv`) and metrics for the **single deployed checkpoint** (`hw4/results/selected_checkpoint_error_analysis.md`).

## End-to-end application checks

- `npm run build` succeeds.
- `curl http://127.0.0.1:8000/health` returns HTTP 200.
- `curl http://127.0.0.1:8000/hw4/model-info` returns the selected checkpoint and class list.
- `curl http://127.0.0.1:8000/hw4/comparison` returns the three architecture comparisons.
- The five anatomical filters update the displayed regions and can be reset to All regions.
- The model selector switches between HW2 and HW4 without error.
- The provided aggregate demo profiles can be submitted to both models, and output probabilities display.
- Invalid input triggers a visible error rather than a blank or crashed page.
- Do not publish raw `private_data/`, participant-level inputs or predictions.

## Report (3–5 pages)

1. Introduction / task, data and privacy limits.
2. Application workflow / React visualizations / FastAPI model endpoint.
3. HW2 MLP vs HW3 gated model vs HW4 anatomical shared-weight five-group model; why anatomy and why non-gated.
4. Controlled experiments: 633/136/136 split; 3 seeds; baseline + size-matched shuffled groups; accuracy, balanced accuracy, macro F1, MCI recall; confusion matrix and failure analysis.
5. Discussion: anatomy 59.31% mean test accuracy vs baseline 54.17%, random grouping 58.58%; anatomy *validation macro F1* (0.4856) lower than baseline (0.5026); cannot attribute gain exclusively to anatomy. MCI recall remains low.
6. AI-use disclosure: identify actual model(s), tasks used for, how you interacted and honest approximate hours. Do not invent session hours.

## Demo video (4–5 minutes)

- Introduce what the Explorer does and its limitations (0:00–0:35).
- Tour 3D viewer and anatomical group selection (0:35–1:30).
- Demonstrate selection of aggregate profile, HW2/HW4 model switching, predictions, and input validation (1:30–2:40).
- Explain shared hemisphere encoders, five groups, and ungated global classifier (2:40–3:25).
- Show `summary.csv` and confusion matrix: comparison, MCI failure, and limits (3:25–4:35).
- Conclude and highlight future work (4:35–4:55).

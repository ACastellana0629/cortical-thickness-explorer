"""Aggregate-only HW4 evaluation and representative success/failure categories.

Run from repository root:
    python -m hw4.analyze_errors

Reads the existing results/evaluation.json from run_experiments.py. Does not
load or export participant-level features, predictions, or identifiers.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "hw4" / "results"
SOURCE = RESULTS / "evaluation.json"
LABELS_FALLBACK = ["CN", "MCI", "AD_TRAJECTORY"]


def compare(result, labels):
    cm = np.asarray(result["test"]["confusion_matrix"], dtype=int)
    k = len(labels)
    if cm.shape != (k, k) or np.any(cm < 0):
        raise ValueError(f"Unexpected confusion matrix for {result['architecture']}: {cm}")
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    per_class = []
    for i, label in enumerate(labels):
        precision = float(cm[i, i] / col_sums[i]) if col_sums[i] else 0.0
        recall = float(cm[i, i] / row_sums[i]) if row_sums[i] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({"class": label, "total": int(row_sums[i]), "correct": int(cm[i, i]),
                          "incorrect": int(row_sums[i] - cm[i, i]), "precision": precision,
                          "recall": recall, "f1": f1})
    return cm, per_class


def draw_confusion(cm, labels, dest, title):
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    fig.colorbar(im, ax=ax, label="Test observations", shrink=0.8)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if cm[i,j] > cm.max() * .58 else "black"
            ax.text(j, i, str(cm[i,j]), ha="center", va="center", color=color, fontsize=13,
                    fontweight="bold" if i == j else "normal")
    fig.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    if not SOURCE.exists():
        raise SystemExit("Missing hw4/results/evaluation.json. First run: python -m hw4.run_experiments")
    eval_data = json.loads(SOURCE.read_text(encoding="utf-8"))
    labels = list(eval_data.get("label_order", LABELS_FALLBACK))
    selected_seed = eval_data["chosen_anatomy_checkpoint_seed_by_validation_f1"]
    results = eval_data["results"]
    selected = next((r for r in results if r["architecture"] == "anatomy_aware"
                     and r["seed"] == selected_seed), None)
    if selected is None:
        raise RuntimeError("Cannot locate the validation-selected anatomy-aware checkpoint metrics")
    cm, per_class = compare(selected, labels)
    RESULTS.mkdir(exist_ok=True, parents=True)
    figure = RESULTS / "selected_checkpoint_confusion.png"
    draw_confusion(cm, labels, figure, f"Anatomy-aware model: held-out test set (seed {selected_seed})")
    out_csv = RESULTS / "selected_checkpoint_per_class.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class[0].keys()))
        writer.writeheader(); writer.writerows(per_class)
    success = [(int(cm[i,i]), labels[i], labels[i]) for i in range(len(labels))]
    errors = [(int(cm[i,j]), labels[i], labels[j]) for i in range(len(labels))
              for j in range(len(labels)) if i != j]
    success.sort(reverse=True)
    errors.sort(reverse=True)
    top_success = next((x for x in success if x[0] > 0), None)
    top_error = next((x for x in errors if x[0] > 0), None)
    lines = [
        "# HW4 — Aggregate held-out evaluation",
        "",
        f"The deployed anatomy-aware checkpoint was selected using validation macro F1 across training seeds. Its selected seed was **{selected_seed}**.",
        "",
        f"Held-out test total: **{int(cm.sum())}**; correct: **{int(cm.trace())}**; incorrect: **{int(cm.sum()-cm.trace())}**.",
        f"Selected-checkpoint test accuracy: **{selected['test']['accuracy']*100:.2f}%**; macro F1: **{selected['test']['macro_f1']:.3f}**; MCI recall: **{selected['test']['mci_recall']*100:.2f}%**.",
        "",
        "## Confusion matrix (rows = truth, columns = prediction)",
        "",
        "| True \\ Predicted | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for i, name in enumerate(labels):
        lines.append("| " + name + " | " + " | ".join(str(int(x)) for x in cm[i]) + " |")
    lines.extend(["", "## Representative outcome *types* (not individual participant records)", ""])
    if top_success:
        n, actual, pred = top_success
        lines.append(f"- **Typical success category:** True {actual} predicted {pred} (**{n}** test observations).")
    if top_error:
        n, actual, pred = top_error
        lines.append(f"- **Typical failure category:** True {actual} predicted {pred} (**{n}** test observations).")
    i = labels.index("MCI") if "MCI" in labels else None
    if i is not None:
        j = int(np.argmax(np.where(np.arange(len(labels)) == i, -1, cm[i])))
        lines.append(f"- **MCI failure analysis:** Of {int(cm[i].sum())} MCI observations, the model correctly identified **{int(cm[i,i])}**; "
                     f"its most frequent MCI misclassification was **MCI → {labels[j]}** (**{int(cm[i,j])}** observations).")
    lines.extend(["", "## Reporting caveats", "",
                  "- The items above summarize confusion-matrix categories, not identifiable individual cases.",
                  "- Public demonstration profiles are aggregate/synthetic illustrations; do not describe them as actual held-out participants.",
                  "- The three-seed *mean test metrics* differ from the single validation-selected checkpoint results above. Do not mix them in one comparison.",
                  "- The same historical test partition was examined in earlier homework; these results are exploratory rather than confirmatory.",
                  "- Splits are by observation; repeat observations from the same participant, if present, could cause leakage.",
                  "- The tool is a research/teaching demonstration, not a diagnostic device.",
                  ""])
    out_md = RESULTS / "selected_checkpoint_error_analysis.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:18]))
    print(f"\nSaved: {figure.relative_to(ROOT)}, {out_csv.relative_to(ROOT)}, {out_md.relative_to(ROOT)}")

if __name__ == "__main__":
    main()

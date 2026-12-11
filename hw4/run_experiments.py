"""Compare HW2 MLP with HW4 anatomical and size-matched random grouping.

From repository root: python -m hw4.run_experiments

Uses local private_data/ for training but NEVER saves IDs, raw observations,
individual predictions or individual-level cortical-thickness measurements.
Does not overwrite any HW2/HW3 model or output.
"""
from __future__ import annotations

import copy
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.data import GROUP_ORDER, load_modeling_data
from training.model import CorticalMLP
from hw4.model import ANATOMICAL_GROUPS, AnatomyAwareMLP, parameter_count

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "hw4" / "results"
MODEL_DIR = ROOT / "hw4" / "models"
SPLIT_SEED = 42
TRAINING_SEEDS = (42, 123, 2026)
BATCH_SIZE = 64
LR = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 300
PATIENCE = 40


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def randomized_groups() -> dict[str, list[str]]:
    """One fixed ablation: shuffle paired regions into equal-sized groups."""
    all_regions = [r for values in ANATOMICAL_GROUPS.values() for r in values]
    rng = np.random.default_rng(314159)
    shuffled = list(rng.permutation(all_regions))
    offsets = 0
    result = {}
    for name, regions in ANATOMICAL_GROUPS.items():
        n = len(regions)
        result[name] = shuffled[offsets:offsets + n]
        offsets += n
    return result


def load_split():
    xdf, yser, feature_names, metadata = load_modeling_data()
    x, y = xdf.to_numpy(dtype=np.float32), yser.to_numpy(dtype=np.int64)
    indices = np.arange(len(y))
    train, temp = train_test_split(indices, test_size=0.30, random_state=SPLIT_SEED, stratify=y)
    val, test = train_test_split(temp, test_size=0.5, random_state=SPLIT_SEED, stratify=y[temp])
    scaler = StandardScaler().fit(x[train])
    split = {
        name: (scaler.transform(x[idx]).astype(np.float32), y[idx])
        for name, idx in (("train", train), ("validation", val), ("test", test))
    }
    return split, list(feature_names), scaler, metadata


def build_model(name: str, feature_names: list[str]) -> nn.Module:
    if name == "hw2_baseline":
        return CorticalMLP(input_dim=68, hidden_dims=(32, 16), num_classes=3, dropout=0.2)
    if name == "anatomy_aware":
        return AnatomyAwareMLP(feature_names, ANATOMICAL_GROUPS)
    if name == "random_groups":
        return AnatomyAwareMLP(feature_names, randomized_groups())
    raise ValueError(f"Unexpected architecture: {name}")


def calculate(y, pred):
    recalls = recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mci_recall": float(recalls[1]),
        "recall_per_group": {name: float(r) for name, r in zip(GROUP_ORDER, recalls)},
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def assess(model: nn.Module, x: np.ndarray, y: np.ndarray, criterion: nn.Module):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32))
        loss = criterion(logits, torch.tensor(y, dtype=torch.long)).item()
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
    return {"loss": float(loss), **calculate(y, predictions)}


def train_model(name: str, seed: int, split, feature_names):
    set_seed(seed)
    model = build_model(name, feature_names)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    x_train, y_train = split["train"]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    history = []
    since_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        train_eval = assess(model, *split["train"], criterion)
        valid_eval = assess(model, *split["validation"], criterion)
        history.append({
            "epoch": epoch,
            "train_loss": train_eval["loss"],
            "validation_loss": valid_eval["loss"],
        })
        if valid_eval["loss"] < best_loss - 1e-9:
            best_loss = valid_eval["loss"]
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            since_improvement = 0
        else:
            since_improvement += 1
        if since_improvement >= PATIENCE:
            break

    if best_weights is None:
        raise RuntimeError("No checkpoint saved")
    model.load_state_dict(best_weights)
    metrics = {part: assess(model, *split[part], criterion) for part in split}
    return model, {
        "architecture": name,
        "seed": seed,
        "parameters": parameter_count(model),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train": metrics["train"],
        "validation": metrics["validation"],
        "test": metrics["test"],
        "history": history,
    }


def save_figure(results):
    first_seed = [r for r in results if r["seed"] == TRAINING_SEEDS[0]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in first_seed:
        x = [p["epoch"] for p in r["history"]]
        ax[0].plot(x, [p["train_loss"] for p in r["history"]], label=r["architecture"])
        ax[1].plot(x, [p["validation_loss"] for p in r["history"]], label=r["architecture"])
    for sub, title in zip(ax, ("Training loss", "Validation loss")):
        sub.set_title(title)
        sub.set_xlabel("Epoch")
        sub.set_ylabel("Cross-entropy loss")
        sub.legend(fontsize=8)
        sub.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curves_seed42.png", dpi=160)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    split, names, scaler, cohort = load_split()
    print("HW4: grouped anatomy vs matched-size random grouping vs HW2 MLP")
    print("Fixed split:", {part: len(y) for part, (_, y) in split.items()})
    print("Anatomical regions per group:", {k: len(v) for k, v in ANATOMICAL_GROUPS.items()})

    all_results = []
    best_anatomy_val_f1 = float("-inf")
    checkpoint_seed = None
    for seed in TRAINING_SEEDS:
        for architecture in ("hw2_baseline", "anatomy_aware", "random_groups"):
            print(f"Training {architecture} with seed {seed} ...", flush=True)
            model, result = train_model(architecture, seed, split, names)
            all_results.append(result)
            v = result["validation"]; t = result["test"]
            print(f"  selected epoch {result['best_epoch']}, val F1={v['macro_f1']:.3f}, "
                  f"test accuracy={t['accuracy']:.3f}, test F1={t['macro_f1']:.3f}, "
                  f"MCI recall={t['mci_recall']:.3f}", flush=True)
            if architecture == "anatomy_aware" and v["macro_f1"] > best_anatomy_val_f1:
                best_anatomy_val_f1 = v["macro_f1"]
                checkpoint_seed = seed
                # Trained checkpoint and aggregate training-set standardizer; no raw observations.
                torch.save({
                    "state_dict": model.state_dict(),
                    "feature_names": names,
                    "groups": ANATOMICAL_GROUPS,
                    "width": 12, "global_width": 24, "dropout": 0.20,
                    "class_names": GROUP_ORDER,
                    "selection_seed": seed,
                    "best_epoch": result["best_epoch"],
                }, MODEL_DIR / "anatomy_model.pt")
                (MODEL_DIR / "anatomy_preprocessing.json").write_text(json.dumps({
                    "feature_names": names,
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "class_names": GROUP_ORDER,
                }, indent=2))

    fields = ["architecture", "seed", "parameters", "best_epoch", "test_accuracy",
              "test_balanced_accuracy", "test_macro_f1", "test_mci_recall", "validation_macro_f1"]
    table = [{
        "architecture": r["architecture"], "seed": r["seed"], "parameters": r["parameters"],
        "best_epoch": r["best_epoch"], "test_accuracy": r["test"]["accuracy"],
        "test_balanced_accuracy": r["test"]["balanced_accuracy"],
        "test_macro_f1": r["test"]["macro_f1"], "test_mci_recall": r["test"]["mci_recall"],
        "validation_macro_f1": r["validation"]["macro_f1"],
    } for r in all_results]
    write_csv(RESULTS / "per_seed.csv", table, fields)

    summary = []
    metric_columns = ["test_accuracy", "test_balanced_accuracy", "test_macro_f1", "test_mci_recall", "validation_macro_f1"]
    for name in ("hw2_baseline", "anatomy_aware", "random_groups"):
        rows = [r for r in table if r["architecture"] == name]
        entry = {"architecture": name, "parameters": rows[0]["parameters"], "n_seeds": len(rows)}
        for column in metric_columns:
            values = np.asarray([row[column] for row in rows])
            entry[column + "_mean"] = float(values.mean())
            entry[column + "_sd"] = float(values.std(ddof=1))
        summary.append(entry)
    write_csv(RESULTS / "summary.csv", summary, list(summary[0]))
    save_figure(all_results)

    # Only aggregate confusion matrices; no patient-level predictions or input rows.
    (RESULTS / "evaluation.json").write_text(json.dumps({
        "cohort_aggregate": cohort,
        "split_sizes": {k: len(y) for k, (_, y) in split.items()},
        "label_order": GROUP_ORDER,
        "fixed_split_seed": SPLIT_SEED,
        "training_seeds": list(TRAINING_SEEDS),
        "anatomy_groups": ANATOMICAL_GROUPS,
        "random_group_ablation": randomized_groups(),
        "chosen_anatomy_checkpoint_seed_by_validation_f1": checkpoint_seed,
        "important_limitations": [
            "Row-level splitting may allow multiple scans from one participant to cross partitions.",
            "Same historical test set has been examined for previous homeworks; results are exploratory.",
            "Three seeds are not enough to claim clinical or statistical superiority.",
            "Cortical-thickness classifications are research-only, not medical diagnoses.",
        ],
        "results": [{
            "architecture": r["architecture"], "seed": r["seed"],
            "parameters": r["parameters"], "best_epoch": r["best_epoch"],
            "validation": r["validation"], "test": r["test"],
        } for r in all_results],
    }, indent=2))
    print("\nFinal comparison (mean ± SD across training seeds):")
    for row in summary:
        print(f"  {row['architecture']}: test accuracy "
              f"{row['test_accuracy_mean']:.4f} ± {row['test_accuracy_sd']:.4f}, "
              f"macro F1 {row['test_macro_f1_mean']:.4f} ± {row['test_macro_f1_sd']:.4f}, "
              f"MCI recall {row['test_mci_recall_mean']:.4f} ± {row['test_mci_recall_sd']:.4f}")
    print("Saved metrics in hw4/results/ and model in hw4/models/. HW2/HW3 untouched.")


if __name__ == "__main__":
    main()

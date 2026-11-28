import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .core import check_comparable, evaluate, validate


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def title(metadata):
    prefix = "SYNTHETIC DEMO — " if metadata["synthetic"] else ""
    return prefix + metadata["experiment_id"] + " (" + metadata["evaluation_set"] + ")"


def result_row(result):
    m = result["metadata"]
    return {**{k: m[k] for k in ("experiment_id", "representation", "evaluation_set", "synthetic",
                               "dataset_id", "split_id", "image_slot", "encoder_id", "classifier_id",
                               "preprocessing_id", "code_commit")},
            "classifier_settings": json.dumps(m["classifier_settings"], sort_keys=True),
            "n_samples": result["n_samples"], **result["metrics"]}


def export_report(bundle, output):
    b = validate(bundle)
    result = evaluate(b)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", result)
    row = result_row(result)
    write_csv(out / "results.csv", [row], list(row))
    write_csv(out / "per_class.csv", result["per_class"], list(result["per_class"][0]))
    fields = ["sample_id", "y_true", "y_pred", "prob_class_0", "prob_class_1", "prob_class_2"]
    probs = b["probabilities"][:, np.argsort(b["class_order"])]
    errors = [dict(zip(fields, [int(b["sample_id"][i]), int(b["y_true"][i]), int(b["y_pred"][i]),
                               *probs[i].tolist()]))
              for i in np.argsort(b["sample_id"]) if b["y_true"][i] != b["y_pred"][i]]
    write_csv(out / "errors.csv", errors, fields)
    cm = np.array(result["confusion_matrix"])
    totals = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, totals, out=np.zeros_like(cm, dtype=float), where=totals != 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), constrained_layout=True)
    for ax, values, name in zip(axes, [cm, normalized], ["Counts", "Fraction of each actual class"]):
        ax.imshow(values, cmap="Blues", vmin=0, vmax=max(1, values.max()))
        for i in range(3):
            for j in range(3):
                label = str(cm[i, j]) if name == "Counts" else (f"{values[i, j]:.2f}" if totals[i, 0] else "N/A")
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if values[i, j] > max(1, values.max()) / 2 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=["Class 0", "Class 1", "Class 2"],
               yticklabels=["Class 0", "Class 1", "Class 2"], xlabel="Predicted", ylabel="Actual", title=name)
    fig.suptitle(title(b["metadata"]), wrap=True)
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    for c, item in enumerate(result["per_class"]):
        if item["auroc_ovr"] is not None:
            fpr, tpr, _ = roc_curve(b["y_true"] == c, probs[:, c])
            ax.plot(fpr, tpr, label=f"Class {c}: AUC {item['auroc_ovr']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate",
           title=title(b["metadata"]) + "\nOne-vs-rest ROC")
    ax.legend(loc="lower right")
    fig.savefig(out / "roc.png", dpi=160)
    plt.close(fig)
    return result


def export_comparison(baseline, adapted, output):
    a, b, ia, ib = check_comparable(baseline, adapted)
    out = Path(output)

    ra = export_report(a, out / "pretrained")
    rb = export_report(b, out / "adapted")
    rows = [result_row(r) for r in (ra, rb)]
    write_csv(out / "comparison.csv", rows, list(rows[0]))
    delta = {k: rb["metrics"][k] - v if v is not None and rb["metrics"][k] is not None else None
             for k, v in ra["metrics"].items()}
    ca, cb = a["y_pred"][ia] == a["y_true"][ia], b["y_pred"][ib] == b["y_true"][ib]
    changes = []
    for j in range(len(ia)):
        changes.append(dict(sample_id=int(a["sample_id"][ia[j]]), y_true=int(a["y_true"][ia[j]]),
                            pretrained_pred=int(a["y_pred"][ia[j]]), adapted_pred=int(b["y_pred"][ib[j]]),
                            outcome=("both_correct" if ca[j] and cb[j] else "corrected" if cb[j]
                                     else "regressed" if ca[j] else "both_wrong")))
    write_csv(out / "paired_predictions.csv", changes, list(changes[0]))
    summary = {"baseline_experiment": a["metadata"]["experiment_id"],
               "adapted_experiment": b["metadata"]["experiment_id"],
               "synthetic": a["metadata"]["synthetic"], "evaluation_set": a["metadata"]["evaluation_set"],
               "delta_adapted_minus_pretrained": delta,
               "paired_outcomes": {k: sum(r["outcome"] == k for r in changes)
                                   for k in ("both_correct", "corrected", "regressed", "both_wrong")},
               "note": "Descriptive comparison; no statistical significance or patient independence is implied."}
    write_json(out / "comparison.json", summary)
    names = list(delta)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    x = np.arange(len(names))
    for offset, r, label in [(-0.19, ra, "Pretrained"), (0.19, rb, "Adapted")]:
        vals = [r["metrics"][k] for k in names]
        bars = ax.bar(x + offset, [v if v is not None else 0 for v in vals], 0.38, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" if v is not None else "N/A" for v in vals], fontsize=8, padding=3)
    ax.set(xticks=x, xticklabels=["Accuracy", "Macro\nprecision", "Macro\nrecall", "Macro F1", "Macro OvR\nAUROC"],
           ylim=(0, 1.15), ylabel="Score", title=("SYNTHETIC DEMO — " if a["metadata"]["synthetic"] else "")
           + "Frozen linear probes: " + a["metadata"]["evaluation_set"])
    ax.legend(loc="upper right")
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    return summary

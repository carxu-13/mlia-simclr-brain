import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)

SCHEMA_VERSION = 1
REQUIRED_METADATA = (
    "experiment_id", "representation", "evaluation_set", "dataset_id", "split_id",
    "encoder_id", "classifier_id", "code_commit", "preprocessing_id",
)


def array_digest(array):

    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


def validate(bundle):
    for key in ("sample_id", "y_true", "y_pred", "probabilities", "class_order", "metadata"):
        if key not in bundle:
            raise ValueError(f"Missing bundle field: {key}")
    b = dict(bundle)
    for key in ("sample_id", "y_true", "y_pred", "class_order"):
        a = np.asarray(b[key])
        if a.ndim != 1 or a.dtype.kind not in "iu" or a.size == 0:
            raise ValueError(f"{key} must be a nonempty integer vector")
        if np.any(a < 0) or np.any(a > np.iinfo(np.int64).max):
            raise ValueError(f"{key} must contain nonnegative int64-compatible values")
        b[key] = a.astype(np.int64)
    n = len(b["sample_id"])
    if len(np.unique(b["sample_id"])) != n:
        raise ValueError("sample_id must be unique original dataset row indices")
    if len(b["y_true"]) != n or len(b["y_pred"]) != n:
        raise ValueError("Prediction and label lengths must match sample_id")
    classes = b["class_order"]
    if set(classes.tolist()) != {0, 1, 2} or len(classes) != 3:
        raise ValueError("class_order must be a permutation of [0, 1, 2]")
    if not np.isin(b["y_true"], classes).all() or not np.isin(b["y_pred"], classes).all():
        raise ValueError("Labels/predictions contain unknown classes")
    try:
        p = np.asarray(b["probabilities"], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("probabilities must be numeric") from exc
    if p.shape != (n, 3) or not np.isfinite(p).all():
        raise ValueError("probabilities must be finite with shape (n_samples, 3)")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("probabilities must be in [0, 1] and each row must sum to 1")

    columns = np.array([np.flatnonzero(classes == label)[0] for label in b["y_pred"]])
    if not np.allclose(p[np.arange(n), columns], p.max(axis=1), atol=1e-12, rtol=0):
        raise ValueError("y_pred must select a maximum-probability class")
    b["probabilities"] = p
    m = b["metadata"]
    if not isinstance(m, dict):
        raise ValueError("metadata must be a JSON object")
    for key in REQUIRED_METADATA:
        if not isinstance(m.get(key), str) or not m[key].strip():
            raise ValueError(f"metadata.{key} must be a nonempty string")
    if m.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported metadata.schema_version")
    if m["representation"] not in ("pretrained", "adapted"):
        raise ValueError("representation must be pretrained or adapted")
    if m["evaluation_set"] not in ("validation", "test"):
        raise ValueError("evaluation_set must be validation or test")
    if type(m.get("image_slot")) is not int or m["image_slot"] != 1:
        raise ValueError("image_slot must be 1; slot 0 contains class-specific repeated images")
    if m.get("encoder_frozen") is not True:
        raise ValueError("Evaluation requires a frozen encoder and a separately trained linear probe")
    if type(m.get("synthetic")) is not bool:
        raise ValueError("metadata.synthetic must explicitly be true or false")
    if not isinstance(m.get("classifier_settings"), dict):
        raise ValueError("metadata.classifier_settings must be an object")
    try:
        json.dumps(m, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must contain finite JSON-compatible values") from exc
    return b


def save_predictions(path, *, sample_id, y_true, y_pred, probabilities, class_order, metadata):

    b = validate(dict(sample_id=sample_id, y_true=y_true, y_pred=y_pred,
                      probabilities=probabilities, class_order=class_order, metadata=metadata))
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Prediction path must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **{k: v for k, v in b.items() if k != "metadata"},
                            metadata_json=np.array(json.dumps(metadata, allow_nan=False)))


def load_predictions(path):
    with np.load(path, allow_pickle=False) as z:
        required = {"sample_id", "y_true", "y_pred", "probabilities", "class_order", "metadata_json"}
        if not required.issubset(z.files):
            raise ValueError(f"Bundle missing fields: {sorted(required - set(z.files))}")
        try:
            metadata = json.loads(z["metadata_json"].item())
        except (ValueError, TypeError) as exc:
            raise ValueError("metadata_json must be a scalar JSON string") from exc
        return validate({**{k: z[k] for k in required - {"metadata_json"}}, "metadata": metadata})


def evaluate(bundle):
    b = validate(bundle)
    labels = np.array([0, 1, 2])
    p = b["probabilities"][:, [int(np.flatnonzero(b["class_order"] == c)[0]) for c in labels]]
    precision, recall, f1, support = precision_recall_fscore_support(
        b["y_true"], b["y_pred"], labels=labels, zero_division=0,
    )
    warnings = []
    aucs = []
    for c in labels:
        binary = b["y_true"] == c
        if binary.all() or not binary.any():
            aucs.append(None)
            warnings.append(f"Class {c} AUROC undefined: both positive and negative examples are required.")
        else:
            aucs.append(float(roc_auc_score(binary, p[:, c])))
    if np.any(support == 0):
        warnings.append("Absent-class precision/recall/F1 are zero; macro averages include all three classes.")
    metrics = {
        "accuracy": float(accuracy_score(b["y_true"], b["y_pred"])),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_auroc_ovr": float(np.mean(aucs)) if all(a is not None for a in aucs) else None,
    }
    return {
        "metadata": b["metadata"], "n_samples": len(b["y_true"]), "class_order": labels.tolist(),
        "sample_ids_sha256": array_digest(np.sort(b["sample_id"])),
        "metrics": metrics,
        "per_class": [dict(class_id=int(c), precision=float(precision[c]), recall=float(recall[c]),
                           f1=float(f1[c]), support=int(support[c]), auroc_ovr=aucs[c]) for c in labels],
        "confusion_matrix": confusion_matrix(b["y_true"], b["y_pred"], labels=labels).tolist(),
        "confusion_matrix_axes": {"rows": "actual", "columns": "predicted"},
        "warnings": warnings,
    }


def check_comparable(baseline, adapted):
    a, b = validate(baseline), validate(adapted)
    if a["metadata"]["representation"] != "pretrained" or b["metadata"]["representation"] != "adapted":
        raise ValueError("Provide pretrained baseline first and adapted representation second")
    if a["metadata"]["experiment_id"] == b["metadata"]["experiment_id"]:
        raise ValueError("Experiment IDs must differ")
    for key in ("dataset_id", "split_id", "evaluation_set", "image_slot", "preprocessing_id", "synthetic"):
        if a["metadata"][key] != b["metadata"][key]:
            raise ValueError(f"Experiments differ in {key}")
    ia, ib = np.argsort(a["sample_id"]), np.argsort(b["sample_id"])
    if not np.array_equal(a["sample_id"][ia], b["sample_id"][ib]):
        raise ValueError("Experiments must contain the same sample IDs")
    if not np.array_equal(a["y_true"][ia], b["y_true"][ib]):
        raise ValueError("True labels differ for matching sample IDs")
    return a, b, ia, ib

import argparse
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from .core import array_digest
from .reports import write_json


def reproduce(labels):
    y = np.asarray(labels)
    if y.ndim == 2 and y.shape[1] == 3:
        if not np.isin(y, [0, 1]).all() or not np.all(y.sum(axis=1) == 1):
            raise ValueError("Expected one-hot labels")
        y = y.argmax(axis=1)
    elif y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1 or y.dtype.kind not in "iu" or set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Expected integer labels 0, 1, 2")
    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(indices, test_size=0.20, random_state=42, shuffle=True, stratify=y)
    assert np.intersect1d(train_idx, val_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), indices)
    return dict(train_idx=train_idx, val_idx=val_idx, labels=y,
                seed=np.array(42), validation_fraction=np.array(0.20))


def main():
    parser = argparse.ArgumentParser(description="Reproduce Caroline's published split; optionally compare an authoritative file.")
    parser.add_argument("labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", help="Optional authoritative train_val_seed42.npz")
    args = parser.parse_args()
    split = reproduce(np.load(args.labels, allow_pickle=False))
    reference_matches = None
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as ref:
            reference_matches = all(k in ref and np.array_equal(ref[k], split[k])
                                    for k in ("train_idx", "val_idx", "labels"))
        if not reference_matches:
            parser.error("Reference indices/labels differ; no output was written")
    out = Path(args.output)
    if out.suffix != ".npz":
        parser.error("Output must end in .npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        np.savez(f, **split)
    write_json(out.with_suffix(".provenance.json"), {
        "source_commit": "a62b8b769a948455ca813affd35417f83a9eba77",
        "source_notebook": "notebooks/01_find_files.ipynb", "seed": 42,
        "validation_fraction": 0.20, "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
        "reference_indices_and_labels_match": reference_matches,
        "status": "reference_verified" if reference_matches else "regenerated_not_reference_verified",
        "hash_encoding": "ordered little-endian int64 bytes, SHA-256",
        **{k + "_sha256": array_digest(split[k]) for k in ("train_idx", "val_idx", "labels")},
        "train_class_counts": np.bincount(split["labels"][split["train_idx"]], minlength=3).tolist(),
        "val_class_counts": np.bincount(split["labels"][split["val_idx"]], minlength=3).tolist(),
    })
    print(f"Saved {out}; reference verified: {reference_matches is True}")


if __name__ == "__main__":
    main()

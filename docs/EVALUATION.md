# Evaluation handoff

This contribution evaluates predictions from frozen encoders with separately trained
linear classifiers. It does not change the encoder, fine-tuning, data pipeline, or
inference entry point. Numeric classes 0, 1, 2 have no assumed CN/MCI/AD mapping.

## Run from the repository root

Evaluation dependencies are listed in `requirements-evaluation.txt`. Use an existing
environment with those packages, or install them in your chosen environment with
`python -m pip install -r requirements-evaluation.txt`.

```bash
python -m pytest -q
python -m evaluation evaluate outputs/baseline_predictions.npz --output outputs/baseline_evaluation
python -m evaluation compare outputs/baseline_predictions.npz outputs/adapted_predictions.npz --output outputs/comparison
```

Each report writes `metrics.json`, `results.csv`, `per_class.csv`, `errors.csv`,
`confusion_matrix.png`, and `roc.png`. Comparison additionally writes
`comparison.csv`, `comparison.json`, `comparison.png`, and `paired_predictions.csv`.
These generated files belong under ignored `outputs/`; they are not committed by default.
Keep each experiment's bundle and reports together in the team's chosen artifact store.
Rerunning a command replaces files of the same name in its output directory.

All scores are fractions in [0, 1]. Comparison deltas are adapted minus pretrained;
multiply an accuracy delta by 100 to express percentage points. No significance
claim or confidence interval is implied by these descriptive differences.

## Prediction contract

One `.npz` contains these arrays, loaded with `allow_pickle=False`:

| Field | Meaning |
| --- | --- |
| `sample_id` | Unique original row indices in the relevant dataset, not a new 0..N enumeration after subsetting |
| `y_true` | Integer ground-truth labels aligned with these IDs |
| `y_pred` | Integer predictions from the selected linear classifier |
| `probabilities` | N by 3 probabilities; each row sums to 1 |
| `class_order` | The classifier's `classes_`; identifies the probability columns |
| `metadata_json` | Scalar JSON string with experiment identity and provenance |

The exporter rejects invalid labels, duplicate IDs, nonfinite/out-of-range probabilities,
invalid sums, or predictions that do not select a maximum probability. Tied maxima are
allowed. Reports reorder columns explicitly to [0, 1, 2].

Required metadata: `schema_version=1`, unique `experiment_id`, `representation`
(`pretrained` or `adapted`), `evaluation_set` (`validation` or `test`), `dataset_id`,
`split_id`, `encoder_id`, `classifier_id`, `code_commit`, `preprocessing_id`,
`image_slot=1`, `encoder_frozen=true`, `synthetic` (boolean), and
`classifier_settings` (object). Use SHA-256 content hashes for dataset/checkpoint/
classifier identities when possible. A descriptive filename alone cannot prove identity.
These fields record provenance; the evaluator cannot prove that a model was frozen
or trained correctly merely from a metadata claim.

Both experiment bundles must share dataset/split/subset/preprocessing/slot identities,
the same sample IDs, and identical ground truth for each ID. Different row orders and
probability-column orders are supported. Different selected classifier regularization
values are allowed; use the same selection protocol and document the values.

## Export from Caroline's notebook

Add a new cell after classifier selection, or use the same code in a separate notebook.
This is a handoff example; the existing notebook has not been edited.
For the baseline, **use `best_probe`, not `probe`**: `probe` is the initial C=1.0
model, while the published selected model has C=0.1. If restarting, load
`selected_pipeline.joblib` only from a trusted source and regenerate matching features.

```python
from pathlib import Path
import hashlib
import subprocess
import sys
import numpy as np

root = Path('..').resolve()
sys.path.insert(0, str(root))
from evaluation import save_predictions
from evaluation.core import array_digest

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

raw_labels = np.load(root / 'data/brain_train_label.npy', allow_pickle=False).reshape(-1)
with np.load(root / 'splits/train_val_seed42.npz', allow_pickle=False) as saved:
    assert np.array_equal(y, saved['labels'])
    assert np.array_equal(val_idx, saved['val_idx'])
    assert np.array_equal(train_idx, saved['train_idx'])
assert np.array_equal(y, raw_labels)
assert np.array_equal(y_val, raw_labels[val_idx])
assert np.intersect1d(train_idx, val_idx).size == 0

classes = best_probe.named_steps['logisticregression'].classes_
save_predictions(
    root / 'outputs/baseline_predictions.npz',
    sample_id=val_idx, y_true=y_val,
    y_pred=best_probe.predict(X_val),
    probabilities=best_probe.predict_proba(X_val), class_order=classes,
    metadata={
        'schema_version': 1,
        'experiment_id': 'simclr_pretrained_slot1_selected',
        'representation': 'pretrained', 'evaluation_set': 'validation',
        'dataset_id': file_sha256(root / 'data/brain_train_image_final.npy')
                      + ':' + file_sha256(root / 'data/brain_train_label.npy'),
        'split_id': array_digest(train_idx) + ':' + array_digest(val_idx),
        'encoder_id': file_sha256(root / 'checkpoints/simclr_resnet50_openmmlab_200e_weights_only.pth'),
        'classifier_id': file_sha256(root / 'outputs/linear_probe_slot1/selected_pipeline.joblib'),
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'preprocessing_id': 'bilinear224_antialias_repeat3_checkpoint_mean_std_div255',
        'image_slot': 1, 'encoder_frozen': True, 'synthetic': False,
        'classifier_settings': {
            'scaler': 'StandardScaler', 'solver': 'lbfgs', 'C': float(best_c),
            'max_iter': 2000, 'selection_metric': 'validation_macro_f1',
            'candidate_C': [0.001, 0.01, 0.1, 1.0],
            'tie_break': 'smaller_C',
        },
    },
)
```

Record uncommitted code changes separately if the checkout is dirty; the commit alone
does not capture them. Export the adapted experiment with its own encoder/classifier
identities and selected classifier, `representation='adapted'`, and a distinct ID.
It must use a fresh linear probe on the frozen adapted features, not the supervised
fine-tuning classification head. Preserve matching preprocessing and sample indices.

For final test evaluation, freeze all choices first, use the provided test arrays,
set `evaluation_set='test'`, use original test-row indices, and record the test dataset
identity. Use the same training-split/protocol identity for both probes. Never combine
validation and test results in a single comparison. Test labels must not guide tuning.

## Metric definitions and edge cases

- Accuracy: correctly classified examples divided by total examples.
- Precision, recall, and F1: per class, plus the unweighted mean over classes 0, 1, 2.
  Macro F1 is the mean of per-class F1, not F1 computed from macro precision/recall.
- AUROC: one-vs-rest from probabilities, averaged equally across all three classes.
  A class without both positive and negative examples has undefined AUROC (`null` in
  JSON, empty CSV cell). If any class AUROC is undefined, macro AUROC is also undefined.
  We do not silently average only the remaining classes.
- Undefined precision/recall/F1 use zero, consistent with Caroline's `zero_division=0`.
  All three classes remain in macro averages even if one is absent; reports warn about it.
- Confusion matrix rows are actual classes; columns are predictions. Row-normalized
  figures show each true class's prediction distribution; absent rows show N/A.
- Error files preserve original sample IDs. Paired outcomes are both correct,
  corrected by adaptation, regressed after adaptation, or both wrong.

## Shared split

```bash
python -m evaluation.split data/brain_train_label.npy --output outputs/splits/train_val_seed42.npz
python -m evaluation.split data/brain_train_label.npy --output outputs/splits/train_val_seed42.npz --reference splits/train_val_seed42.npz
```

This recreates the published stratified 80/20 seed-42 procedure without changing the
notebooks. The accompanying `.provenance.json` records versions, index hashes, and
whether an authoritative comparison occurred. A regenerated split remains explicitly
unverified against Caroline's saved file unless that comparison succeeds. Do not compare
the output to itself and describe that as independent verification.

## Synthetic workflow smoke check

```bash
python -m evaluation.demo --output outputs/synthetic_demo
python -m evaluation compare outputs/synthetic_demo/pretrained.npz outputs/synthetic_demo/adapted.npz --output outputs/synthetic_demo/comparison
```

This uses six hand-created examples and no trained models. Figures and metadata explicitly
identify synthetic data. These results must never appear as MRI performance in the report.

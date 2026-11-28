# Using the shared evaluation code

The evaluation changes are on `codex/shared-evaluation`. To inspect them in an existing
clone, run `git fetch origin` and `git switch --track origin/codex/shared-evaluation`
(if you do not already have that local branch). To use them on your own branch, merge
`origin/codex/shared-evaluation` when ready. Save any uncommitted work before switching
branches. Install `requirements-evaluation.txt` if your environment does not already have
those packages. Run commands from the repository root.

## Caroline: evaluate the selected probe

Keep your existing preprocessing, feature extraction, and classifier selection. Once
`best_probe`, `X_val`, `y_val`, `train_idx`, and `val_idx` exist, add this cell. From a
notebook running inside `notebooks/`, first run:

```python
import sys
from pathlib import Path

root = Path('..').resolve()
sys.path.insert(0, str(root))
```

For a script running at the repository root, use `root = Path('.').resolve()` instead.
The metadata example below uses descriptive artifact names. Replace them with content
hashes using the recipe in `EVALUATION.md` when preparing reproducible final results.
Both experiments must use the same dataset, split, and preprocessing identities.

```python
import subprocess
from evaluation import evaluate_probe
from evaluation.core import array_digest

metadata = {
    'schema_version': 1,
    'experiment_id': 'pretrained_slot1_selected',
    'representation': 'pretrained',
    'evaluation_set': 'validation',
    'dataset_id': 'provided_brain_training_arrays',
    'split_id': array_digest(train_idx) + ':' + array_digest(val_idx),
    'encoder_id': 'simclr_resnet50_openmmlab_200e_weights_only.pth',
    'classifier_id': 'linear_probe_slot1/selected_pipeline.joblib',
    'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
    'preprocessing_id': 'bilinear224_antialias_repeat3_checkpoint_mean_std_div255',
    'image_slot': 1,
    'encoder_frozen': True,
    'synthetic': False,
    'classifier_settings': {
        'C': float(best_probe.named_steps['logisticregression'].C),
        'scaler': 'StandardScaler',
        'selection_metric': 'validation_macro_f1',
        'candidate_C': [0.001, 0.01, 0.1, 1.0],
    },
}

result = evaluate_probe(
    best_probe, X_val, y_val, val_idx,
    metadata=metadata,
    output=root / 'outputs/pretrained_validation',
)
print(result['metrics'])
```

Use the selected `best_probe`, not the initial `probe`. Features, labels, and sample IDs
must have matching row order. The function reads the fitted pipeline's `classes_`, calls
`predict` and `predict_proba`, saves `predictions.npz`, and creates all metrics and figures.
It never calls `fit`, changes your model, or reruns feature extraction.

Before export, verify labels and indices against the saved split as shown in the full
guide. Descriptive dataset IDs do not prove that files are identical.

## Samriddhi: hand off the adapted encoder

Continue the assigned supervised fine-tuning on `train_idx` with the agreed slot-1
preprocessing. Give Caroline the adapted encoder weights, loading instructions,
checkpoint-selection details, and training settings. Caroline then freezes that encoder,
extracts features, and trains a fresh linear probe using the same selection protocol.

For its export, use the same call above with the adapted probe/features and matching
sample IDs. Change the experiment ID, representation to `adapted`, encoder/classifier
identities, and selected classifier settings. Write to `outputs/adapted_validation`.
The fine-tuning classification head is not the fresh frozen-encoder linear probe.

## Evaluation comparison

```bash
python -m evaluation compare outputs/pretrained_validation/predictions.npz outputs/adapted_validation/predictions.npz --output outputs/comparison
```

This produces the comparison table, metric deltas, figures, and paired errors. It rejects
different subsets, split identities, preprocessing, sample sets, or true labels.
Share the two prediction bundles separately through the team's artifact-sharing location:
`outputs/` and `.npz` files are ignored by Git. No model files are needed to evaluate them.

## Annie: final inference/testing

After model choices are fixed, the same helper works with the saved selected pipeline
and test features. Use test labels, original test-row indices, `evaluation_set='test'`,
the test dataset identity, and a separate output directory. Keep the training split
identity consistent between the two experiments. Display numeric class IDs until the
clinical mapping is confirmed. For inference that already returns probabilities, use
`save_predictions` directly as documented in `EVALUATION.md`.

The helper evaluates predictions; it does not provide a complete inference entry point.

## Check the handoff without models

```bash
python -m pytest -q
python -m evaluation.demo
python -m evaluation compare outputs/synthetic_demo/pretrained.npz outputs/synthetic_demo/adapted.npz --output outputs/synthetic_demo/comparison
```

These demonstration results are synthetic and must not be reported as MRI results.

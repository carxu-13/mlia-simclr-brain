# Evaluation status and report notes

## Implemented locally

- Shared required metrics and per-class reporting.
- One-call fitted-probe evaluation and a role-specific team quickstart.
- Validated prediction format with provenance, sample IDs, and probability-column ordering.
- Experiment tables, confusion matrices, ROC plots, and error exports.
- Baseline/adapted comparison with sample alignment and corrected/regressed examples.
- Deterministic split regeneration with explicit verification status.
- Synthetic metric tests, invalid-input checks, and reporting/CLI tests.

## Local verification

- `python3 -m pytest -q`: **39 passed** (Python 3.11.4, NumPy 1.26.1,
  scikit-learn 1.3.2, matplotlib 3.8.0, pytest 7.4.0).
- `git diff --check`: passed.
- Synthetic export/comparison CLI completed; comparison, confusion-matrix, and ROC
  figures were visually inspected for legibility and explicit synthetic labeling.
- Regenerated the supplied training-data split under `outputs/splits/`; hashes and
  class counts match the previously inspected regeneration. No authoritative file
  comparison has occurred.
- Existing teammate notebooks are unchanged. No MRI model training was performed.
- Comments and docstrings were removed from the evaluation Python files and tests.
  Executable syntax was checked for equivalence, and the original 36 tests passed afterward. The notebook integration adds three
  more passing tests, including an actual scikit-learn pipeline and a model-state check.

## Responsibility checklist

| Responsibility | Deliverable | Status |
| --- | --- | --- |
| Accuracy, precision, recall, F1, AUROC, confusion matrix | `evaluation/core.py` | Implemented and tested |
| Shared prediction format | `save_predictions` and `load_predictions` | Implemented and tested |
| Experiment tracking table | Results/comparison CSV and metadata JSON | Implemented and tested |
| Small-example metric checks | `tests/test_evaluation.py` | Passed |
| Original versus adapted probe comparison | `evaluation compare` | Code tested; model predictions pending |
| Class-specific errors | Per-class tables, errors CSV, paired outcomes | Code tested; real analysis pending |
| Results figures | Confusion matrices, ROC curves, comparison chart | Synthetic checks passed; real figures pending |
| Report contribution | Methods draft below | Final results and discussion pending |

Encoder loading, MRI preprocessing, classifier fitting, supervised fine-tuning, and
the final inference entry point remain the assigned teammates' work. The evaluator
consumes their prediction outputs; it does not certify those implementations.

## Evidence available, not independently reproduced model results

Caroline's branch at `a62b8b769a948455ca813affd35417f83a9eba77` records:

| Classifier | Validation accuracy | Macro F1 | Macro OvR AUROC |
| --- | ---: | ---: | ---: |
| Initial C=1.0 | 0.6837 | 0.6817 | 0.8252 |
| Selected C=0.1 | 0.6958 | 0.6943 | 0.8293 |

Source: saved outputs in `notebooks/02_check_simclr_checkpoint.ipynb`, not a new
evaluation run. The complete classification report and confusion matrix there describe
C=1.0. Do not associate them with the selected C=0.1 results. C was selected by validation
macro F1; these are development-set results, not held-out test performance.

Our supplied training labels reproduce counts 489/382/454 for training and 123/95/114
for validation with the published split code. The original saved split is unavailable.
Ordered little-endian int64 SHA-256 fingerprints from the local regeneration:

- Labels: `0ce24f1d27e0f5f78e61cd6dcae579099c1a7192544989f2b96fe77ac78d749d`
- Training indices: `64cc51f92c9634060e91b9cfb9aeaa0d7e87616dbd0772ccaa341c7b5c604607`
- Validation indices: `a5d64e3223676bbe2337484de4756f0f4b392b8742b6fa8b790f1885725be565`

Training-array inspection found only three distinct slot-0 images, exactly one repeated
within each numeric class. Slot 1 has 1,657 distinct images. Use slot 1; slot 0 would
permit a class-specific shortcut. The intended meaning of slot 0 is undocumented.
No patient identifiers or confirmed clinical label mapping are supplied. Image uniqueness
does not prove patient-level separation.

## Still required for the actual experimental contribution

1. Export selected-baseline predictions from the existing trained pipeline, or obtain
   the original checkpoint/classifier and corresponding features to reproduce them.
2. Obtain the adapted encoder and fresh linear-probe predictions after fine-tuning.
3. Run the common evaluator on both bundles and review sample-level/class-specific errors.
4. Finalize all model choices, evaluate the separate test set, and assemble real figures.
5. Fill in report results, explanations, limitations, and final inference handoff.

The evaluation infrastructure is independent of these deliverables, but the model
comparison, real figures, and results discussion are not complete until they exist.
The public OpenMMLab 200-epoch checkpoint is a candidate, not proven identical to
Caroline's renamed checkpoint. No training or baseline reproduction is claimed here.

## Evaluation-methods draft

We evaluate frozen pretrained and MRI-adapted SimCLR representations using separately
trained linear classifiers. Both experiments must use the same sample split, image slot,
and preprocessing. We report classification accuracy, macro precision, macro recall,
macro F1, macro one-vs-rest AUROC, and confusion matrices, together with per-class
metrics. Probability columns are aligned using the classifier's explicit class order.
Confusion matrices use actual classes as rows and predicted classes as columns. We
retain the supplied numeric labels 0, 1, and 2 because their clinical-name mapping is
undocumented. We keep validation-based model selection separate from final test
evaluation. Patient-level independence cannot be established from the supplied arrays.

This is a methods draft for the intended final workflow. Add actual checkpoint details,
selection settings, final results, and any resolved limitations before report submission.

import argparse
from pathlib import Path

import numpy as np

from .core import save_predictions


def main():
    parser = argparse.ArgumentParser(description='Generate explicitly synthetic predictions to exercise the reporting workflow.')
    parser.add_argument("--output", default="outputs/synthetic_demo")
    out = Path(parser.parse_args().output)
    y = np.array([0, 0, 1, 1, 2, 2])
    for representation, pred in [("pretrained", [0, 1, 1, 2, 2, 0]), ("adapted", [0, 0, 1, 1, 2, 0])]:
        p = np.full((6, 3), 0.1)
        p[np.arange(6), pred] = 0.8
        save_predictions(out / f"{representation}.npz", sample_id=np.arange(6), y_true=y,
                         y_pred=np.array(pred), probabilities=p, class_order=np.arange(3), metadata={
                             "schema_version": 1, "experiment_id": "synthetic_" + representation,
                             "representation": representation, "evaluation_set": "validation",
                             "dataset_id": "synthetic-six-examples", "split_id": "synthetic-only",
                             "encoder_id": "no-model-synthetic", "classifier_id": "no-classifier-synthetic",
                             "code_commit": "synthetic-demo", "preprocessing_id": "synthetic-none",
                             "image_slot": 1, "encoder_frozen": True, "synthetic": True,
                             "classifier_settings": {"description": "Hand-created predictions; no training"},
                         })
    print(f"Synthetic bundles saved to {out}; these are NOT MRI experiment results.")


if __name__ == "__main__":
    main()

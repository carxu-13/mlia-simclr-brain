from pathlib import Path

from .core import save_predictions, validate


def evaluate_probe(probe, features, y_true, sample_id, *, metadata, output):
    if not all(hasattr(probe, name) for name in ("predict", "predict_proba", "classes_")):
        raise ValueError("Expected a fitted classifier or pipeline with predict, predict_proba, and classes_")
    bundle = validate({
        "sample_id": sample_id,
        "y_true": y_true,
        "y_pred": probe.predict(features),
        "probabilities": probe.predict_proba(features),
        "class_order": probe.classes_,
        "metadata": metadata,
    })
    from .reports import export_report

    output = Path(output)
    save_predictions(output / "predictions.npz", **bundle)
    return export_report(bundle, output)

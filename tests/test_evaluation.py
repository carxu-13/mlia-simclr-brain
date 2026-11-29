import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from evaluation.core import check_comparable, evaluate, load_predictions, save_predictions, validate
from evaluation.reports import export_comparison, export_report
from evaluation.split import reproduce
from evaluation import evaluate_probe


@pytest.fixture
def bundle():

    pred = np.array([0, 1, 1, 2, 2, 0])
    p = np.full((6, 3), 0.1)
    p[np.arange(6), pred] = 0.8
    return dict(sample_id=np.arange(10, 16), y_true=np.array([0, 0, 1, 1, 2, 2]),
                y_pred=pred, probabilities=p, class_order=np.arange(3), metadata={
                    "schema_version": 1, "experiment_id": "fixture", "representation": "pretrained",
                    "evaluation_set": "validation", "dataset_id": "fixture", "split_id": "fixture",
                    "encoder_id": "fixture", "classifier_id": "fixture", "code_commit": "fixture",
                    "preprocessing_id": "fixture", "image_slot": 1, "encoder_frozen": True,
                    "synthetic": True, "classifier_settings": {"C": 0.1},
                })


def test_hand_calculated_metrics(bundle):
    r = evaluate(bundle)
    assert r["confusion_matrix"] == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert r["metrics"][key] == pytest.approx(0.5)

    assert r["metrics"]["macro_auroc_ovr"] == pytest.approx(5 / 8)
    assert [x["support"] for x in r["per_class"]] == [2, 2, 2]


def test_perfect_predictions(bundle):
    bundle["y_pred"] = bundle["y_true"].copy()
    bundle["probabilities"] = np.eye(3)[bundle["y_true"]]
    assert all(v == pytest.approx(1) for v in evaluate(bundle)["metrics"].values())


def test_asymmetric_metrics_are_macro_not_weighted(bundle):
    bundle["y_true"] = np.array([0, 0, 0, 1, 2, 2])
    bundle["y_pred"] = np.array([0, 0, 1, 0, 0, 2])
    bundle["probabilities"] = np.eye(3)[bundle["y_pred"]]
    m = evaluate(bundle)["metrics"]
    assert m["accuracy"] == pytest.approx(1 / 2)
    assert m["macro_precision"] == pytest.approx(1 / 2)
    assert m["macro_recall"] == pytest.approx(7 / 18)
    assert m["macro_f1"] == pytest.approx(26 / 63)


def test_probability_column_order(bundle):
    expected = evaluate(bundle)
    bundle["class_order"] = np.array([2, 0, 1])
    bundle["probabilities"] = bundle["probabilities"][:, [2, 0, 1]]
    assert evaluate(bundle) == expected


def test_absent_class_auroc_is_null(bundle):
    for key in ("sample_id", "y_true", "y_pred", "probabilities"):
        bundle[key] = bundle[key][:4]
    r = evaluate(bundle)
    assert r["metrics"]["macro_auroc_ovr"] is None
    assert r["per_class"][2]["support"] == 0
    assert r["per_class"][2]["auroc_ovr"] is None
    assert r["warnings"]
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("sample_id", np.array([1, 1, 2, 3, 4, 5])),
    ("sample_id", np.array([-1, 1, 2, 3, 4, 5])),
    ("y_true", np.array([0., 0., 1., 1., 2., 2.])),
    ("y_true", np.array([0, 0, 1, 1, 2, 3])),
    ("y_pred", np.array([0, 1])),
    ("class_order", np.array([0, 0, 1])),
    ("probabilities", np.full((6, 3), np.nan)),
    ("probabilities", np.ones((6, 3))),
    ("probabilities", np.ones((6, 2))),
    ("probabilities", np.tile([-0.1, 0.3, 0.8], (6, 1))),
    ("y_pred", np.array([2, 2, 2, 2, 2, 2])),
])
def test_invalid_inputs_rejected(bundle, field, value):
    bundle[field] = value
    with pytest.raises(ValueError):
        evaluate(bundle)


@pytest.mark.parametrize("key,value", [("image_slot", 0), ("synthetic", None),
    ("encoder_frozen", False), ("evaluation_set", "train"), ("schema_version", 99),
    ("dataset_id", ""), ("classifier_settings", {"C": float("nan")})])
def test_invalid_metadata(bundle, key, value):
    bundle["metadata"][key] = value
    with pytest.raises(ValueError):
        validate(bundle)


def test_roundtrip_without_pickle(bundle, tmp_path):
    path = tmp_path / "predictions.npz"
    save_predictions(path, **bundle)
    assert evaluate(load_predictions(path)) == evaluate(bundle)


def adapted(bundle):
    b = copy.deepcopy(bundle)
    b["metadata"].update(representation="adapted", experiment_id="adapted_fixture")
    return b


def test_comparison_aligns_by_id(bundle, tmp_path):
    b = adapted(bundle)
    b["y_pred"] = b["y_true"].copy()
    b["probabilities"] = np.eye(3)[b["y_true"]]
    for key in ("sample_id", "y_true", "y_pred", "probabilities"):
        b[key] = b[key][::-1]
    r = export_comparison(bundle, b, tmp_path)
    assert r["delta_adapted_minus_pretrained"]["accuracy"] == pytest.approx(0.5)
    assert r["paired_outcomes"] == dict(both_correct=3, corrected=3, regressed=0, both_wrong=0)
    assert (tmp_path / "comparison.png").stat().st_size > 1000


@pytest.mark.parametrize("key,value", [("split_id", "other"), ("dataset_id", "other"),
    ("evaluation_set", "test"), ("preprocessing_id", "other"), ("synthetic", False)])
def test_comparison_rejects_incompatible_runs(bundle, key, value):
    b = adapted(bundle)
    b["metadata"][key] = value
    with pytest.raises(ValueError, match=key):
        check_comparable(bundle, b)


def test_comparison_rejects_sample_mismatch(bundle):
    b = adapted(bundle)
    b["sample_id"][0] = 99
    with pytest.raises(ValueError, match="sample IDs"):
        check_comparable(bundle, b)
    b = adapted(bundle)
    b["y_true"][0] = 1
    with pytest.raises(ValueError, match="True labels"):
        check_comparable(bundle, b)


def test_report_and_cli(bundle, tmp_path):
    path = tmp_path / "bundle.npz"
    save_predictions(path, **bundle)
    proc = subprocess.run([sys.executable, "-m", "evaluation", "evaluate", str(path),
                           "--output", str(tmp_path / "report")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    r = json.loads((tmp_path / "report/metrics.json").read_text())
    assert r["metadata"]["synthetic"] is True
    assert len((tmp_path / "report/errors.csv").read_text().splitlines()) == 4
    for name in ("results.csv", "per_class.csv", "confusion_matrix.png", "roc.png"):
        assert (tmp_path / "report" / name).stat().st_size > 0


def test_single_class_report(bundle, tmp_path):
    for key in ("sample_id", "y_true", "y_pred", "probabilities"):
        bundle[key] = bundle[key][:2]
    r = export_report(bundle, tmp_path)
    assert all(x["auroc_ovr"] is None for x in r["per_class"])


def test_split_repeatability_and_partition():
    y = np.repeat(np.arange(3), 20)
    a, b = reproduce(y), reproduce(y)
    assert np.array_equal(a["train_idx"], b["train_idx"])
    assert np.array_equal(a["val_idx"], b["val_idx"])
    assert not np.intersect1d(a["train_idx"], a["val_idx"]).size
    assert np.array_equal(np.sort(np.r_[a["train_idx"], a["val_idx"]]), np.arange(60))
    assert np.bincount(y[a["val_idx"]]).tolist() == [4, 4, 4]


def test_split_cli_checks_reference_before_writing(tmp_path):
    labels = tmp_path / "labels.npy"
    np.save(labels, np.repeat(np.arange(3), 20))
    reference = tmp_path / "reference.npz"
    split = reproduce(np.load(labels))
    np.savez(reference, **split)
    output = tmp_path / "generated.npz"
    cmd = [sys.executable, "-m", "evaluation.split", str(labels), "--output", str(output),
           "--reference", str(reference)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(output.with_suffix(".provenance.json").read_text())["reference_indices_and_labels_match"]
    original = output.read_bytes()
    split["val_idx"] = split["val_idx"][::-1]
    np.savez(reference, **split)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode != 0
    assert output.read_bytes() == original


def test_compare_cli_and_fail_before_writing(bundle, tmp_path):
    a_path, b_path = tmp_path / "a.npz", tmp_path / "b.npz"
    b = adapted(bundle)
    save_predictions(a_path, **bundle)
    save_predictions(b_path, **b)
    output = tmp_path / "comparison"
    cmd = [sys.executable, "-m", "evaluation", "compare", str(a_path), str(b_path), "--output", str(output)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads((output / "comparison.json").read_text())["delta_adapted_minus_pretrained"]["accuracy"] == 0
    b["metadata"]["evaluation_set"] = "test"
    save_predictions(b_path, **b)
    blocked_output = tmp_path / "must_not_exist"
    proc = subprocess.run(cmd[:-1] + [str(blocked_output)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert not blocked_output.exists()


def test_probe_helper_with_sklearn_pipeline(bundle, tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = np.array([[-3, 0], [-2, 0], [0, 3], [0, 2], [3, 0], [2, 0]])
    probe = make_pipeline(StandardScaler(), LogisticRegression()).fit(features, bundle["y_true"])
    original = joblib.hash(probe)
    report = evaluate_probe(probe, features, bundle["y_true"], bundle["sample_id"],
                            metadata=bundle["metadata"], output=tmp_path)
    saved = load_predictions(tmp_path / "predictions.npz")
    assert np.array_equal(saved["class_order"], probe.classes_)
    assert np.array_equal(saved["y_pred"], probe.predict(features))
    assert np.allclose(saved["probabilities"], probe.predict_proba(features))
    assert report == evaluate(saved)
    assert (tmp_path / "metrics.json").is_file()
    assert joblib.hash(probe) == original


def test_probe_helper_rejects_unsupported_model(bundle, tmp_path):
    with pytest.raises(ValueError, match="fitted classifier"):
        evaluate_probe(object(), [], bundle["y_true"], bundle["sample_id"],
                       metadata=bundle["metadata"], output=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_probe_helper_validates_before_writing(bundle, tmp_path):
    class Probe:
        classes_ = bundle["class_order"]

        def predict(self, features):
            return bundle["y_pred"]

        def predict_proba(self, features):
            return bundle["probabilities"]

    with pytest.raises(ValueError, match="lengths"):
        evaluate_probe(Probe(), [], bundle["y_true"], bundle["sample_id"][:2],
                       metadata=bundle["metadata"], output=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()

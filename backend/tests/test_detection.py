"""Tests for threshold logic, RF classifier head, and the detection pipeline."""
from __future__ import annotations

import numpy as np
import pytest

from src.data.labels import BENIGN
from src.detection.classifier import AttackClassifier, build_head_features
from src.detection.pipeline import DetectionPipeline
from src.detection.threshold import ThresholdDetector, false_positive_rate, true_positive_rate


# ------------- threshold -------------------------------------------------------

def test_threshold_percentile_is_correct():
    errors = np.linspace(0, 100, 101)          # 0, 1, 2, ..., 100
    det = ThresholdDetector.fit(errors, percentile=90.0)
    # 90th percentile of [0..100] is 90.
    assert abs(det.threshold - 90.0) < 1e-6
    assert det.num_benign_samples == 101


def test_threshold_predict_is_strict_gt():
    errors = np.array([0.0, 1.0, 2.0, 5.0])
    det = ThresholdDetector(threshold=2.0, percentile=75.0, num_benign_samples=4)
    mask = det.predict(errors)
    np.testing.assert_array_equal(mask, [False, False, False, True])


@pytest.mark.parametrize("bad_p", [-1.0, 0.0, 100.0, 101.0])
def test_threshold_rejects_bad_percentile(bad_p):
    with pytest.raises(ValueError):
        ThresholdDetector.fit(np.arange(10.0), percentile=bad_p)


def test_threshold_rejects_empty():
    with pytest.raises(ValueError):
        ThresholdDetector.fit(np.array([]), percentile=99.0)


def test_fpr_tpr_helpers():
    benign = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    attack = np.array([0.5, 0.6, 0.7])
    t = 0.35
    assert abs(false_positive_rate(benign, t) - 0.2) < 1e-9   # one of 5 above
    assert abs(true_positive_rate(attack, t) - 1.0) < 1e-9


# ------------- classifier ------------------------------------------------------

def _toy_attack_dataset(n_per_class: int = 100, latent_dim: int = 8, seed: int = 0):
    """Make a separable 3-class toy set so RF can easily learn it."""
    rng = np.random.default_rng(seed)
    parts = []
    labels = []
    for cls_idx, cls_name in enumerate(["DDoS", "PortScan", "Botnet"]):
        # Shifted Gaussian cluster per class.
        z = rng.normal(loc=cls_idx * 3.0, scale=0.3, size=(n_per_class, latent_dim))
        e = rng.uniform(0.5, 1.5, size=n_per_class) + cls_idx * 0.2
        parts.append((z, e))
        labels.extend([cls_name] * n_per_class)
    z_all = np.vstack([p[0] for p in parts]).astype(np.float32)
    e_all = np.concatenate([p[1] for p in parts]).astype(np.float32)
    return z_all, e_all, np.array(labels)


def test_build_head_features_shapes():
    lat = np.random.randn(5, 4).astype(np.float32)
    err = np.random.rand(5).astype(np.float32)
    feats = build_head_features(lat, err)
    assert feats.shape == (5, 5)
    np.testing.assert_allclose(feats[:, :-1], lat)
    np.testing.assert_allclose(feats[:, -1], err)


def test_classifier_learns_separable_classes():
    z, e, y = _toy_attack_dataset()
    feats = build_head_features(z, e)
    clf = AttackClassifier.fit(feats, y, n_estimators=50, n_jobs=1, random_state=0)
    preds = clf.predict(feats)
    acc = np.mean(preds == y)
    assert acc > 0.95, f"RF should easily separate toy classes, got acc={acc:.3f}"


def test_classifier_predict_with_confidence_shapes():
    z, e, y = _toy_attack_dataset(n_per_class=20)
    clf = AttackClassifier.fit(build_head_features(z, e), y, n_estimators=20, n_jobs=1)
    labels, conf = clf.predict_with_confidence(build_head_features(z[:5], e[:5]))
    assert labels.shape == (5,)
    assert conf.shape == (5,)
    assert np.all((conf >= 0.0) & (conf <= 1.0))


def test_classifier_rejects_single_class():
    z = np.random.randn(10, 4).astype(np.float32)
    e = np.random.rand(10).astype(np.float32)
    feats = build_head_features(z, e)
    with pytest.raises(ValueError):
        AttackClassifier.fit(feats, np.array(["DDoS"] * 10))


def test_classifier_save_load_roundtrip(tmp_path):
    z, e, y = _toy_attack_dataset(n_per_class=30)
    clf = AttackClassifier.fit(build_head_features(z, e), y, n_estimators=20, n_jobs=1)
    path = tmp_path / "rf.pkl"
    clf.save(path)
    loaded = AttackClassifier.load(path)
    np.testing.assert_array_equal(
        clf.predict(build_head_features(z[:5], e[:5])),
        loaded.predict(build_head_features(z[:5], e[:5])),
    )
    assert loaded.classes_ == clf.classes_


# ------------- pipeline --------------------------------------------------------

def _mixed_dataset():
    """Benign samples with low errors, attacks with high errors and separable latents."""
    rng = np.random.default_rng(1)
    # Benign: low error, centered latent
    z_benign = rng.normal(0, 0.2, size=(300, 6)).astype(np.float32)
    e_benign = rng.uniform(0.0, 0.1, size=300).astype(np.float32)
    y_benign = np.array([BENIGN] * 300)
    # Attacks: 3 categories, high error, separable clusters
    z_a, e_a, y_a = [], [], []
    for i, cls in enumerate(["DDoS", "PortScan", "Botnet"]):
        z_a.append(rng.normal(5 + i * 3, 0.3, size=(60, 6)))
        e_a.append(rng.uniform(0.5, 1.5, size=60))
        y_a += [cls] * 60
    z = np.vstack([z_benign, *z_a]).astype(np.float32)
    e = np.concatenate([e_benign, *e_a]).astype(np.float32)
    y = np.concatenate([y_benign, np.array(y_a)])
    return z, e, y


def test_pipeline_fit_and_predict_end_to_end():
    z, e, y = _mixed_dataset()
    pipe = DetectionPipeline.fit_from_features(
        z, e, y, percentile=95.0,
        rf_n_estimators=50, rf_n_jobs=1,
    )
    decisions, conf = pipe.predict(z, e)
    assert decisions.shape == (len(y),)
    # Most benign samples should remain BENIGN.
    benign_mask = (y == BENIGN)
    benign_kept = np.mean(decisions[benign_mask] == BENIGN)
    assert benign_kept > 0.9, f"FPR too high: benign_kept={benign_kept:.3f}"
    # Most attacks should be categorized correctly.
    attack_mask = ~benign_mask
    attack_acc = np.mean(decisions[attack_mask] == y[attack_mask])
    assert attack_acc > 0.8, f"Attack accuracy too low: {attack_acc:.3f}"


def test_pipeline_evaluate_returns_expected_keys():
    z, e, y = _mixed_dataset()
    pipe = DetectionPipeline.fit_from_features(z, e, y, percentile=95.0,
                                               rf_n_estimators=50, rf_n_jobs=1)
    m = pipe.evaluate(z, e, y)
    for k in ("threshold", "benign_fpr", "attack_tpr",
              "attack_category_accuracy", "num_benign", "num_attack", "rf_classes"):
        assert k in m, f"missing key {k}"
    assert m["num_benign"] == 300
    assert m["num_attack"] == 180
    assert 0.0 <= m["benign_fpr"] <= 0.15


def test_pipeline_save_load(tmp_path):
    z, e, y = _mixed_dataset()
    pipe = DetectionPipeline.fit_from_features(z, e, y, percentile=95.0,
                                               rf_n_estimators=50, rf_n_jobs=1)
    pipe.save(tmp_path)
    loaded = DetectionPipeline.load(tmp_path)
    d1, _ = pipe.predict(z, e)
    d2, _ = loaded.predict(z, e)
    np.testing.assert_array_equal(d1, d2)

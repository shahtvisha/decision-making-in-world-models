import numpy as np

from world_model.evaluation.probes import classification_accuracy, ridge_fit, ridge_predict


def test_binary_accuracy_thresholds_single_column():
    # Regression test: argmax over a single column always returns 0, which made binary
    # probe accuracy equal the rate of label 0 regardless of the scores.
    labels = np.array([1, 1, 0, 1])
    scores = np.array([[0.9], [0.7], [0.2], [0.1]])
    assert classification_accuracy(labels, scores) == 0.75


def test_multiclass_accuracy_uses_argmax():
    labels = np.array([0, 2, 1])
    scores = np.array([[1.0, 0.0, 0.0], [0.0, 0.1, 0.9], [0.0, 0.2, 0.9]])
    assert np.isclose(classification_accuracy(labels, scores), 2 / 3)


def test_linearly_separable_binary_probe_is_perfect():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    labels = (x[:, 0] > 0).astype(int)
    weights = ridge_fit(x, labels[:, None].astype(float), 1e-3)
    assert classification_accuracy(labels, ridge_predict(x, weights)) > 0.85

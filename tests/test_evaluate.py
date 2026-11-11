import numpy as np
import pytest

from fraud_detection.evaluate import compute_metrics, select_threshold


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    p = np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0, 1)
    return y, p


def test_min_recall_threshold_meets_target(scores):
    y, p = scores
    thr = select_threshold(y, p, "min_recall", min_recall=0.9)
    assert compute_metrics(y, p, thr)["recall"] >= 0.9


def test_min_recall_picks_highest_feasible_threshold(scores):
    y, p = scores
    thr = select_threshold(y, p, "min_recall", min_recall=0.9)
    higher = p[p > thr]
    if len(higher):  # el siguiente corte más alto ya no debería cumplir el recall
        assert compute_metrics(y, p, higher.min())["recall"] < 0.9


def test_cost_strategy_is_optimal_over_candidates(scores):
    y, p = scores
    thr = select_threshold(y, p, "cost", cost_fn=50.0, cost_fp=1.0)

    def cost(t):
        m = compute_metrics(y, p, t)
        return 50.0 * m["fn"] + m["fp"]

    assert cost(thr) <= min(cost(t) for t in np.unique(p)[::25]) + 1e-9


def test_metrics_confusion_matrix_is_consistent(scores):
    y, p = scores
    m = compute_metrics(y, p, 0.5)
    assert m["tp"] + m["fn"] == m["n_fraud"]
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == m["n"]
    assert m["alert_rate"] == pytest.approx((m["tp"] + m["fp"]) / m["n"])


def test_threshold_needs_positives():
    with pytest.raises(ValueError):
        select_threshold(np.zeros(10), np.linspace(0, 1, 10))


def test_unknown_strategy_rejected(scores):
    with pytest.raises(ValueError):
        select_threshold(*scores, strategy="otra")

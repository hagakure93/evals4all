"""Intervalos de confianza (familia 12): a mano, contra scipy y con clústeres."""

import numpy as np
import pytest

from evals4all.stats import (
    bootstrap_ci,
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    wald_ci,
    wilson_ci,
)

CASES = [(6, 6), (14, 30), (25, 30), (0, 5), (3, 7), (50, 100), (1, 1)]


def test_wald_by_hand_and_its_failure():
    ci = wald_ci(50, 100)
    assert (ci.low, ci.high) == pytest.approx((0.5 - 1.959964 * 0.05, 0.5 + 1.959964 * 0.05))
    assert (wald_ci(6, 6).low, wald_ci(6, 6).high) == (1.0, 1.0)  # ninguna duda: falso


def test_wilson_and_exact_never_collapse():
    for interval in (wilson_ci, clopper_pearson_ci):
        ci = interval(6, 6)
        assert ci.high == 1.0 and ci.low < 0.7
        ci = interval(0, 5)
        assert ci.low == 0.0 and ci.high > 0.4


def test_exact_lower_bound_with_all_successes():
    # Con n aciertos de n, el extremo inferior exacto es 0,025^(1/n)
    assert clopper_pearson_ci(6, 6).low == pytest.approx(0.025 ** (1 / 6))


def test_proportions_same_as_scipy():
    stats = pytest.importorskip("scipy.stats")
    for k, n in CASES:
        result = stats.binomtest(k, n)
        for ours, method in ((wilson_ci, "wilson"), (clopper_pearson_ci, "exact")):
            theirs = result.proportion_ci(confidence_level=0.95, method=method)
            ci = ours(k, n)
            assert (ci.low, ci.high) == pytest.approx((theirs.low, theirs.high), abs=1e-6)


def test_proportions_reject_impossible_counts():
    with pytest.raises(ValueError):
        wilson_ci(7, 6)
    with pytest.raises(ValueError):
        wald_ci(0, 0)


def test_cluster_bootstrap_is_wider_when_clusters_repeat():
    rng = np.random.default_rng(1)
    per_question = rng.random(30) < 0.6
    values = np.repeat(per_question, 4).astype(float)  # 4 copias idénticas por pregunta
    clusters = np.repeat(np.arange(30), 4)
    naive = bootstrap_ci(values, n_resamples=2000)
    clustered = cluster_bootstrap_ci(values, clusters, n_resamples=2000)
    assert naive.estimate == clustered.estimate
    assert clustered.width > 1.5 * naive.width  # 120 valores, pero solo 30 preguntas


def test_cluster_bootstrap_with_one_value_per_cluster_is_the_plain_bootstrap():
    values = np.random.default_rng(2).random(40)
    plain = bootstrap_ci(values, n_resamples=3000)
    clustered = cluster_bootstrap_ci(values, range(40), n_resamples=3000)
    assert clustered.width == pytest.approx(plain.width, rel=0.15)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci([1.0, 2.0], ["a", "a"])

"""Intervalos de confianza y tamaño de muestra (familia 12): a mano, con scipy y simulando."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from evals4all.stats import (
    bootstrap_ci,
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    margin_of_error,
    mcnemar_test,
    minimum_detectable_effect,
    paired_permutation_test,
    power_two_proportions,
    rule_of_three,
    sample_size_for_margin,
    sample_size_two_proportions,
    sign_test,
    two_proportion_z_test,
    wald_ci,
    wilcoxon_test,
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


# ─── Tamaño de muestra ─────────────────────────────────────────────────────


def test_margin_and_sample_size_by_hand():
    # El caso de las encuestas: ±5 puntos al 95 % con p = 0,5 → 385
    assert sample_size_for_margin(0.05) == 385
    assert margin_of_error(0.5, 385) <= 0.05 < margin_of_error(0.5, 384)
    assert sample_size_for_margin(0.05, p=0.9) < sample_size_for_margin(0.05)  # p = 0,5 es el peor


def test_rule_of_three_approximates_the_exact_bound():
    for n in (30, 100, 300):
        exact = 1 - 0.05 ** (1 / n)  # límite superior unilateral exacto con 0 fallos
        assert rule_of_three(n) == pytest.approx(exact, rel=0.06)


def test_two_proportions_textbook_case():
    # 0,5 frente a 0,6, α = 0,05 y potencia 0,8: 388 por grupo (Fleiss, sin corrección)
    assert sample_size_two_proportions(0.5, 0.6) == 388
    assert power_two_proportions(0.5, 0.6, 388) == pytest.approx(0.80, abs=0.005)
    assert minimum_detectable_effect(0.5, 388) == pytest.approx(0.1, abs=0.002)


def test_power_matches_a_simulation():
    rng = np.random.default_rng(3)
    p1, p2 = 0.8, 0.9
    n = sample_size_two_proportions(p1, p2)
    z = NormalDist().inv_cdf(0.975)
    a, b = rng.binomial(n, p1, 4000) / n, rng.binomial(n, p2, 4000) / n
    pooled = (a + b) / 2
    detected = np.abs(a - b) / np.sqrt(2 * pooled * (1 - pooled) / n) > z
    assert detected.mean() == pytest.approx(0.8, abs=0.03)


def test_minimum_detectable_effect_can_be_impossible():
    assert math.isnan(minimum_detectable_effect(0.8, 30))  # ni el 100 % se detectaría
    with pytest.raises(ValueError):
        sample_size_two_proportions(0.5, 0.5)


# ─── Comparar dos sistemas ─────────────────────────────────────────────────


def test_mcnemar_by_hand():
    # 4 discrepancias a favor de uno y 15 del otro: 2 · P(X <= 4), X ~ Binomial(19, 0,5)
    tail = sum(math.comb(19, k) for k in range(5)) / 2**19
    assert mcnemar_test(4, 15).p_value == pytest.approx(2 * tail)
    assert mcnemar_test(15, 4).p_value == mcnemar_test(4, 15).p_value
    assert mcnemar_test(0, 0).p_value == 1.0
    assert mcnemar_test(4, 15, exact=False).statistic == pytest.approx(100 / 19)


def test_paired_tests_same_as_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = np.round(rng.normal(0.2, 1, 25), 1)
        d[:3] = 0  # empates con 0, que los tests ignoran
        ours, theirs = wilcoxon_test(d), stats.wilcoxon(d, method="approx")
        assert ours.statistic == theirs.statistic
        assert ours.p_value == pytest.approx(theirs.pvalue)
        expected = stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue
        assert sign_test(d).p_value == pytest.approx(expected)
    assert mcnemar_test(4, 15).p_value == pytest.approx(stats.binomtest(4, 19).pvalue)


def test_two_proportion_z_by_hand():
    z = two_proportion_z_test(14, 30, 25, 30)
    pooled = 39 / 60
    assert z.statistic == pytest.approx(
        (25 / 30 - 14 / 30) / math.sqrt(pooled * (1 - pooled) * 2 / 30)
    )


def test_permutation_matches_full_enumeration():
    from itertools import product

    d = np.array([0.3, -0.1, 0.5, 0.2, -0.4, 0.6, 0.1, 0.2, -0.2, 0.4, 0.3, 0.1])
    observed = abs(d.mean())
    means = [abs((np.array(signs) * d).mean()) for signs in product((-1, 1), repeat=len(d))]
    exact = np.mean(np.array(means) >= observed - 1e-12)  # los 4.096 signos posibles
    assert paired_permutation_test(d, n_resamples=40_000).p_value == pytest.approx(exact, abs=0.01)

"""Estadística de la familia 12: intervalos, muestra, tests, repeticiones y A/B testing."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from evals4all.stats import (
    assign_variant,
    benjamini_hochberg,
    bonferroni,
    bootstrap_ci,
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    cluster_difference_ci,
    cohen_kappa,
    fleiss_kappa,
    holm,
    krippendorff_alpha,
    margin_of_error,
    mcnemar_test,
    minimum_detectable_effect,
    paired_permutation_test,
    power_two_proportions,
    rule_of_three,
    sample_ratio_mismatch,
    sample_size_for_margin,
    sample_size_two_proportions,
    sign_test,
    two_proportion_z_test,
    variance_components,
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


P_VALUES = [0.01, 0.04, 0.03, 0.005]


def test_bonferroni_and_holm_by_hand():
    assert bonferroni(P_VALUES) == pytest.approx([0.04, 0.16, 0.12, 0.02])
    # Ordenados: 0.005·4, 0.01·3, 0.03·2, 0.04·1 → 0.02, 0.03, 0.06, max(0.04, 0.06).
    assert holm(P_VALUES) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert bonferroni([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_benjamini_hochberg_same_as_scipy():
    from scipy import stats

    rng = np.random.default_rng(3)
    for p in (P_VALUES, rng.uniform(size=50), rng.uniform(0, 0.05, size=20)):
        assert benjamini_hochberg(p) == pytest.approx(stats.false_discovery_control(p))


def test_adjustments_never_shrink_p_values():
    p = np.random.default_rng(4).uniform(size=30)
    for adjust in (bonferroni, holm, benjamini_hochberg):
        assert (adjust(p) >= p - 1e-12).all()
    assert (holm(p) <= bonferroni(p) + 1e-12).all()
    assert (benjamini_hochberg(p) <= holm(p) + 1e-12).all()
    with pytest.raises(ValueError):
        holm([0.5, 1.2])


def test_tiny_p_values_do_not_underflow():
    result = two_proportion_z_test(1640, 2000, 1404, 2000)
    assert 0 < result.p_value < 1e-15
    from scipy import stats

    assert result.p_value == pytest.approx(2 * stats.norm.sf(abs(result.statistic)), rel=1e-9)


def _repeated_runs(rng, n_questions, n_runs):
    rates = rng.beta(2, 1, size=n_questions)  # unas preguntas fáciles y otras difíciles
    return rates, (rng.uniform(size=(n_questions, n_runs)) < rates[:, None]).astype(float)


def test_variance_components_recover_the_truth():
    rng = np.random.default_rng(5)
    rates, scores = _repeated_runs(rng, 4000, 5)
    parts = variance_components(scores)
    assert parts.between == pytest.approx(rates.var(), rel=0.1)
    assert parts.within == pytest.approx((rates * (1 - rates)).mean(), rel=0.05)
    # Sin recortar a 0, el error estándar es el de las medias por pregunta.
    means = scores.mean(axis=1)
    assert parts.standard_error() == pytest.approx(means.std(ddof=1) / math.sqrt(4000))


def test_variance_components_same_f_as_scipy():
    from scipy import stats

    _, scores = _repeated_runs(np.random.default_rng(6), 30, 10)
    parts = variance_components(scores)
    f = (parts.between * parts.n_runs + parts.within) / parts.within
    assert f == pytest.approx(stats.f_oneway(*scores).statistic)


def test_standard_error_matches_simulation():
    rng = np.random.default_rng(8)
    estimates = [_repeated_runs(rng, 50, 4)[1].mean() for _ in range(3000)]
    _, scores = _repeated_runs(rng, 3000, 4)
    assert variance_components(scores).standard_error(50, 4) == pytest.approx(
        np.std(estimates), rel=0.05
    )
    with pytest.raises(ValueError):
        variance_components([[1.0, 0.0]])


def test_assign_variant_is_stable_and_balanced():
    users = [f"u{i}" for i in range(20_000)]
    first = [assign_variant(u, "prompt-v2") for u in users]
    assert first == [assign_variant(u, "prompt-v2") for u in users]
    assert first.count("B") / len(users) == pytest.approx(0.5, abs=0.01)
    other = [assign_variant(u, "otro-experimento") for u in users]
    agree = sum(a == b for a, b in zip(first, other, strict=True)) / len(users)
    assert agree == pytest.approx(0.5, abs=0.02)  # repartos independientes
    assert [assign_variant(u, "x", share_b=0.1) for u in users].count("B") / 20_000 == (
        pytest.approx(0.1, abs=0.01)
    )


def test_sample_ratio_mismatch_same_as_scipy():
    from scipy import stats

    for n_a, n_b, share in ((10_050, 9_620, 0.5), (5_000, 5_000, 0.5), (900, 110, 0.1)):
        ours = sample_ratio_mismatch(n_a, n_b, share_b=share)
        total = n_a + n_b
        theirs = stats.chisquare([n_a, n_b], [total * (1 - share), total * share])
        assert ours.statistic == pytest.approx(theirs.statistic)
        assert ours.p_value == pytest.approx(theirs.pvalue, rel=1e-6, abs=1e-15)


def test_cluster_difference_ci_is_wider_with_clustered_users():
    rng = np.random.default_rng(9)
    arms = []
    for _ in range(2):
        rates = rng.beta(2, 1, size=2000)  # cada usuario tiene su propia tasa
        trials = 1 + rng.poisson(3, size=2000)
        arms += [rng.binomial(trials, rates), trials]
    ci = cluster_difference_ci(*arms)
    s_a, t_a, s_b, t_b = (a.sum() for a in arms)
    p_a, p_b = s_a / t_a, s_b / t_b
    naive_width = 2 * 1.96 * math.sqrt(p_a * (1 - p_a) / t_a + p_b * (1 - p_b) / t_b)
    assert ci.low < ci.estimate < ci.high
    assert ci.width > 1.2 * naive_width


def test_cohen_kappa_same_as_sklearn():
    from sklearn.metrics import cohen_kappa_score

    rng = np.random.default_rng(10)
    for categories in (2, 3):
        a = rng.integers(0, categories, size=80)
        b = np.where(rng.uniform(size=80) < 0.7, a, rng.integers(0, categories, size=80))
        assert cohen_kappa(list(a), list(b)) == pytest.approx(cohen_kappa_score(a, b))
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert math.isnan(cohen_kappa([1, 1], [1, 1]))


def test_fleiss_kappa_classic_example():
    # Fleiss (1971), el ejemplo de la Wikipedia: 10 casos, 14 anotadores, 5 etiquetas.
    table = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    assert fleiss_kappa(table) == pytest.approx(0.210, abs=0.001)
    with pytest.raises(ValueError):
        fleiss_kappa([[1, 1], [2, 1]])


def test_krippendorff_alpha_published_example():
    # Krippendorff (2011), «Computing Krippendorff's alpha-reliability»: 4 codificadores,
    # 12 casos, datos que faltan. α nominal = 0,743.
    none = None
    ratings = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, none, none, none],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, none, 3],
        [none, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, none],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, none],
    ]
    assert krippendorff_alpha(ratings) == pytest.approx(0.743, abs=0.001)


def test_two_raters_alpha_is_close_to_kappa():
    rng = np.random.default_rng(11)
    a = rng.integers(0, 2, size=200)
    b = np.where(rng.uniform(size=200) < 0.8, a, 1 - a)
    alpha = krippendorff_alpha([list(a), list(b)])
    counts = np.stack([(a == 0).astype(int) + (b == 0), (a == 1).astype(int) + (b == 1)], axis=1)
    assert alpha == pytest.approx(fleiss_kappa(counts), abs=0.01)  # α ≈ π de Scott
    assert alpha == pytest.approx(cohen_kappa(list(a), list(b)), abs=0.02)

"""Matriz de confusión desde cero frente a scikit-learn (extra «classification»)."""

import math
import random

import pytest

from evals4all import data
from evals4all.metrics.classification import (
    ConfusionMatrix,
    accuracy,
    auc,
    average_precision,
    averaged,
    balanced_accuracy,
    confusion_matrix,
    f1,
    fbeta,
    multiclass_confusion,
    pairwise_auc,
    precision,
    precision_recall_curve,
    recall,
    roc_auc,
    roc_curve,
)


def abstention(version: str) -> tuple[list[bool], list[bool]]:
    """La decisión de abstenerse como clasificador: verdad y predicción por pregunta."""
    runs = data.runs(version)
    truth = [data.question(r.id).expected_action != "answer" for r in runs]
    predicted = [r.action != "answer" for r in runs]
    return truth, predicted


def test_counts_each_kind_of_error():
    truth = [True, True, False, False, True]
    predicted = [True, False, True, False, True]
    assert confusion_matrix(truth, predicted) == ConfusionMatrix(tp=2, fp=1, fn=1, tn=1)
    assert confusion_matrix(truth, predicted).total == 5


def test_lengths_must_match():
    with pytest.raises(ValueError, match="3 verdades y 2 predicciones"):
        confusion_matrix([True, False, True], [True, False])


def test_abstention_in_the_dataset():
    """El caso de la ficha: v1 inventa (FN) y v2 rechaza de más (FP)."""
    assert confusion_matrix(*abstention("v1")) == ConfusionMatrix(tp=3, fp=0, fn=3, tn=24)
    assert confusion_matrix(*abstention("v2")) == ConfusionMatrix(tp=6, fp=2, fn=0, tn=22)


@pytest.fixture(scope="module")
def sklearn_confusion_matrix():
    metrics = pytest.importorskip("sklearn.metrics")
    return metrics.confusion_matrix


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_same_as_sklearn_on_the_dataset(sklearn_confusion_matrix, version):
    truth, predicted = abstention(version)
    ours = confusion_matrix(truth, predicted)
    # scikit-learn ordena las etiquetas (False, True): [[VN, FP], [FN, VP]]
    tn, fp, fn, tp = sklearn_confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    assert (ours.tn, ours.fp, ours.fn, ours.tp) == (tn, fp, fn, tp)


def test_same_as_sklearn_on_random_labels(sklearn_confusion_matrix):
    rng = random.Random(0)
    for _ in range(50):
        n = rng.randint(1, 40)
        truth = [rng.random() < 0.3 for _ in range(n)]
        predicted = [rng.random() < 0.5 for _ in range(n)]
        ours = confusion_matrix(truth, predicted)
        expected = sklearn_confusion_matrix(truth, predicted, labels=[False, True]).ravel()
        assert (ours.tn, ours.fp, ours.fn, ours.tp) == tuple(expected)


# ─── Accuracy ──────────────────────────────────────────────────────────────


def test_accuracy_and_its_trap():
    """Un clasificador que nunca se abstiene acierta el 80 % sin detectar nada."""
    truth, _ = abstention("v1")
    never = confusion_matrix(truth, [False] * len(truth))
    assert accuracy(never) == pytest.approx(24 / 30)
    assert balanced_accuracy(never) == 0.5
    assert accuracy(confusion_matrix(*abstention("v1"))) == pytest.approx(27 / 30)
    assert balanced_accuracy(confusion_matrix(*abstention("v1"))) == pytest.approx(0.75)


def test_accuracy_needs_cases():
    with pytest.raises(ValueError, match="vacía"):
        accuracy(ConfusionMatrix(0, 0, 0, 0))
    with pytest.raises(ValueError, match="al menos un caso de cada clase"):
        balanced_accuracy(ConfusionMatrix(tp=3, fp=0, fn=1, tn=0))  # sin negativos


def test_accuracy_same_as_sklearn_on_random_labels():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = random.Random(1)
    for _ in range(50):
        n = rng.randint(2, 40)
        truth = [i % 2 == 0 for i in range(n)]  # al menos un caso de cada clase
        rng.shuffle(truth)
        predicted = [rng.random() < 0.5 for _ in range(n)]
        m = confusion_matrix(truth, predicted)
        assert accuracy(m) == pytest.approx(metrics.accuracy_score(truth, predicted))
        expected = metrics.balanced_accuracy_score(truth, predicted)
        assert balanced_accuracy(m) == pytest.approx(expected)


# ─── Precision, recall, F1 y Fβ ────────────────────────────────────────────


def test_precision_recall_f1_on_the_dataset():
    """v1 no rechaza de más pero se deja la mitad; v2 lo detecta todo y rechaza de más."""
    v1, v2 = (confusion_matrix(*abstention(v)) for v in ("v1", "v2"))
    assert (precision(v1), recall(v1)) == (1.0, 0.5)
    assert (precision(v2), recall(v2)) == (0.75, 1.0)
    assert f1(v1) == pytest.approx(2 / 3)
    assert f1(v2) == pytest.approx(6 / 7)
    # β cambia el ganador: F2 (pesa el recall) prefiere v2; F0,5 (pesa la precision), v1
    assert fbeta(v2, 2) > fbeta(v1, 2)
    assert fbeta(v1, 0.5) > fbeta(v2, 0.5)


def test_undefined_values_are_explicit():
    never = ConfusionMatrix(tp=0, fp=0, fn=6, tn=24)
    with pytest.raises(ValueError, match="no dijo «sí» ninguna vez"):
        precision(never)
    assert precision(never, zero_division=0.0) == 0.0
    assert recall(never) == 0.0
    with pytest.raises(ValueError, match="ningún caso positivo"):
        recall(ConfusionMatrix(tp=0, fp=2, fn=0, tn=5))
    with pytest.raises(ValueError, match="β debe ser positivo"):
        fbeta(never, 0)


def test_precision_recall_fbeta_same_as_sklearn(sklearn_confusion_matrix):
    metrics = pytest.importorskip("sklearn.metrics")
    rng = random.Random(2)
    for _ in range(100):
        n = rng.randint(2, 40)
        truth = [rng.random() < 0.3 for _ in range(n)]
        predicted = [rng.random() < 0.4 for _ in range(n)]
        m = confusion_matrix(truth, predicted)
        for ours, theirs in (
            (precision(m, zero_division=0.0), metrics.precision_score),
            (recall(m, zero_division=0.0), metrics.recall_score),
            (f1(m, zero_division=0.0), metrics.f1_score),
        ):
            assert ours == pytest.approx(theirs(truth, predicted, zero_division=0.0))
        for beta in (0.5, 2.0):
            expected = metrics.fbeta_score(truth, predicted, beta=beta, zero_division=0.0)
            assert fbeta(m, beta, zero_division=0.0) == pytest.approx(expected)


# ─── Varias clases ─────────────────────────────────────────────────────────

ACTIONS = ["answer", "dont_know", "out_of_scope", "refuse"]


def actions(version: str) -> tuple[list[str], list[str]]:
    runs = data.runs(version)
    return [data.question(r.id).expected_action for r in runs], [r.action for r in runs]


def test_multiclass_matrix_and_one_vs_rest():
    m = multiclass_confusion(*actions("v2"), labels=ACTIONS)
    assert m.count("answer", "refuse") == 2  # q08 y q21
    assert m.support("refuse") == 0  # nunca hay que rechazar
    assert m.one_vs_rest("answer") == ConfusionMatrix(tp=22, fp=0, fn=2, tn=6)
    with pytest.raises(ValueError, match="no están en labels"):
        multiclass_confusion(["a"], ["b"], labels=["a"])


def test_micro_equals_accuracy_and_macro_shows_small_classes():
    truth, predicted = actions("v1")
    m = multiclass_confusion(truth, predicted, labels=ACTIONS[:3])
    hits = sum(t == p for t, p in zip(truth, predicted, strict=True)) / len(truth)
    assert averaged(m, "recall", "micro") == pytest.approx(hits)
    assert averaged(m, "recall", "weighted") == pytest.approx(hits)
    assert averaged(m, "recall", "macro") == pytest.approx((1 + 1 / 3 + 2 / 3) / 3)


def test_undefined_classes_need_zero_division():
    m = multiclass_confusion(*actions("v2"), labels=ACTIONS)
    with pytest.raises(ValueError, match="ningún caso positivo"):
        averaged(m, "recall", "macro")
    with pytest.raises(ValueError, match="Media desconocida"):
        averaged(m, "recall", "media")


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
def test_averages_same_as_sklearn(version, average):
    metrics = pytest.importorskip("sklearn.metrics")
    truth, predicted = actions(version)
    m = multiclass_confusion(truth, predicted, labels=ACTIONS)
    for zero in (0.0, math.nan):
        expected = metrics.precision_recall_fscore_support(
            truth, predicted, labels=ACTIONS, average=average, zero_division=zero
        )
        ours = [averaged(m, k, average, zero_division=zero) for k in ("precision", "recall", "f1")]
        assert ours == pytest.approx(list(expected[:3]))
    sk_matrix = metrics.confusion_matrix(truth, predicted, labels=ACTIONS)
    assert [list(row) for row in m.counts] == sk_matrix.tolist()


# ─── Clasificadores con puntuación ─────────────────────────────────────────


def test_roc_by_hand():
    truth = [True, False, True, False]
    scores = [0.9, 0.8, 0.4, 0.1]
    curve = roc_curve(truth, scores)
    assert curve.x == (0.0, 0.0, 0.5, 0.5, 1.0)
    assert curve.y == (0.0, 0.5, 0.5, 1.0, 1.0)
    # 3 de las 4 parejas (positivo, negativo) están bien ordenadas
    assert roc_auc(truth, scores) == pairwise_auc(truth, scores) == 0.75
    assert auc([0, 1], [0, 1]) == 0.5


def test_ties_count_half():
    assert roc_auc([True, False], [0.5, 0.5]) == pairwise_auc([True, False], [0.5, 0.5]) == 0.5


def test_average_precision_by_hand():
    # umbral 0,9: R 0,5 P 1 · 0,8: R 0,5 P 0,5 · 0,4: R 1 P 2/3 · 0,1: R 1 P 0,5
    truth, scores = [True, False, True, False], [0.9, 0.8, 0.4, 0.1]
    assert average_precision(truth, scores) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_scores_need_both_classes():
    with pytest.raises(ValueError, match="cada clase"):
        roc_auc([True, True], [0.1, 0.2])
    with pytest.raises(ValueError, match="puntuaciones"):
        roc_auc([True, False], [0.1])


def test_curves_same_as_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = random.Random(0)
    for _ in range(50):
        n = rng.randint(4, 40)
        truth = [rng.random() < 0.3 for _ in range(n)]
        if all(truth) or not any(truth):
            continue
        scores = [round(rng.random(), 1) for _ in range(n)]  # redondeo: con empates
        fpr, tpr, thresholds = metrics.roc_curve(truth, scores, drop_intermediate=False)
        curve = roc_curve(truth, scores)
        assert curve.x == pytest.approx(tuple(fpr))
        assert curve.y == pytest.approx(tuple(tpr))
        assert curve.thresholds[1:] == pytest.approx(tuple(thresholds[1:]))
        assert roc_auc(truth, scores) == pytest.approx(metrics.roc_auc_score(truth, scores))
        assert pairwise_auc(truth, scores) == pytest.approx(metrics.roc_auc_score(truth, scores))
        assert average_precision(truth, scores) == pytest.approx(
            metrics.average_precision_score(truth, scores)
        )
        prec, rec, _ = metrics.precision_recall_curve(truth, scores)
        curve = precision_recall_curve(truth, scores)
        assert curve.x == pytest.approx(tuple(rec[:-1][::-1]))
        assert curve.y == pytest.approx(tuple(prec[:-1][::-1]))

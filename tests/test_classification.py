"""Matriz de confusión desde cero frente a scikit-learn (extra «classification»)."""

import random

import pytest

from evals4all import data
from evals4all.metrics.classification import ConfusionMatrix, confusion_matrix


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

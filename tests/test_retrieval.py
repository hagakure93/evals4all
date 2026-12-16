"""Métricas de recuperación desde cero: casos a mano y comparación con ranx (extra «retrieval»)."""

import math
import warnings

import pytest

from evals4all import data
from evals4all.metrics.retrieval import (
    average_precision,
    dcg,
    hit_rate,
    hits,
    ndcg,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant,
)

GRADES = {"a": 3, "b": 0, "c": 1}  # «b» está juzgado, pero no es relevante
RANKING = ["b", "a", "x", "c"]


def test_relevant_uses_the_threshold():
    assert relevant(GRADES) == {"a", "c"}
    assert relevant(GRADES, threshold=2) == {"a"}


def test_counts_by_hand():
    assert hits(RANKING, GRADES, 2) == 1
    assert hit_rate(RANKING, GRADES, 1) == 0.0
    assert hit_rate(RANKING, GRADES, 2) == 1.0
    assert precision_at_k(RANKING, GRADES, 2) == 0.5
    assert recall_at_k(RANKING, GRADES, 2) == 0.5
    assert recall_at_k(RANKING, GRADES) == 1.0


def test_precision_divides_by_k_even_if_fewer_were_retrieved():
    assert precision_at_k(["a"], GRADES, 5) == 0.2


def test_reciprocal_rank_only_sees_the_first():
    assert reciprocal_rank(RANKING, GRADES) == 0.5
    assert reciprocal_rank(["x", "y"], GRADES) == 0.0


def test_average_precision_counts_the_missing_ones():
    # relevantes en las posiciones 2 y 4: (1/2 + 2/4) / 2
    assert average_precision(RANKING, GRADES) == pytest.approx(0.5)
    # solo encuentra «a» en la posición 1: (1/1) / 2 relevantes
    assert average_precision(["a"], GRADES) == 0.5


def test_dcg_and_ndcg_by_hand():
    assert dcg(RANKING, GRADES) == pytest.approx(3 / math.log2(3) + 1 / math.log2(5))
    assert ndcg(["a", "c", "b"], GRADES) == pytest.approx(1.0)
    assert ndcg(["c", "a"], GRADES) < ndcg(["a", "c"], GRADES)
    linear = ndcg(["c", "a"], GRADES, gain="linear")
    assert ndcg(["c", "a"], GRADES, gain="exponential") < linear


def test_invalid_input():
    with pytest.raises(ValueError):
        recall_at_k(RANKING, {"b": 0})
    with pytest.raises(ValueError):
        precision_at_k(RANKING, GRADES, 0)
    with pytest.raises(ValueError):
        ndcg(RANKING, GRADES, gain="cuadrática")


def _scorable():
    return [q for q in data.golden() if relevant(q.relevant_docs)]


def test_dataset_has_rankings_for_both_versions():
    assert len(_scorable()) == 28
    for q in data.golden():
        assert set(q.retrieved) == {"v1", "v2"}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_same_as_ranx_on_the_dataset(version):
    ranx = pytest.importorskip("ranx")
    questions = _scorable()
    qrels = ranx.Qrels({q.id: dict(q.relevant_docs) for q in questions})
    # ranx ordena por puntuación: la posición 1 recibe la más alta
    run = ranx.Run(
        {
            q.id: {doc: len(q.retrieved[version]) - i for i, doc in enumerate(q.retrieved[version])}
            for q in questions
        }
    )
    ours = {
        "hit_rate@1": lambda r, g: hit_rate(r, g, 1),
        "hit_rate@3": lambda r, g: hit_rate(r, g, 3),
        "precision@3": lambda r, g: precision_at_k(r, g, 3),
        "precision@5": lambda r, g: precision_at_k(r, g, 5),
        "recall@1": lambda r, g: recall_at_k(r, g, 1),
        "recall@3": lambda r, g: recall_at_k(r, g, 3),
        "recall@5": lambda r, g: recall_at_k(r, g, 5),
        "mrr@5": lambda r, g: reciprocal_rank(r, g, 5),
        "map@5": lambda r, g: average_precision(r, g, 5),
        "ndcg@3": lambda r, g: ndcg(r, g, 3),
        "ndcg@5": lambda r, g: ndcg(r, g, 5),
        "ndcg_burges@5": lambda r, g: ndcg(r, g, 5, gain="exponential"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = ranx.evaluate(qrels, run, list(ours), return_mean=False)
    for metric, fn in ours.items():
        for q, value in zip(questions, theirs[metric], strict=True):
            assert fn(q.retrieved[version], q.relevant_docs) == pytest.approx(value), (metric, q.id)

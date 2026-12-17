"""Métricas de recuperación desde cero: casos a mano, preguntas del dataset calculadas a mano
y comparación con las métricas por IDs de Ragas (extra «llm»)."""

import asyncio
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


def _q(qid, version):
    q = data.question(qid)
    return q.retrieved[version], q.relevant_docs


def test_reciprocal_rank_on_the_dataset():
    # q10 v1: el primero solo comparte palabras; el relevante está en la posición 2
    assert reciprocal_rank(*_q("q10", "v1")) == 0.5
    # q13 v1: el folleto de 2025 y otro sin nota delante; el relevante, en la 3
    assert reciprocal_rank(*_q("q13", "v1")) == pytest.approx(1 / 3)
    assert reciprocal_rank(*_q("q13", "v2")) == 1.0


def test_average_precision_on_the_dataset():
    # relevantes en las posiciones 2 y 3: (1/2 + 2/3) / 2
    assert average_precision(*_q("q10", "v1")) == pytest.approx((1 / 2 + 2 / 3) / 2)
    # q19 v1: relevantes en las posiciones 1 y 5: (1/1 + 2/5) / 2
    assert average_precision(*_q("q19", "v1")) == pytest.approx(0.7)
    assert average_precision(*_q("q19", "v2")) == 1.0
    # q03 v1: le falta hipotecas#2; los relevantes que tiene, en 1 y 3, se dividen entre 3
    assert average_precision(*_q("q03", "v1")) == pytest.approx((1 / 1 + 2 / 3) / 3)


def test_ndcg_on_the_dataset():
    # q10 v1: notas 0, 3, 1 en las tres primeras posiciones; ideal: 3, 1
    dcg_q10 = 3 / math.log2(3) + 1 / math.log2(4)
    ideal_q10 = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg(*_q("q10", "v1"), 5) == pytest.approx(dcg_q10 / ideal_q10)
    # q19 v1: notas 3 en las posiciones 1 y 5; ideal: 3 y 3 en 1 y 2
    expected = (3 + 3 / math.log2(6)) / (3 + 3 / math.log2(3))
    assert ndcg(*_q("q19", "v1"), 5) == pytest.approx(expected)
    # con todas las notas iguales, la ganancia exponencial da lo mismo
    assert ndcg(*_q("q19", "v1"), 5, gain="exponential") == pytest.approx(expected)
    assert ndcg(*_q("q19", "v2"), 5) == pytest.approx(1.0)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_rank_metrics_are_bounded_on_the_dataset(version):
    for q in _scorable():
        ranking = q.retrieved[version]
        for fn in (reciprocal_rank, average_precision):
            assert 0 <= fn(ranking, q.relevant_docs) <= 1
        assert 0 <= ndcg(ranking, q.relevant_docs, 5) <= 1 + 1e-12
        # el MAP nunca supera al Recall: los relevantes que faltan suman 0
        assert average_precision(ranking, q.relevant_docs) <= recall_at_k(ranking, q.relevant_docs)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_same_as_ragas_id_based_on_the_dataset(version):
    pytest.importorskip("ragas")
    from ragas import SingleTurnSample

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    async def scores(q):
        sample = SingleTurnSample(
            retrieved_context_ids=q.retrieved[version],
            reference_context_ids=sorted(relevant(q.relevant_docs)),
        )
        p = await IDBasedContextPrecision().single_turn_ascore(sample)
        r = await IDBasedContextRecall().single_turn_ascore(sample)
        return p, r

    for q in _scorable():
        k = len(q.retrieved[version])
        p, r = asyncio.run(scores(q))
        assert precision_at_k(q.retrieved[version], q.relevant_docs, k) == pytest.approx(p), q.id
        assert recall_at_k(q.retrieved[version], q.relevant_docs, k) == pytest.approx(r), q.id


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_ndcg_same_as_scikit_learn_on_the_dataset(version):
    metrics = pytest.importorskip("sklearn.metrics")
    for q in _scorable():
        ranking = q.retrieved[version]
        # los fragmentos recuperados y los juzgados; los no recuperados, con puntuación 0
        docs = list(dict.fromkeys(ranking + list(q.relevant_docs)))
        y_true = [[q.relevant_docs.get(d, 0) for d in docs]]
        y_score = [[len(ranking) - ranking.index(d) if d in ranking else 0 for d in docs]]
        for k in (3, 5):
            theirs = metrics.ndcg_score(y_true, y_score, k=k)
            assert ndcg(ranking, q.relevant_docs, k) == pytest.approx(theirs), (q.id, k)

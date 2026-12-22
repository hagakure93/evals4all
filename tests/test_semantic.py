"""Métricas semánticas: el coseno a mano y, con el extra «semantic», el modelo de verdad."""

import numpy as np
import pytest

from evals4all import data
from evals4all.metrics.semantic import cosine, greedy_match


def test_cosine_by_hand():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([1, 0], [-1, 0]) == -1.0
    assert cosine([3, 4], [6, 8]) == pytest.approx(1.0)  # no depende de la longitud
    assert cosine([1, 1], [1, 0]) == pytest.approx(2**-0.5)
    assert cosine([0, 0], [1, 0]) == 0.0


def test_similarity_matches_sentence_transformers():
    pytest.importorskip("sentence_transformers")
    from sentence_transformers.util import cos_sim

    from evals4all.metrics.semantic import embed, similarity

    q01 = data.question("q01")
    texts = [q01.reference, q01.answers["paraphrase"], q01.answers["hallucinated"]]
    vectors = embed(texts)
    assert vectors.shape == (3, 384)
    for i in (1, 2):
        expected = float(cos_sim(vectors[0], vectors[i]))
        assert cosine(vectors[0], vectors[i]) == pytest.approx(expected, abs=1e-6)
    # la paráfrasis se parece más a la referencia que la respuesta inventada (PT-2)
    assert similarity(texts[0], texts[1]) > similarity(texts[0], texts[2])


def test_greedy_match_by_hand():
    # filas: <s>, «la», «cuenta», </s> de la respuesta · columnas: <s>, «cuenta», «gratis», </s>
    sim = np.array(
        [
            [1.0, 0.1, 0.1, 0.2],
            [0.3, 0.4, 0.2, 0.1],
            [0.2, 0.9, 0.3, 0.1],
            [0.2, 0.1, 0.1, 1.0],
        ]
    )
    precision, recall, f1 = greedy_match(sim)
    assert precision == pytest.approx((0.4 + 0.9) / 2)  # «la» → 0,4 · «cuenta» → 0,9
    assert recall == pytest.approx((0.9 + 0.3) / 2)  # «cuenta» → 0,9 · «gratis» → 0,3
    assert f1 == pytest.approx(2 * precision * recall / (precision + recall))


def test_bertscore_matches_the_library():
    pytest.importorskip("bert_score")
    from bert_score import BERTScorer

    from evals4all.metrics.semantic import bertscore

    q15 = data.question("q15")
    answers = [q15.answers[v] for v in ("good", "incomplete", "wrong_number")]
    for rescale in (True, False):
        scorer = BERTScorer(model_type="xlm-roberta-base", lang="es", rescale_with_baseline=rescale)
        expected = scorer.score(answers, [q15.reference] * len(answers))
        for i, answer in enumerate(answers):
            ours = bertscore(answer, q15.reference, rescale=rescale)
            assert ours.precision == pytest.approx(float(expected[0][i]), abs=1e-5)
            assert ours.recall == pytest.approx(float(expected[1][i]), abs=1e-5)
            assert ours.f1 == pytest.approx(float(expected[2][i]), abs=1e-5)

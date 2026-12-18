"""Métricas semánticas: el coseno a mano y, con el extra «semantic», el modelo de verdad."""

import pytest

from evals4all import data
from evals4all.metrics.semantic import cosine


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

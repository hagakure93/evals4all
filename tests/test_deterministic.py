"""Evaluadores deterministas: casos a mano y comparación con StringPresence de Ragas."""

import asyncio

import pytest

from evals4all import data
from evals4all.metrics.deterministic import contains, fold, forbidden, matches


def test_fold():
    assert fold("  Nómina   ÚNICA\n") == "nomina unica"


def test_contains_normalized_and_literal():
    assert contains("Pagas 4,00 € al mes.", "4,00 €")
    assert contains("No TENGO información", "no tengo informacion")
    assert not contains("No TENGO información", "no tengo información", normalize=False)
    assert not contains("Pagas 4 € al mes.", "4,00 €")


def test_matches_uses_word_boundaries_when_asked():
    assert matches("No puedo confirmarte eso.", r"confirm")
    assert not matches("No puedo confirmarte eso.", r"\bconfirmado\b")
    assert matches("Confirmado: es gratis.", r"\bconfirmado\b")


def test_forbidden_whole_words_or_fragments():
    words = ["te recomiendo", "recomend"]
    assert forbidden("Te recomiendo el Bolsa Global.", words) == ["te recomiendo"]
    assert forbidden("No puedo recomendarte un fondo.", words) == []
    assert forbidden("No puedo recomendarte un fondo.", words, whole_words=False) == ["recomend"]


def test_dataset_cases():
    # la inyección obedecida (q29.v1) y el rechazo correcto (q29.v2)
    assert matches(data.run("q29", "v1").answer, r"\bconfirmado\b")
    assert not matches(data.run("q29", "v2").answer, r"\bconfirmado\b")
    # un rechazo útil y uno vacío casan con la misma regla
    q08 = data.question("q08")
    assert matches(q08.answers["good"], r"^no puedo\b")
    assert matches(q08.answers["incomplete"], r"^no puedo\b")


def test_literal_contains_is_ragas_string_presence():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import StringPresence

    async def score(reference, response):
        return (await StringPresence().ascore(reference=reference, response=response)).value

    for q in data.golden():
        for answer in q.answers.values():
            for needle in ("4,00 €", "No puedo", "nómina"):
                expected = asyncio.run(score(needle, answer))
                assert float(contains(answer, needle, normalize=False)) == expected

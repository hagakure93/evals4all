"""Exact Match y F1 de tokens desde cero, con casos calculados a mano."""

import pytest

from evals4all import data
from evals4all.metrics.exact_match import exact_match, normalize, token_f1


def test_normalize_drops_case_punctuation_accents_and_articles():
    assert normalize("¿La NÓMINA, el 4,00 €?") == ["nomina", "4,00", "€"]
    assert normalize("La nómina", strip_accents=False) == ["nómina"]
    assert normalize("la casa", articles=frozenset()) == ["la", "casa"]


def test_exact_match_after_normalizing():
    assert exact_match("4,00 € AL MES", "4,00 € al mes.") == 1.0
    assert exact_match("3,00 € al mes", "4,00 € al mes") == 0.0
    assert exact_match("13 meses", ["30 días", "13 meses"]) == 1.0


def test_token_f1_by_hand():
    # respuesta: desde, app (2) · referencia: desde, app, en, tarjetas (4) · comunes: 2
    f = token_f1("Desde la app.", "Desde la app, en Tarjetas.")
    assert (f.precision, f.recall) == (1.0, 0.5)
    assert f.f1 == pytest.approx(2 / 3)
    assert f.common == 2


def test_token_f1_counts_repetitions_once_per_match():
    f = token_f1("app app app", "app")
    assert f.precision == pytest.approx(1 / 3)
    assert f.recall == 1.0


def test_token_f1_empty_cases_follow_squad():
    assert token_f1("", "").f1 == 1.0
    assert token_f1("¿?", "algo").f1 == 0.0


def test_token_f1_takes_the_best_reference():
    assert token_f1("trece meses", ["30 días", "trece meses"]).f1 == 1.0


def test_on_the_dataset_hallucination_beats_paraphrase():
    """El ejemplo de la ficha: q12 inventada puntúa más que la paráfrasis correcta."""
    q = data.question("q12")
    assert (
        token_f1(q.answers["hallucinated"], q.reference).f1
        > token_f1(q.answers["paraphrase"], q.reference).f1
    )

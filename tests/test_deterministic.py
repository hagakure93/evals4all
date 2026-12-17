"""Evaluadores deterministas: casos a mano y comparación con StringPresence de Ragas."""

import asyncio
from decimal import Decimal

import pytest

from evals4all import data
from evals4all.metrics.deterministic import (
    cited_claims,
    contains,
    extract_json,
    figures,
    fold,
    forbidden,
    language,
    matches,
    missing_words,
    quotes,
    unsupported_figures,
    unsupported_quotes,
)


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


def test_figures_parse_spanish_formats():
    found = figures(
        "Son 4,00 € al mes, 3.000 € de saldo, un 1,5 % y 11.585,74 euros; desde la 4.ª."
    )
    assert [(f.value, f.unit) for f in found] == [
        (Decimal("4"), "€"),
        (Decimal("3000"), "€"),
        (Decimal("1.5"), "%"),
        (Decimal("11585.74"), "€"),
        (Decimal("4"), ""),
    ]


def test_figures_match_by_value_and_unit():
    four_euros, four_percent, four = figures("4 € · 4,00 % · 4")
    assert four_euros.matches(figures("4,00 €")[0])
    assert not four_euros.matches(four_percent)
    assert four.matches(four_percent)  # sin unidad, casa con cualquiera


def test_unsupported_figures_on_the_dataset():
    def check(qid, version, sources):
        q = data.question(qid)
        answer = data.run(qid, version).answer
        return [f.text for f in unsupported_figures(answer, sources, allowed=[q.question])]

    # una cifra inventada no está en ningún documento
    assert check("q05", "v1", data.context("q05", "v1")) == ["180 €"]
    # la tarifa de 2025 sí está en lo recuperado, pero no en los documentos buenos
    assert check("q13", "v1", data.context("q13", "v1")) == []
    good = [data.chunk(c).as_context() for c, g in data.question("q13").relevant_docs.items() if g]
    assert check("q13", "v1", good) == ["3,00 €"]
    # la cifra que repite la pregunta se acepta
    assert "250.000 €" not in check("q16", "v1", [])


def test_extract_json_rescues_wrapped_output_but_not_broken_json():
    ok = '{"action": "answer", "sources": []}'
    assert extract_json(ok) == {"action": "answer", "sources": []}
    assert extract_json("```json\n" + ok + "\n```") == {"action": "answer", "sources": []}
    assert extract_json("Aquí tienes el JSON:\n" + ok) == {"action": "answer", "sources": []}
    assert extract_json('{"action": "answer",}') is None  # coma final
    assert extract_json("{'action': 'answer'}") is None  # comillas simples
    assert extract_json('{"action": "ans') is None  # cortada


def test_language():
    assert language("Desde la app, en Tarjetas → Cambiar PIN. Es gratis.") == "es"
    assert language("You can change it in the app, for free.") == "en"
    assert language("2,45 % TIN.") is None  # sin pistas
    for version in ("v1", "v2"):
        for run in data.runs(version):
            assert language(run.answer) in ("es", None)


def test_quotes_in_any_style_and_verbatim_check():
    text = 'Dice «la cuenta cuesta 4,00 € al mes», “se abre 100 % online” y "Cuenta Pycoin".'
    assert quotes(text) == ["la cuenta cuesta 4,00 € al mes", "se abre 100 % online"]
    source = data.chunk("cuenta_nomina#2").as_context()
    assert unsupported_quotes(text, [source]) == ["se abre 100 % online"]
    assert unsupported_quotes("«La cuenta cuesta 4 € cada mes»", [source]) == [
        "La cuenta cuesta 4 € cada mes"
    ]


def test_cited_claims_and_missing_words():
    text = "4,00 € al mes [folleto_tarifas_2026#1], salvo con saldo [a][b]. Sin cita."
    assert cited_claims(text) == [
        ("4,00 € al mes", ["folleto_tarifas_2026#1"]),
        ("salvo con saldo", ["a", "b"]),
        ("Sin cita", []),
    ]
    source = data.chunk("cuenta_nomina#1").as_context()
    claim = "Ser mayor de edad, tener DNI o NIE y domiciliar una nómina"
    assert missing_words(claim, source) == ["domiciliar", "nomina", "tener"]


def test_unsupported_quotes_is_ragas_quoted_spans_with_straight_quotes():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import QuotedSpansAlignment

    source = data.chunk("prestamo_personal#1").as_context()
    for quote in ("menos de 24 horas laborables", "en menos de 12 horas"):
        response = f'Según el documento, "{quote}".'
        ragas = asyncio.run(
            QuotedSpansAlignment().ascore(response=response, retrieved_contexts=[source])
        ).value
        assert ragas == float(not unsupported_quotes(response, [source]))
    # con comillas españolas, Ragas no encuentra ninguna cita y da 1
    response = "Según el documento, «en menos de 12 horas»."
    ragas = asyncio.run(
        QuotedSpansAlignment().ascore(response=response, retrieved_contexts=[source])
    )
    assert ragas.value == 1.0 and unsupported_quotes(response, [source])

"""Juez simulado de la familia RAG a partir de la capa de hechos (D-083)."""

import asyncio

import pytest

from evals4all import data
from evals4all.judge.rag import PRECISION_EXCEPTIONS, RagJudge, _chunk_id
from evals4all.judge.simulated import MissingFixture

JUDGE = RagJudge.from_fixtures()


def average_precision(verdicts):
    """La fórmula de Ragas: media de Precision@k en las posiciones útiles."""
    useful = total = 0
    for position, verdict in enumerate(verdicts, start=1):
        useful += verdict
        total += useful / position if verdict else 0
    return total / useful if useful else 0.0


def test_exceptions_change_the_rule():
    for (case, chunk_id), (verdict, reason) in PRECISION_EXCEPTIONS.items():
        assert chunk_id in data.corpus(), chunk_id
        statements = JUDGE.facts.reference[case] if "." not in case else JUDGE.facts.answers[case]
        by_rule = int(any(chunk_id in s.chunks for s in statements))
        assert verdict != by_rule, (case, chunk_id)
        assert reason


def test_verdicts_follow_the_facts():
    assert JUDGE.precision_verdict("q13", "folleto_tarifas_2026#1")[0] == 1
    # El folleto de 2025 respalda lo que no cambió: el saldo medio de 3.000 €.
    verdict, reason = JUDGE.precision_verdict("q13", "folleto_tarifas_2025#1")
    assert verdict == 1 and "3.000" in reason
    assert JUDGE.precision_verdict("q13", "cuenta_nomina#3")[0] == 0
    # Sin referencia: la respuesta de v1 sí usó el folleto de 2025.
    assert JUDGE.precision_verdict("q13.v1", "folleto_tarifas_2025#1")[0] == 1
    assert JUDGE.precision_verdict("q23.v1", "prestamo_personal#1")[0] == 1
    assert JUDGE.precision_verdict("q23", "prestamo_personal#1")[0] == 0


def test_ragas_context_precision_with_and_without_reference():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import ContextPrecision, ContextUtilization

    judge = RagJudge.from_fixtures()
    llm = judge.ragas_llm()

    async def scores(ref):
        qid, version = ref.split(".")
        question, context = data.question(qid), data.context(qid, version)
        with_reference = await ContextPrecision(llm=llm).ascore(
            user_input=question.question, reference=question.reference, retrieved_contexts=context
        )
        without = await ContextUtilization(llm=llm).ascore(
            user_input=question.question, response=data.answer(ref), retrieved_contexts=context
        )
        return with_reference.value, without.value

    for ref in ("q13.v1", "q23.v1", "q02.v1"):
        qid, version = ref.split(".")
        retrieved = data.run(qid, version).retrieved
        expected = (
            average_precision([judge.precision_verdict(qid, c)[0] for c in retrieved]),
            average_precision([judge.precision_verdict(ref, c)[0] for c in retrieved]),
        )
        assert asyncio.run(scores(ref)) == pytest.approx(expected, abs=1e-6), ref
    # q23.v1 copia un fragmento del préstamo: lo usó, pero no hacía falta.
    assert asyncio.run(scores("q23.v1")) == pytest.approx((0, 1), abs=1e-6)
    assert len(judge.calls) == 4 * 2 * 5  # cuatro ejecuciones, dos métricas, cinco fragmentos


def test_unknown_cases_are_reported():
    with pytest.raises(MissingFixture, match="data.context"):
        _chunk_id("un fragmento que no está en el corpus")
    with pytest.raises(MissingFixture, match="referencia de q01"):
        JUDGE._precision_case(data.question("q01").question, "otra respuesta")

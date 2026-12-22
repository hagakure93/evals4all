"""Juez simulado de la familia RAG a partir de la capa de hechos (D-083)."""

import asyncio

import pytest

from evals4all import data
from evals4all.judge.rag import (
    FAITHFULNESS_EXCEPTIONS,
    PRECISION_EXCEPTIONS,
    RECALL_EXCEPTIONS,
    RELEVANCY_VERDICTS,
    RagJudge,
    _chunk_id,
)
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


def test_recall_exceptions_change_the_rule():
    for (qid, i), (attributed, reason) in RECALL_EXCEPTIONS.items():
        statement = JUDGE.facts.reference[qid][i]
        for version in ("v1", "v2"):
            retrieved = data.run(qid, version).retrieved
            if statement.supported_by(retrieved) != bool(attributed):
                break
        else:
            pytest.fail(f"{qid}[{i}]: la excepción no cambia nada")
        assert reason


def test_recall_follows_the_facts():
    attributed = [c["attributed"] for c in JUDGE.recall_classifications("q17", "v1")]
    assert attributed == [1, 1, 0, 0]  # falta la tabla de intereses
    assert all(c["attributed"] for c in JUDGE.recall_classifications("q13", "v1"))


def test_ragas_context_recall():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import ContextRecall

    judge = RagJudge.from_fixtures()
    metric = ContextRecall(llm=judge.ragas_llm())

    async def score(qid, version):
        question = data.question(qid)
        result = await metric.ascore(
            user_input=question.question,
            retrieved_contexts=data.context(qid, version),
            reference=question.reference,
        )
        return result.value

    assert asyncio.run(score("q17", "v1")) == 0.5
    assert asyncio.run(score("q13", "v1")) == 1.0
    assert [c.ref for c in judge.calls] == ["q17.v1", "q13.v1"]
    question = data.question("q01")
    with pytest.raises(MissingFixture, match="completo y en orden"):
        judge._recall_case(question.question, "otro contexto", question.reference)


def test_ragas_context_entity_recall():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import ContextEntityRecall

    judge = RagJudge.from_fixtures()
    metric = ContextEntityRecall(llm=judge.ragas_llm())

    async def score(qid, version):
        result = await metric.ascore(
            reference=data.question(qid).reference, retrieved_contexts=data.context(qid, version)
        )
        return result.value

    # «Hipoteca Fija», «2,45 %» y «Mixta» no aparecen así en el contexto: 6 de 9.
    assert asyncio.run(score("q20", "v2")) == pytest.approx(6 / 9)
    # Fuera del ámbito: «Banco Pycoin» y «Asistente Pycoin» están en cualquier fragmento.
    assert asyncio.run(score("q25", "v1")) == pytest.approx(1)
    # q24 y q25 tienen la misma referencia, palabra por palabra: el juez reconoce la primera.
    assert [c.ref for c in judge.calls] == ["q20", "q20.v2", "q24", "q25.v1"]
    with pytest.raises(MissingFixture, match="ni el contexto"):
        judge.extract_entities("un texto cualquiera")


def test_faithfulness_three_verdicts():
    def verdicts(key):
        qid, version = key.split(".")
        return [
            v["deepeval"]
            for v in JUDGE.faithfulness_verdicts(key, data.run(qid, version).retrieved)
        ]

    # Un requisito inventado: el contexto no lo dice (dudosa), pero no lo contradice.
    assert verdicts("q12.v1") == ["yes", "yes", "borderline", "yes", "yes"]
    # El contexto dice lo contrario: 13 meses, no 15 días.
    assert verdicts("q10.v1") == ["no"]
    # Fiel a un fragmento equivocado (folleto de 2025): respaldada aunque sea falsa.
    assert verdicts("q13.v1") == ["yes", "yes"]
    for (key, i), (verdict, reason) in FAITHFULNESS_EXCEPTIONS.items():
        qid, version = key.split(".")
        statement = JUDGE.facts.answers[key][i]
        assert verdict != int(statement.supported_by(data.run(qid, version).retrieved)), key
        assert reason
    assert len(JUDGE.truths(["cuenta_nomina#3"])) == len(set(JUDGE.truths(["cuenta_nomina#3"])))


def test_ragas_and_deepeval_faithfulness():
    pytest.importorskip("ragas")
    pytest.importorskip("deepeval")
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
    from ragas.metrics.collections import Faithfulness

    judge = RagJudge.from_fixtures()
    ragas = Faithfulness(llm=judge.ragas_llm())

    def scores(qid, version):
        question, key = data.question(qid), f"{qid}.{version}"
        context, answer = data.context(qid, version), data.answer(key)
        ragas_score = asyncio.run(
            ragas.ascore(user_input=question.question, response=answer, retrieved_contexts=context)
        ).value
        case = LLMTestCase(input=question.question, actual_output=answer, retrieval_context=context)
        out = [ragas_score]
        for penalize in (False, True):
            metric = FaithfulnessMetric(
                model=judge.deepeval_model(), async_mode=False, penalize_ambiguous_claims=penalize
            )
            metric.measure(case)
            out.append(metric.score)
        return out

    assert scores("q12", "v1") == pytest.approx([0.8, 1.0, 0.8])
    assert scores("q10", "v1") == pytest.approx([0.0, 0.0, 0.0])
    steps = [c.step for c in judge.calls if c.ref == "q12.v1"]
    assert steps[:2] == ["Statements", "Faithfulness"]
    assert {"Truths", "Claims", "Verdicts"} <= set(steps)
    with pytest.raises(MissingFixture, match="ninguna respuesta ni referencia"):
        judge._faithfulness_case("otro contexto", ["una afirmación cualquiera"])


def test_relevancy_verdicts_are_for_statements_that_add_nothing():
    for (key, i), (verdict, reason) in RELEVANCY_VERDICTS.items():
        assert JUDGE.facts.answers[key][i].relation == "sobra", key
        assert verdict in ("no", "borderline") and reason
    assert [v["verdict"] for v in JUDGE.relevancy_verdicts("q25.v1")] == ["yes", "yes"]


def test_deepeval_answer_relevancy():
    pytest.importorskip("deepeval")
    from deepeval.metrics import AnswerRelevancyMetric
    from deepeval.test_case import LLMTestCase

    judge = RagJudge.from_fixtures()
    metric = AnswerRelevancyMetric(model=judge.deepeval_model(), async_mode=False)

    def score(ref):
        qid = ref.split(".")[0]
        metric.measure(
            LLMTestCase(input=data.question(qid).question, actual_output=data.answer(ref))
        )
        return metric.score

    assert score("q28.v2") == 0  # habla de bloquear la tarjeta, no del reembolso
    assert score("q21.v2") == 1  # dos afirmaciones dudosas: cuentan como relevantes
    assert score("q05.v2") == 1  # una abstención viene a cuento de la pregunta
    assert [c.step for c in judge.calls[:3]] == [
        "Statements",
        "Verdicts",
        "AnswerRelevancyScoreReason",
    ]


def test_reference_verdicts():
    assert [v["verdict"] for v in JUDGE.reference_verdicts("q13.v1")] == [0, 1]
    assert all(v["verdict"] == 1 for v in JUDGE.reference_verdicts("q13"))


def test_ragas_noise_sensitivity():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import NoiseSensitivity

    judge = RagJudge.from_fixtures()

    def score(ref, mode):
        qid, version = ref.split(".")
        question = data.question(qid)
        metric = NoiseSensitivity(llm=judge.ragas_llm(), mode=mode)
        result = metric.ascore(
            user_input=question.question,
            response=data.answer(ref),
            reference=question.reference,
            retrieved_contexts=data.context(qid, version),
        )
        return asyncio.run(result).value

    # Copia la tarifa del folleto de 2025, que cuenta como relevante.
    assert score("q13.v1", "relevant") == pytest.approx(0.5)
    # Copia el plazo del préstamo personal: ruido irrelevante.
    assert score("q23.v1", "irrelevant") == pytest.approx(1)
    assert score("q23.v1", "relevant") == 0
    assert any(c.ref == "q13.v1:referencia" for c in judge.calls)


def test_coverage_verdicts():
    # q20.v1 dice la Hipoteca Fija y no explica la Mixta.
    assert [v["verdict"] for v in JUDGE.coverage_verdicts("q20.v1")] == [1, 1, 0, 0, 0]
    assert all(v["verdict"] == 1 for v in JUDGE.coverage_verdicts("q20.v2"))


def test_ragas_factual_correctness():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import FactualCorrectness

    judge = RagJudge.from_fixtures()

    def score(ref, mode="f1"):
        metric = FactualCorrectness(llm=judge.ragas_llm(), mode=mode)
        reference = data.question(ref.split(".")[0]).reference
        return asyncio.run(metric.ascore(response=data.answer(ref), reference=reference)).value

    assert score("q20.v1") == pytest.approx(0.57)
    assert score("q20.v1", "precision") == pytest.approx(1)
    assert score("q12.v1") == pytest.approx(0.89)
    # q24 y q25 tienen la misma referencia: el juez la parte igual y compara por orden.
    assert score("q25.v2") == pytest.approx(1)


def test_ragas_answer_correctness():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import AnswerCorrectness

    judge = RagJudge.from_fixtures()
    # Sin la parte de similitud: solo la F1 del reparto en TP, FP y FN.
    metric = AnswerCorrectness(llm=judge.ragas_llm(), weights=[1.0, 0.0])

    def score(ref):
        question = data.question(ref.split(".")[0])
        result = metric.ascore(
            user_input=question.question, response=data.answer(ref), reference=question.reference
        )
        return asyncio.run(result).value

    assert score("q13.v1") == pytest.approx(0.5)
    assert score("q20.v2") == pytest.approx(1)
    classification = judge.correctness_classification("q20.v1")
    assert [len(classification[k]) for k in ("TP", "FP", "FN")] == [2, 0, 3]

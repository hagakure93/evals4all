"""Juez simulado: fixtures, búsqueda del caso y funcionamiento con Ragas y DeepEval reales."""

import asyncio
import json

import pytest

from evals4all import data
from evals4all.judge import (
    FixtureError,
    MissingFixture,
    SimulatedJudge,
    UnknownStep,
    load_fixtures,
    parse_fixtures,
)


def claim(text, supported=True, reason="motivo"):
    return {"texto": text, "respaldada": supported, "motivo": reason}


def entry(*claims, **extra):
    return {"afirmaciones": list(claims), "explicacion": "explicación", **extra}


@pytest.fixture
def judge():
    """Dos casos de la misma pregunta (mismo contexto) y uno de otra."""
    raw = {
        "q12.hallucinated": entry(
            claim("Hay que domiciliar una nómina.", False),
            claim("Se abre desde la app."),
            verdades=["Hay que ser mayor de edad."],
        ),
        "q12.good": entry(claim("Hay que ser mayor de edad."), verdades=["Otra verdad."]),
        "q13.wrong_number": entry(claim("Cuesta 3,00 € al mes.")),
    }
    return SimulatedJudge(parse_fixtures(raw))


# ─── Fixtures ──────────────────────────────────────────────────────────────


def test_repository_fixtures_are_valid():
    for path in sorted((data.data_dir() / "judge_fixtures").glob("*.yaml")):
        other_formats = ("veredictos", "criterios", "geval", "pares", "sesgos", "triada")
        if path.stem in (*other_formats, "rag_hechos", "rag_entidades"):
            continue  # otros formatos (D-078 a D-083): tienen sus propios tests
        assert load_fixtures(path.stem), path.name


def test_fixture_resolves_answer_and_context():
    fx = load_fixtures("faithfulness")["q12.hallucinated"]
    assert fx.answer == data.answer("q12.hallucinated")
    assert fx.context == data.context("q12", "v1")
    assert fx.score == 0.75


def test_run_reference_uses_its_own_context():
    fx = parse_fixtures({"q02.v2": entry(claim("x"))})["q02.v2"]
    assert fx.context == data.context("q02", "v2")
    assert fx.answer == data.run("q02", "v2").answer


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"q99.good": entry(claim("x"))}, "no existe en el dataset"),
        ({"q12.good": {"explicacion": "x"}}, "lista no vacía"),
        ({"q12.good": entry({"texto": "x", "respaldada": True})}, "texto, respaldada y motivo"),
        ({"q12.good": entry(claim("x", "sí"))}, "true o false"),
        ({"q12.good": {"afirmaciones": [claim("x")]}}, "falta 'explicacion'"),
        ({"q12.good": entry(claim("x"), contexto="v3")}, "'contexto' debe ser"),
        ({"q12.v1": entry(claim("x"), contexto="v2")}, "no puede ser v2"),
        ({"q12.good": entry(claim("x"), veredictos=[])}, "campo desconocido 'veredictos'"),
    ],
)
def test_invalid_fixtures(raw, message):
    with pytest.raises(FixtureError, match=message):
        parse_fixtures(raw)


def test_missing_fixture_file():
    with pytest.raises(FileNotFoundError, match="faithfulness"):
        load_fixtures("no_existe")


# ─── Cómo encuentra el caso ────────────────────────────────────────────────


def test_find_by_answer(judge):
    prompt = f"Evalúa esto: {data.answer('q13.wrong_number')}"
    assert judge.find(prompt).ref == "q13.wrong_number"


def test_find_answer_escaped_in_json(judge):
    """Los frameworks suelen meter el caso en un JSON, con comillas y acentos escapados."""
    prompt = json.dumps({"response": data.answer("q12.hallucinated")}, ensure_ascii=True)
    assert judge.find(prompt).ref == "q12.hallucinated"


def test_find_by_most_claims(judge):
    """Una afirmación de q12.good aparece como verdad de q12.hallucinated: gana quien tenga más."""
    prompt = (
        "Afirmaciones: Hay que domiciliar una nómina. Se abre desde la app. "
        "Verdades: Hay que ser mayor de edad."
    )
    assert judge.find(prompt).ref == "q12.hallucinated"


def test_find_by_context_prefers_current_case(judge):
    context = "\n".join(data.context("q12", "v1"))
    judge.find(data.answer("q12.good"))  # se está evaluando q12.good
    assert judge.find(context).ref == "q12.good"


def test_find_by_claims_tie(judge):
    with pytest.raises(MissingFixture, match="por sus afirmaciones"):
        judge.find("Hay que domiciliar una nómina. Hay que ser mayor de edad.")


def test_find_by_context_ambiguous(judge):
    """Dos casos con el mismo contexto y verdades distintas: el juez no adivina."""
    with pytest.raises(MissingFixture, match="varios casos"):
        judge.find("\n".join(data.context("q12", "v1")))


def test_find_falls_back_to_last_case(judge):
    judge.find(data.answer("q13.wrong_number"))
    assert judge.find("Puntuación: 1.0. Explica por qué.").ref == "q13.wrong_number"


def test_find_without_any_match(judge):
    with pytest.raises(MissingFixture, match="Ningún fixture"):
        judge.find("un prompt cualquiera")


def test_unknown_step(judge):
    with pytest.raises(UnknownStep, match="adapters.py"):
        judge._answer("deepeval", "PasoInventado", "x", search_in="x")


def test_needs_fixtures():
    with pytest.raises(ValueError):
        SimulatedJudge({})


# ─── Con los frameworks reales (extra «llm») ───────────────────────────────

CASES = ["q12.hallucinated", "q13.wrong_number"]


def inputs(ref):
    qid = ref.split(".")[0]
    return data.question(qid).question, data.answer(ref), data.context(qid, "v1")


def test_ragas_faithfulness():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import Faithfulness

    judge = SimulatedJudge.from_fixtures("faithfulness")
    metric = Faithfulness(llm=judge.ragas_llm())

    async def score_all():
        out = {}
        for ref in CASES:
            question, answer, context = inputs(ref)
            result = await metric.ascore(
                user_input=question, response=answer, retrieved_contexts=context
            )
            out[ref] = result.value
        return out

    scores = asyncio.run(score_all())
    assert scores == {ref: judge.fixtures[ref].score for ref in CASES}
    assert [(c.step, c.ref) for c in judge.calls] == [
        (step, ref) for ref in CASES for step in ("StatementGeneratorOutput", "NLIStatementOutput")
    ]
    assert data.answer("q13.wrong_number") in judge.last_prompt("StatementGeneratorOutput")


@pytest.mark.parametrize("async_mode", [False, True])
def test_deepeval_faithfulness_several_cases_in_a_row(async_mode):
    """Regresión: el contexto de q13 contiene un fragmento de q12, y el paso «Truths»
    solo lleva el contexto. Cada caso tiene que usar su propio fixture."""
    pytest.importorskip("deepeval")
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    judge = SimulatedJudge.from_fixtures("faithfulness")
    for ref in CASES:
        question, answer, context = inputs(ref)
        metric = FaithfulnessMetric(model=judge.deepeval_model(), async_mode=async_mode)
        metric.measure(LLMTestCase(input=question, actual_output=answer, retrieval_context=context))
        assert metric.score == judge.fixtures[ref].score
        assert metric.reason == judge.fixtures[ref].explanation

    steps = ("Truths", "Claims", "Verdicts", "FaithfulnessScoreReason")
    assert [(c.step, c.ref) for c in judge.calls] == [
        (step, ref) for ref in CASES for step in steps
    ]

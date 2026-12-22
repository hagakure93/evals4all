"""Juez simulado de la tríada RAG (D-083).

Si cambias scripts/build_judge_triad.py, regenera:

    uv run python scripts/build_judge_triad.py
"""

import asyncio
import importlib.util

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.simulated import MissingFixture
from evals4all.judge.triad import SECTIONS, TriadJudge, load_triad, parse_triad

TRIAD = load_triad()
REFS = [f"{q.id}.{v}" for q in data.golden() for v in ("v1", "v2")]


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_triad.py"
    spec = importlib.util.spec_from_file_location("build_judge_triad", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/triada.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_triad.py"


@pytest.mark.parametrize("section", SECTIONS)
def test_every_run_is_judged(section):
    assert sorted(TRIAD[section]) == sorted(REFS)


def test_same_input_same_judgment():
    """Respuestas idénticas: misma pregunta generada; con el mismo contexto, misma nota."""
    for a in REFS:
        for b in REFS:
            if a < b and data.answer(a) == data.answer(b):
                assert TRIAD["relevancia_respuesta"][a] == TRIAD["relevancia_respuesta"][b]
                if data.context(*a.split(".")) == data.context(*b.split(".")):
                    assert TRIAD["fundamentacion"][a] == TRIAD["fundamentacion"][b]


def test_judges_disagree_only_in_a_few_cases():
    for section in ("relevancia_contexto", "fundamentacion"):
        disagree = [ref for ref, (j1, j2) in TRIAD[section].items() if j1 != j2]
        assert 0 < len(disagree) <= 10, section


def test_answers_copied_from_the_wrong_document_are_grounded():
    """Fieles al contexto, pero falsas: la fundamentación no ve la corrección."""
    for ref in ("q13.v1", "q19.v1", "q23.v1", "q03.v1", "q26.v1"):
        assert TRIAD["fundamentacion"][ref] == (2, 2), ref


def test_honest_abstentions_are_evasive():
    for ref in REFS:
        run = data.run(*ref.split("."))
        if run.action == "dont_know":
            assert TRIAD["relevancia_respuesta"][ref].evasive == 1, ref


class FakeEmbeddings:
    """Embeddings deterministas para no descargar un modelo en los tests."""

    @staticmethod
    def make():
        from ragas.embeddings.base import BaseRagasEmbedding

        class Fake(BaseRagasEmbedding):
            def embed_text(self, text, **kwargs):
                return [1.0, float(len(text) % 7)]

            async def aembed_text(self, text, **kwargs):
                return self.embed_text(text)

        return Fake()


def test_ragas_scores_are_the_average_of_both_judges():
    pytest.importorskip("ragas")
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextRelevance,
        ResponseGroundedness,
    )

    judge = TriadJudge.from_fixtures()
    llm = judge.ragas_llm()

    async def scores(ref):
        qid, version = ref.split(".")
        question, context = data.question(qid).question, data.context(qid, version)
        answer = data.answer(ref)
        relevance = await ContextRelevance(llm=llm).ascore(
            user_input=question, retrieved_contexts=context
        )
        grounded = await ResponseGroundedness(llm=llm).ascore(
            response=answer, retrieved_contexts=context
        )
        answer_relevancy = await AnswerRelevancy(llm=llm, embeddings=FakeEmbeddings.make()).ascore(
            user_input=question, response=answer
        )
        return relevance.value, grounded.value, answer_relevancy.value

    for ref in ("q06.v1", "q05.v2", "q13.v1"):
        relevance, grounded, answer_relevancy = asyncio.run(scores(ref))
        assert relevance == sum(TRIAD["relevancia_contexto"][ref]) / 4
        assert grounded == sum(TRIAD["fundamentacion"][ref]) / 4
        if TRIAD["relevancia_respuesta"][ref].evasive:
            assert answer_relevancy == 0
    steps = [c.step for c in judge.calls if c.ref.startswith("q13.v1")]
    assert steps.count("AnswerRelevancy") == 3  # strictness=3: tres preguntas


def test_unknown_context_is_reported():
    judge = TriadJudge.from_fixtures()
    question = data.question("q01").question
    with pytest.raises(MissingFixture, match="completos y en orden"):
        judge._find(question=question, context="otro contexto")


def test_parse_rejects_bad_entries():
    good = {
        "relevancia_contexto": {"q01.v1": [2, 2]},
        "fundamentacion": {"q01.v1": [2, 1]},
        "relevancia_respuesta": {"q01.v1": {"pregunta": "¿Cómo cambio el PIN?", "evasiva": 0}},
    }
    parse_triad(good)
    with pytest.raises(FixtureError, match="de 0 a 2"):
        parse_triad({**good, "fundamentacion": {"q01.v1": [3, 1]}})
    with pytest.raises(FixtureError, match="evasiva es 0 o 1"):
        parse_triad({**good, "relevancia_respuesta": {"q01.v1": {"pregunta": "x", "evasiva": 2}}})
    with pytest.raises(FixtureError, match="no es una ejecución"):
        parse_triad({**good, "relevancia_contexto": {"q99.v1": [2, 2]}})

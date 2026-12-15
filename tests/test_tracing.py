"""Phoenix registra las llamadas de Ragas al juez simulado (extras «llm» y «tracing»).

Arranca un servidor local en el puerto 6006. En el CI no se instala Phoenix
(pesa mucho) y estos tests se saltan; se ejecutan en local con:

    uv run --extra llm --extra tracing pytest tests/test_tracing.py
"""

import asyncio

import pytest

from evals4all import data

pytest.importorskip("phoenix")
pytest.importorskip("ragas")


@pytest.fixture(scope="module")
def phoenix_session():
    import phoenix as px

    from evals4all import tracing

    session = tracing.launch_phoenix("pruebas")
    yield session
    px.close_app()


def evaluate(judge, ref):
    from ragas.metrics.collections import Faithfulness

    qid = ref.split(".")[0]
    metric = Faithfulness(llm=judge.ragas_llm())
    return asyncio.run(
        metric.ascore(
            user_input=data.question(qid).question,
            response=data.answer(ref),
            retrieved_contexts=data.context(qid, "v1"),
        )
    )


def test_phoenix_records_judge_calls(phoenix_session):
    from evals4all import tracing
    from evals4all.judge import SimulatedJudge

    judge = SimulatedJudge.from_fixtures("faithfulness")
    assert evaluate(judge, "q12.hallucinated").value == 0.75

    df = tracing.spans("pruebas")
    assert len(df) == 2, "una traza por paso: afirmaciones y veredictos"
    outputs = " ".join(str(v) for v in df["attributes.output.value"])
    assert "Para abrir la cuenta hay que domiciliar una nómina." in outputs


def test_relaunch_switches_project(phoenix_session):
    """Repetir la celda (con otro proyecto) no duplica las trazas."""
    from evals4all import tracing
    from evals4all.judge import SimulatedJudge

    tracing.launch_phoenix("pruebas-2")
    evaluate(SimulatedJudge.from_fixtures("faithfulness"), "q13.wrong_number")
    assert len(tracing.spans("pruebas-2")) == 2

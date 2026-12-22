"""Juez simulado para G-Eval (D-080).

Si cambias scripts/build_judge_geval.py, regenera:

    uv run python scripts/build_judge_geval.py
"""

import importlib.util

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.criteria import load_criteria
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.geval import GEvalJudge, load_geval, parse_geval
from evals4all.judge.simulated import MissingFixture

CRITERION, JUDGMENTS = load_geval()


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_geval.py"
    spec = importlib.util.spec_from_file_location("build_judge_geval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/geval.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_geval.py"


def test_same_judge_as_the_pycoin_rubric():
    """La nota y el motivo son los de la rúbrica de Pycoin de criterios.yaml."""
    expected = {f"{q.id}.{v}" for q in data.golden() for v in data.VERSIONS}
    assert set(JUDGMENTS) == expected
    _, criteria = load_criteria()
    for ref, judgment in JUDGMENTS.items():
        pycoin = criteria[ref]["rubrica_pycoin"]
        assert (judgment.score, judgment.reason) == (pycoin.value, pycoin.reason)


def test_same_input_same_judgment():
    for q in data.golden():
        if data.run(q.id, "v1").answer == data.run(q.id, "v2").answer:
            assert JUDGMENTS[f"{q.id}.v1"] == JUDGMENTS[f"{q.id}.v2"]


def test_weighting_breaks_ties():
    """La nota ponderada distingue respuestas que tienen la misma nota entera."""
    scores = {j.score for j in JUDGMENTS.values()}
    weighted = {round(j.weighted, 4) for j in JUDGMENTS.values()}
    assert len(weighted) > len(scores)
    # La incompleta dudosa (q27.v2) queda por debajo de 4; las cifras cercanas, por encima de 2.
    assert JUDGMENTS["q27.v2"].weighted < 4
    assert JUDGMENTS["q13.v1"].weighted > 2


CASES = ["q02.v1", "q02.v2", "q20.v1", "q27.v2", "q13.v1"]


def metric(judge, **options):
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    return GEval(
        name="Correcta",
        criteria=judge.criterion,
        rubric=judge.deepeval_rubric(),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge.deepeval_model(),
        **options,
    )


def make_case(ref):
    from deepeval.test_case import LLMTestCase

    question = data.question(ref[:3])
    return LLMTestCase(
        input=question.question,
        actual_output=data.run(*ref.split(".")).answer,
        expected_output=question.reference,
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_deepeval_weights_with_the_simulated_probabilities(async_mode):
    pytest.importorskip("deepeval")
    judge = GEvalJudge.from_fixtures()
    geval = metric(judge, async_mode=async_mode)
    for ref in CASES:
        geval.measure(make_case(ref))
        # DeepEval pasa la nota de 1-5 a 0-1: (nota - 1) / 4.
        assert geval.score == pytest.approx((JUDGMENTS[ref].weighted - 1) / 4), ref
        assert geval.reason == JUDGMENTS[ref].reason
    # Los pasos se piden una vez; después, una nota por respuesta.
    assert [c.step for c in judge.calls] == ["Steps"] + ["logprobs"] * len(CASES)
    assert [c.ref for c in judge.calls[1:]] == CASES


def test_fixed_steps_skip_the_steps_call():
    pytest.importorskip("deepeval")
    judge = GEvalJudge.from_fixtures()
    geval = metric(judge, evaluation_steps=judge.steps, async_mode=False)
    geval.measure(make_case("q14.v1"))
    assert [c.step for c in judge.calls] == ["logprobs"]


def test_unknown_prompts_are_explained():
    judge = GEvalJudge.from_fixtures()
    with pytest.raises(MissingFixture, match="solo conoce el criterio"):
        judge._steps("Evaluation Criteria:\n¿Es amable?")
    with pytest.raises(MissingFixture, match="no lleva los pasos"):
        judge._judgment("Evaluation Steps:\n1. Mira si es amable.", "ReasonScore")


def test_parse_rejects_bad_entries():
    criterion = {"texto": "x", "pasos": ["a"], "rubrica": dict.fromkeys(range(1, 6), "n")}
    good = {"nota": 4, "motivo": "Bien.", "probabilidades": {4: 0.6, 3: 0.4}}
    parse_geval({"criterio": criterion, "juicios": {"q01.v1": good}})
    with pytest.raises(FixtureError, match="la más probable"):
        parse_geval({"criterio": criterion, "juicios": {"q01.v1": {**good, "nota": 3}}})
    with pytest.raises(FixtureError, match="sumar 1"):
        bad = {**good, "probabilidades": {4: 0.6, 3: 0.3}}
        parse_geval({"criterio": criterion, "juicios": {"q01.v1": bad}})
    with pytest.raises(FixtureError, match="exactamente 'criterio' y 'juicios'"):
        parse_geval({"criterio": criterion})

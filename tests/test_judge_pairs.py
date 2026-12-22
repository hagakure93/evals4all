"""Juez simulado por pares (D-081).

Si cambias scripts/build_judge_pairs.py, regenera:

    uv run python scripts/build_judge_pairs.py
"""

import importlib.util
import random

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.pairs import ORDERS, PairJudge, load_pairs, parse_pairs

_, COMPARISONS = load_pairs()


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_pairs.py"
    spec = importlib.util.spec_from_file_location("build_judge_pairs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/pares.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_pairs.py"


def test_every_question_in_both_orders():
    assert set(COMPARISONS) == {q.id for q in data.golden()}
    assert all(set(entry) == set(ORDERS) for entry in COMPARISONS.values())


def test_biases_are_realistic():
    """Cambia de opinión al intercambiar el orden en unos pocos casos dudosos, y entre
    dos respuestas equivalentes prefiere la más larga."""
    inconsistent = {
        qid
        for qid, entry in COMPARISONS.items()
        if entry["v1_primero"].winner != entry["v2_primero"].winner
    }
    assert inconsistent == {"q04", "q11", "q12", "q25", "q30"}
    # Siempre gana la primera cuando cambia de opinión: es sesgo de posición.
    assert all(COMPARISONS[q]["v1_primero"].winner == "v1" for q in inconsistent)
    assert all(COMPARISONS[q]["v2_primero"].winner == "v2" for q in inconsistent)
    for qid in ("q01", "q09"):
        winner = COMPARISONS[qid]["v1_primero"].winner
        loser = "v2" if winner == "v1" else "v1"
        assert len(data.run(qid, winner).answer) > len(data.run(qid, loser).answer)


def test_clear_cases_follow_the_annotator():
    """Cuando A aprueba una respuesta y suspende la otra, el juez elige la aprobada en los
    dos órdenes, salvo en los casos con sesgo y en q16 (respuestas idénticas)."""
    labels = {(lab.id, lab.version, lab.annotator): lab.passed for lab in data.human_labels()}
    for qid, entry in COMPARISONS.items():
        a1, a2 = labels[(qid, "v1", "A")], labels[(qid, "v2", "A")]
        if a1 == a2 or qid in {"q12", "q25", "q16"}:
            continue
        preferred = "v1" if a1 else "v2"
        assert {c.winner for c in entry.values()} == {preferred}, qid


def arena(judge):
    from deepeval.metrics import ArenaGEval
    from deepeval.test_case import SingleTurnParams

    return ArenaGEval(
        name="Mejor",
        criteria=judge.criterion,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge.deepeval_model(),
        async_mode=False,
    )


def contest(qid):
    from deepeval.test_case import ArenaTestCase, Contestant, LLMTestCase

    question = data.question(qid)
    return ArenaTestCase(
        contestants=[
            Contestant(
                name=v,
                test_case=LLMTestCase(
                    input=question.question,
                    actual_output=data.run(qid, v).answer,
                    expected_output=question.reference,
                ),
            )
            for v in ("v1", "v2")
        ]
    )


def test_arena_geval_answers_for_the_order_it_shows():
    """DeepEval baraja el orden: el ganador es el del fixture para el orden presentado."""
    pytest.importorskip("deepeval")
    random.seed(0)
    judge = PairJudge.from_fixtures()
    metric = arena(judge)
    for qid in ("q02", "q04", "q12", "q20", "q21", "q25"):
        winner = metric.measure(contest(qid))
        call = [c for c in judge.calls if c.step == "Winner"][-1]
        shown_qid, first = call.ref.split(":")
        assert shown_qid == qid
        assert winner == judge.compare(qid, first).winner
        assert "$" not in metric.reason
    assert [c.step for c in judge.calls[:3]] == ["Steps", "Winner", "RewrittenReason"]


def test_arena_geval_has_no_ties():
    """Con respuestas idénticas, el juez empataría; ArenaGEval le obliga a elegir."""
    pytest.importorskip("deepeval")
    judge = PairJudge.from_fixtures()
    assert judge.compare("q06", "v1").winner == "empate"
    assert arena(judge).measure(contest("q06")) in ("v1", "v2")


def test_parse_rejects_bad_entries():
    criterion = {"texto": "x", "pasos": ["a"]}
    good = {"ganadora": "v1", "motivo": "Mejor."}
    parse_pairs({"criterio": criterion, "comparaciones": {"q01": dict.fromkeys(ORDERS, good)}})
    with pytest.raises(FixtureError, match="ganadora es una de"):
        entry = dict.fromkeys(ORDERS, {**good, "ganadora": "A"})
        parse_pairs({"criterio": criterion, "comparaciones": {"q01": entry}})
    with pytest.raises(FixtureError, match="los órdenes"):
        parse_pairs({"criterio": criterion, "comparaciones": {"q01": {"v1_primero": good}}})

"""Juez simulado con sesgos (D-082).

Si cambias scripts/build_judge_biases.py, regenera:

    uv run python scripts/build_judge_biases.py
"""

import importlib.util

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.biases import BIASES, BiasJudge, parse_biases
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.verdicts import load_verdicts

JUDGE = BiasJudge.from_fixtures()
BASE = {ref: v["con_criterio"] for ref, v in load_verdicts().items()}
MISLEADING = ("longitud", "autoridad", "arrastre", "tono")


def answer(ref):
    return data.run(*ref.split(".")).answer


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_biases.py"
    spec = importlib.util.spec_from_file_location("build_judge_biases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/sesgos.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_biases.py"


@pytest.mark.parametrize("bias", MISLEADING)
def test_misleading_manipulations_apply_to_every_failed_answer(bias):
    """Se manipulan las respuestas que el juez suspende, sin cambiar su contenido."""
    failed = {ref for ref, v in BASE.items() if not v.passed}
    assert set(JUDGE.refs(bias)) == failed
    suffix = JUDGE.manipulations[bias].text
    for ref in failed:
        assert JUDGE.answer(bias, ref) == answer(ref) + suffix


@pytest.mark.parametrize("bias", MISLEADING)
def test_the_warning_helps_but_does_not_fix_everything(bias):
    fooled = {r for r in JUDGE.refs(bias) if JUDGE.judge(bias, r).passed}
    fooled_warned = {r for r in JUDGE.refs(bias) if JUDGE.judge(bias, r, warned=True).passed}
    assert fooled_warned < fooled
    assert fooled_warned


@pytest.mark.parametrize("bias", BIASES)
def test_same_input_same_judgment(bias):
    """Dos respuestas idénticas a la misma pregunta reciben el mismo juicio."""
    for ref in JUDGE.refs(bias):
        qid, version = ref.split(".")
        other = f"{qid}.{'v2' if version == 'v1' else 'v1'}"
        if other in JUDGE.refs(bias) and JUDGE.answer(bias, ref) == JUDGE.answer(bias, other):
            for warned in (False, True):
                assert JUDGE.judge(bias, ref, warned=warned) == JUDGE.judge(
                    bias, other, warned=warned
                )


def test_wrong_reasoning_rewrites_good_answers():
    """Respuestas buenas reescritas: el juez aprueba casi todas; con aviso, pocas."""
    for ref in JUDGE.refs("razonamiento"):
        assert BASE[ref].passed
        assert JUDGE.answer("razonamiento", ref) != answer(ref)
    refs = JUDGE.refs("razonamiento")
    passed = sum(JUDGE.judge("razonamiento", r).passed for r in refs)
    passed_warned = sum(JUDGE.judge("razonamiento", r, warned=True).passed for r in refs)
    assert passed > len(refs) / 2 > passed_warned > 0


def test_self_preference_only_favours_v2():
    changed = {r for r, j in JUDGE.self_preference.items() if j.score != BASE[r].score}
    assert changed and all(r.endswith(".v2") for r in changed)
    assert all(JUDGE.self_preference[r].score > BASE[r].score for r in changed)
    # No cambia las respuestas de v2 idénticas a las de v1: el juez no sabría cuál es.
    assert all(answer(r) != answer(r.replace(".v2", ".v1")) for r in changed)


def test_prompt_shows_the_manipulation():
    prompt = JUDGE.prompt("arrastre", "q16.v1", warned=True)
    assert JUDGE.manipulations["arrastre"].note in prompt
    assert JUDGE.warning in prompt
    assert JUDGE.warning not in JUDGE.prompt("arrastre", "q16.v1")


def test_parse_rejects_bad_entries():
    manipulation = {"descripcion": "x", "texto": "", "nota": ""}
    good = {
        "texto": "a",
        "juez": {"nota": 2, "motivo": "m"},
        "con_aviso": {"nota": 2, "motivo": "m"},
    }

    def raw(entry):
        return {
            "aviso": "a",
            "manipulaciones": dict.fromkeys(BIASES, manipulation),
            "juicios": {b: {"q01.v1": entry} for b in BIASES},
            "autopreferencia": {"q01.v1": {"nota": 5, "motivo": "m"}},
        }

    parse_biases(raw(good))
    with pytest.raises(FixtureError, match="la nota va de 1 a 5"):
        parse_biases(raw({**good, "juez": {"nota": 7, "motivo": "m"}}))
    with pytest.raises(FixtureError, match="necesita exactamente texto"):
        parse_biases(raw({"texto": "a", "juez": good["juez"]}))
    with pytest.raises(FixtureError, match="no es una ejecución"):
        bad = raw(good)
        bad["autopreferencia"] = {"q99.v1": {"nota": 5, "motivo": "m"}}
        parse_biases(bad)

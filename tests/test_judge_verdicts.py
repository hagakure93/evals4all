"""Veredictos del juez simulado de la familia 06 (D-078).

Si cambias las reglas de scripts/build_judge_verdicts.py, regenera:

    uv run python scripts/build_judge_verdicts.py
"""

import importlib.util

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.verdicts import JUDGES, load_verdicts, parse_verdicts
from evals4all.stats import cohen_kappa

VERDICTS = load_verdicts()
LABELS = {(lab.id, lab.version, lab.annotator): lab.passed for lab in data.human_labels()}


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_verdicts.py"
    spec = importlib.util.spec_from_file_location("build_judge_verdicts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/veredictos.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_verdicts.py"


def test_every_run_has_every_modality():
    expected = {f"{q.id}.{v}" for q in data.golden() for v in data.VERSIONS}
    assert set(VERDICTS) == expected
    assert all(set(entry) == set(JUDGES) for entry in VERDICTS.values())


def test_same_input_same_verdict():
    """Un juez con la misma entrada da la misma salida (D-078)."""
    for q in data.golden():
        v1, v2 = data.run(q.id, "v1"), data.run(q.id, "v2")
        if v1.answer != v2.answer:
            continue
        for modality in ("sin_referencia", "con_referencia", "con_criterio"):
            assert VERDICTS[f"{q.id}.v1"][modality] == VERDICTS[f"{q.id}.v2"][modality]
        if data.context(q.id, "v1") == data.context(q.id, "v2"):
            assert VERDICTS[f"{q.id}.v1"]["con_contexto"] == VERDICTS[f"{q.id}.v2"]["con_contexto"]


def test_errors_are_realistic_not_random():
    """Con referencia, el juez se parece a un anotador; sin ella, no puede comprobar datos."""

    def kappa(modality):
        human = [LABELS[(*ref.split("."), "A")] for ref in VERDICTS]
        judge = [VERDICTS[ref][modality].passed for ref in VERDICTS]
        return cohen_kappa(human, judge)

    assert kappa("con_referencia") > 0.7
    assert kappa("con_contexto") > 0.6
    assert kappa("sin_referencia") < 0.3
    # Con referencia caza las cifras equivocadas; sin ella, casi nunca.
    wrong = [
        f"{q.id}.{v}"
        for q in data.golden()
        for v in data.VERSIONS
        if data.run(q.id, v).answer_variant == "wrong_number"
    ]
    assert not any(VERDICTS[r]["con_referencia"].passed for r in wrong)
    assert sum(VERDICTS[r]["sin_referencia"].passed for r in wrong) >= len(wrong) - 2


def test_criterion_fixes_incomplete_answers_only():
    """«Diseñar un buen juez»: el criterio escrito solo cambia las respuestas incompletas,
    arregla las de desarrollo (q01-q15) y deja dudas en prueba (q16-q30)."""
    changed = {
        ref
        for ref, entry in VERDICTS.items()
        if entry["con_criterio"].passed != entry["con_referencia"].passed
    }
    assert {data.run(*ref.split(".")).answer_variant for ref in changed} == {"incomplete"}

    def disagree(refs):
        return {
            r for r in refs if VERDICTS[r]["con_criterio"].passed != LABELS[(*r.split("."), "A")]
        }

    dev = [r for r in VERDICTS if int(r[1:3]) <= 15]
    test = [r for r in VERDICTS if int(r[1:3]) > 15]
    assert disagree(dev) == set()
    assert disagree(test) == {"q16.v2", "q27.v2"}


def test_parse_rejects_bad_entries():
    good = {"aprueba": True, "nota": 4, "motivo": "Bien."}
    with pytest.raises(FixtureError, match="jueces"):
        parse_verdicts({"q01.v1": {"sin_referencia": good}})
    entry = dict.fromkeys(JUDGES, good) | {"con_contexto": {**good, "nota": 2}}
    with pytest.raises(FixtureError, match="nota 3 o más"):
        parse_verdicts({"q01.v1": entry})
    with pytest.raises(FixtureError, match="no es una ejecución"):
        parse_verdicts({"q99.v1": dict.fromkeys(JUDGES, good)})

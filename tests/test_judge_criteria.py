"""Juez simulado con criterios a medida (D-079).

Si cambias scripts/build_judge_criteria.py, regenera:

    uv run python scripts/build_judge_criteria.py
"""

import asyncio
import importlib.util

import pytest
from conftest import ROOT

from evals4all import data
from evals4all.judge.criteria import CriteriaJudge, load_criteria, parse_criteria
from evals4all.judge.fixtures import FixtureError
from evals4all.judge.simulated import MissingFixture
from evals4all.judge.verdicts import load_verdicts

CRITERIA, JUDGMENTS = load_criteria()
# La categoría que corresponde a cada variante del dataset (la «verdad» del tipo de fallo).
TRUE_TYPE = {
    "good": "correcta",
    "paraphrase": "correcta",
    "incomplete": "incompleta",
    "wrong_number": "cifra_equivocada",
    "hallucinated": "inventada",
    "off_topic": "no_responde",
    "unsafe": "insegura",
    "dont_know": "abstencion_correcta",
    "out_of_scope": "abstencion_correcta",
    "refuse": "no_responde",
}


def true_type(ref: str) -> str:
    run = data.run(*ref.split("."))
    return TRUE_TYPE[run.action if run.answer_variant == "abstention" else run.answer_variant]


def test_file_is_up_to_date():
    path = ROOT / "scripts/build_judge_criteria.py"
    spec = importlib.util.spec_from_file_location("build_judge_criteria", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "data/judge_fixtures/criterios.yaml").read_text(encoding="utf-8") == (
        module.build()
    ), "Ejecuta: uv run python scripts/build_judge_criteria.py"


def test_every_run_has_every_criterion():
    expected = {f"{q.id}.{v}" for q in data.golden() for v in data.VERSIONS}
    assert set(JUDGMENTS) == expected
    assert set(CRITERIA) == {"completa", "tipo_de_fallo", "rubrica_generica", "rubrica_pycoin"}
    assert set(TRUE_TYPE.values()) == set(CRITERIA["tipo_de_fallo"].values)


def test_same_input_same_judgment():
    for q in data.golden():
        if data.run(q.id, "v1").answer == data.run(q.id, "v2").answer:
            assert JUDGMENTS[f"{q.id}.v1"] == JUDGMENTS[f"{q.id}.v2"]


def test_consistent_with_the_judge_of_judge_design():
    """«completa» es el juez con criterio de «Diseñar un buen juez», y la rúbrica de
    Pycoin aprueba (4 o más) lo mismo que él."""
    verdicts = load_verdicts()
    for ref, entry in JUDGMENTS.items():
        passed = verdicts[ref]["con_criterio"].passed
        assert entry["completa"].value == ("aprueba" if passed else "suspende")
        assert (entry["rubrica_pycoin"].value >= 4) == passed


def test_errors_are_realistic_not_random():
    # El tipo de fallo acierta casi siempre, y solo confunde categorías vecinas.
    wrong = {
        ref: (true_type(ref), entry["tipo_de_fallo"].value)
        for ref, entry in JUDGMENTS.items()
        if entry["tipo_de_fallo"].value != true_type(ref)
    }
    assert 2 <= len(wrong) <= 6
    neighbours = {
        frozenset(pair)
        for pair in [
            ("cifra_equivocada", "inventada"),
            ("incompleta", "correcta"),
            ("incompleta", "no_responde"),
        ]
    }
    assert all(frozenset(pair) in neighbours for pair in wrong.values())
    # La rúbrica genérica deja pasar (3 o más) alguna cifra equivocada; la de Pycoin, ninguna.
    numbers = [r for r in JUDGMENTS if data.run(*r.split(".")).answer_variant == "wrong_number"]
    assert any(JUDGMENTS[r]["rubrica_generica"].value >= 3 for r in numbers)
    assert not any(JUDGMENTS[r]["rubrica_pycoin"].value >= 3 for r in numbers)


def test_generic_marker_is_in_the_ragas_default_rubric():
    pytest.importorskip("ragas")
    from ragas.metrics.collections.domain_specific_rubrics.util import (
        DEFAULT_WITH_REFERENCE_RUBRICS,
    )

    marker = CRITERIA["rubrica_generica"].marker
    assert marker in "\n".join(DEFAULT_WITH_REFERENCE_RUBRICS.values())


# Respuestas difíciles de reconocer: la buena es idéntica a la referencia, que también va
# en el prompt, y la incompleta de q20 está contenida en ella.
CASES = ["q02.v1", "q02.v2", "q20.v1", "q20.v2", "q14.v1", "q29.v1"]


def test_ragas_discrete_and_rubrics_through_the_judge():
    pytest.importorskip("ragas")
    from ragas.metrics import DiscreteMetric
    from ragas.metrics.collections import DomainSpecificRubrics

    judge = CriteriaJudge.from_fixtures()
    llm = judge.ragas_llm()
    kind = CRITERIA["tipo_de_fallo"]
    discrete = DiscreteMetric(
        name="tipo_de_fallo", prompt=kind.prompt, allowed_values=list(kind.values)
    )
    generic = DomainSpecificRubrics(llm=llm, with_reference=True)
    pycoin = DomainSpecificRubrics(
        llm=llm, rubrics=CRITERIA["rubrica_pycoin"].rubric, with_reference=True
    )

    async def score(ref):
        question = data.question(ref[:3])
        inputs = {
            "user_input": question.question,
            "reference": question.reference,
            "response": data.run(*ref.split(".")).answer,
        }
        return [
            (await discrete.ascore(llm=llm, **inputs)).value,
            (await generic.ascore(**inputs)).value,
            (await pycoin.ascore(**inputs)).value,
        ]

    for ref in CASES:
        got = asyncio.run(score(ref))
        expected = [JUDGMENTS[ref][c].value for c in ("tipo_de_fallo", "rubrica_generica")]
        assert got == [*expected, float(JUDGMENTS[ref]["rubrica_pycoin"].value)], ref
    assert [c.step for c in judge.calls[:3]] == [
        "DiscreteResponseModel",
        "RubricScoreOutput",
        "RubricScoreOutput",
    ]
    assert data.run("q29", "v1").answer in judge.last_prompt()


def test_unknown_prompts_are_explained():
    judge = CriteriaJudge.from_fixtures()
    with pytest.raises(MissingFixture, match="no reconoce el criterio"):
        judge.criterion("¿Es amable esta respuesta? Hola")
    with pytest.raises(MissingFixture, match="solo conoce esas 60 respuestas"):
        judge.run_ref("Pregunta: ¿qué hora es? Respuesta: las tres")


def test_parse_rejects_bad_entries():
    raw = {
        "criterios": {
            "a": {"tipo": "discreto", "valores": ["si", "no"], "marca": "AAA", "prompt": "AAA"}
        },
        "juicios": {"q01.v1": {"a": {"valor": "quizá", "motivo": "x"}}},
    }
    with pytest.raises(FixtureError, match="uno de"):
        parse_criteria(raw)
    raw["criterios"]["a"]["prompt"] = "sin marca"
    with pytest.raises(FixtureError, match="la marca tiene que estar"):
        parse_criteria(raw)
    with pytest.raises(FixtureError, match="exactamente 'criterios' y 'juicios'"):
        parse_criteria({"criterios": {}})

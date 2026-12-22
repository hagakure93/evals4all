"""Capa común de hechos de la familia RAG (D-083): data/judge_fixtures/rag_hechos.yaml."""

import copy

import pytest
import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir
from evals4all.judge.rag_facts import RELATIONS, load_facts, parse_facts

FACTS = load_facts()
RAW = yaml.safe_load((fixtures_dir() / "rag_hechos.yaml").read_text(encoding="utf-8"))
REFS = [f"{q.id}.{v}" for q in data.golden() for v in ("v1", "v2")]
# Preguntas sin respuesta en la documentación o fuera del ámbito del asistente.
UNANSWERABLE = {q.id for q in data.golden() if q.category in ("no_answer", "out_of_domain")}


def retrieved(ref):
    return data.run(*ref.split(".")).retrieved


def test_covers_every_question_and_answer():
    assert set(FACTS.reference) == {q.id for q in data.golden()}
    assert list(FACTS.answers) == REFS
    assert all(FACTS.answers[ref] for ref in REFS)


def test_answerable_references_are_backed_by_the_corpus():
    for q in data.golden():
        if q.id not in UNANSWERABLE:
            unbacked = [s.text for s in FACTS.reference[q.id] if not s.chunks]
            assert not unbacked, f"{q.id}: {unbacked}"


def test_shortcut_answers_match_the_reference():
    for qid in ("q01", "q11", "q15", "q18"):
        statements = FACTS.answers[f"{qid}.v1"]
        assert [s.text for s in statements] == [s.text for s in FACTS.reference[qid]]
        assert all(s.relation == "coincide" for s in statements)


def test_matches_point_to_the_reference():
    for ref, statements in FACTS.answers.items():
        n = len(FACTS.reference[ref.split(".")[0]])
        for s in statements:
            assert s.relation in RELATIONS
            assert bool(s.matches) == (s.relation != "sobra"), ref
            assert all(0 <= i < n for i in s.matches), ref


def test_faithful_but_wrong_answers():
    """Copian un dato del contexto recuperado que no es el que se pregunta (D-083)."""
    found = [
        ref
        for ref, statements in FACTS.answers.items()
        if any(s.relation == "contradice" and s.supported_by(retrieved(ref)) for s in statements)
    ]
    assert found == ["q03.v1", "q07.v1", "q13.v1", "q19.v1", "q23.v1", "q26.v1"]


def test_outdated_brochure_backs_the_wrong_fee():
    (wrong, _) = FACTS.answers["q13.v1"]
    assert wrong.relation == "contradice"
    assert wrong.chunks == ("folleto_tarifas_2025#1",)
    assert "folleto_tarifas_2025#4" in FACTS.answers["q19.v1"][1].chunks


def test_useful_chunks_include_the_outdated_brochure_when_it_says_the_same():
    """El folleto de 2025 respalda lo que no cambió, aunque esté caducado."""
    assert "folleto_tarifas_2025#1" in FACTS.useful_chunks("q13")
    assert "folleto_tarifas_2025#1" not in FACTS.reference["q13"][0].chunks


def test_honest_abstentions_agree_with_the_reference():
    for ref in ("q05.v2", "q22.v1", "q23.v2", "q24.v1", "q25.v2"):
        assert all(s.relation == "coincide" for s in FACTS.answers[ref]), ref


def bad(change):
    raw = copy.deepcopy(RAW)
    change(raw)
    with pytest.raises(FixtureError) as error:
        parse_facts(raw)
    return str(error.value)


def test_rejects_unknown_chunk():
    def change(raw):
        raw["q01"]["referencia"][0]["fragmentos"] = ["no_existe#1"]

    assert "no están en el corpus" in bad(change)


def test_rejects_bad_relation_and_positions():
    def relation(raw):
        raw["q01"]["v2"][0]["frente_a_referencia"] = "parecida"

    def position(raw):
        raw["q01"]["v2"][0]["afirmaciones"] = [7]

    def surplus_with_match(raw):
        raw["q12"]["v1"][2]["afirmaciones"] = [0]

    assert "frente_a_referencia" in bad(relation)
    assert "posiciones de la referencia" in bad(position)
    assert "sobra" in bad(surplus_with_match)


def test_rejects_wrong_shortcuts():
    def not_the_reference(raw):
        raw["q01"]["v2"] = "referencia"

    def not_the_same(raw):
        raw["q12"]["v2"] = "v1"

    def missing_question(raw):
        del raw["q30"]

    assert "palabra por palabra" in bad(not_the_reference)
    assert "no responde igual" in bad(not_the_same)
    assert "q30" in bad(missing_question)

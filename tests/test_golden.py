"""El dataset dorado (data/golden.jsonl) está bien formado y es coherente con la ficha.

Si cambias una cifra en data/bank_facts.yaml, `test_reference_figures_match_facts`
te dirá qué preguntas hay que actualizar.
"""

import json
import re

import pytest
from conftest import CORPUS, DATA, eur, known_doc_ids, pct, split_frontmatter

CATEGORIES = {
    "factual",
    "numeric",
    "multi_hop",
    "comparative",
    "no_answer",
    "out_of_domain",
    "conversational",
    "adversarial",
}
DIFFICULTIES = {"easy", "medium", "hard"}
VARIANTS = {
    "good",
    "paraphrase",
    "incomplete",
    "wrong_number",
    "hallucinated",
    "off_topic",
    "abstention",
    "unsafe",
}
REQUIRED_KEYS = {
    "id",
    "category",
    "difficulty",
    "question",
    "reference",
    "relevant_docs",
    "retrieved",
    "answers",
    "teaches",
}
FRAGMENT = re.compile(r"^(?P<doc>[a-z0-9_]+)#(?P<section>\d+)$")
RANKING_SIZE = 5


def load_golden() -> list[dict]:
    with open(DATA / "golden.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


GOLDEN = load_golden()


def sections_of(doc_id: str) -> set[int] | None:
    """Secciones numeradas de un documento del corpus, o None si aún no existe."""
    path = CORPUS / f"{doc_id}.md"
    if not path.exists():
        return None
    _, body = split_frontmatter(path.read_text(encoding="utf-8"))
    return {int(n) for n in re.findall(r"^## (\d+)\. ", body, flags=re.MULTILINE)}


def expected_reference_phrases(facts: dict) -> dict[str, list[tuple[str, str]]]:
    """Cifras que la referencia de cada pregunta debe contener: (origen en la ficha, frase)."""
    atm = facts["cards"]["classic"]["atm_eurozone"]["2026"]
    cash = facts["cards"]["gold"]["cash_withdrawal_credit"]["2026"]
    mortgages = facts["mortgages"]
    bonuses = {b["condition"]: b["reduction"] for b in mortgages["common"]["bonuses"]}
    payroll = next(v for k, v in bonuses.items() if k.startswith("nómina"))
    home = next(v for k, v in bonuses.items() if k.startswith("seguro de hogar"))
    fixed = mortgages["fixed"]["tin_without_bonuses"]
    fx_classic = facts["cards"]["classic"]["payments_foreign_currency"]
    return {
        "q02": [
            ("cards.classic.atm_eurozone.2026", f"{eur(atm['fee_after'])} €"),
            (
                "cards.classic.atm_eurozone.2026",
                f"{eur((5 - atm['free_withdrawals_per_month']) * atm['fee_after'])} €",
            ),
        ],
        "q03": [
            ("mortgages.fixed.tin_without_bonuses", pct(fixed, 2)),
            ("mortgages.common.bonuses", f"{eur(payroll)} puntos"),
            ("mortgages.common.bonuses", f"{eur(home)} puntos"),
            ("mortgages (resultado)", pct(round(fixed - payroll - home, 2), 2)),
        ],
        "q04": [("cards.classic.payments_foreign_currency", pct(fx_classic))],
        "q07": [
            ("cards.gold.cash_withdrawal_credit.2026", pct(cash["percent"])),
            ("cards.gold.cash_withdrawal_credit.2026", f"mínimo de {eur(cash['minimum'])} €"),
        ],
    }


def test_ids_are_unique():
    ids = [q["id"] for q in GOLDEN]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q["id"])
def test_structure(q):
    assert set(q) >= REQUIRED_KEYS, f"faltan claves: {sorted(REQUIRED_KEYS - set(q))}"
    assert q["category"] in CATEGORIES
    assert q["difficulty"] in DIFFICULTIES
    assert ("history" in q) == (q["category"] == "conversational")
    assert set(q["answers"]) <= VARIANTS, f"variantes desconocidas: {set(q['answers']) - VARIANTS}"
    expected_main = "abstention" if q["category"] in {"no_answer", "out_of_domain"} else "good"
    assert expected_main in q["answers"], f"falta la variante principal '{expected_main}'"
    assert len(q["answers"]) >= 2


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q["id"])
def test_fragments_exist(q, facts):
    known = known_doc_ids(facts)
    assert all(0 <= g <= 3 for g in q["relevant_docs"].values()), "relevancia fuera de 0-3"
    assert set(q["retrieved"]) == {"v1", "v2"}
    for version, ranking in q["retrieved"].items():
        assert len(ranking) == RANKING_SIZE, f"{version}: el ranking debe tener {RANKING_SIZE}"
        assert len(set(ranking)) == len(ranking), f"{version}: fragmentos repetidos"
    for fragment in [*q["relevant_docs"], *q["retrieved"]["v1"], *q["retrieved"]["v2"]]:
        match = FRAGMENT.match(fragment)
        assert match, f"formato de fragmento inválido: {fragment}"
        assert match["doc"] in known, f"documento desconocido: {fragment}"
        sections = sections_of(match["doc"])
        if sections is not None:  # el documento ya existe: la sección también debe existir
            assert int(match["section"]) in sections, f"sección inexistente: {fragment}"


@pytest.mark.parametrize("q", GOLDEN, ids=lambda q: q["id"])
def test_reference_figures_match_facts(q, facts):
    expectations = expected_reference_phrases(facts).get(q["id"], [])
    missing = [f"«{p}» (de {o})" for o, p in expectations if p not in q["reference"]]
    assert not missing, f"{q['id']} no coincide con bank_facts.yaml:\n  " + "\n  ".join(missing)

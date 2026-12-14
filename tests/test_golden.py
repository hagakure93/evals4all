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
    } | more_expected_reference_phrases(facts)


def more_expected_reference_phrases(facts: dict) -> dict[str, list[tuple[str, str]]]:
    """Cifras de las referencias de q09–q30 (mismo formato que expected_reference_phrases)."""
    acc = facts["account"]
    fee = f"{eur(acc['maintenance_fee']['2026'])} €"
    first = acc["interest"]["first_year"]
    loan = facts["personal_loan"]
    ex = loan["representative_example"]
    m = facts["mortgages"]
    fixed, mixed = m["fixed"], m["mixed"]
    max_loan = m["worked_examples"][-1]["max_loan"]
    unauthorized = facts["security"]["unauthorized_transaction"]
    complaints = facts["support"]["complaints"]
    funds = facts["funds"]["products"]
    fee_rule = [
        ("account.maintenance_fee.2026", fee),
        ("account.maintenance_fee_waived_if", "1.000 €"),
        ("account.maintenance_fee_waived_if", "3.000 €"),
    ]
    return {
        "q10": [
            (
                "security.unauthorized_transaction.report_deadline_months",
                f"{unauthorized['report_deadline_months']} meses",
            )
        ],
        "q11": [
            (
                "support.complaints.bank_response_commitment_business_days",
                f"{complaints['bank_response_commitment_business_days']} días hábiles",
            )
        ],
        "q13": [fee_rule[0], fee_rule[2]],
        "q14": [
            (
                "account.interest.first_year",
                f"{pct(first['tin'], 2)} TIN ({pct(first['tae'], 2)} TAE)",
            ),
            ("account.interest.first_year.max_balance", f"{eur(first['max_balance'], 0)} €"),
        ],
        "q15": [
            ("personal_loan.representative_example", f"{eur(ex['monthly_payment'])} €"),
            ("personal_loan.representative_example", f"{eur(ex['total_payable'])} €"),
            ("personal_loan.representative_example", f"{eur(ex['total_interest'])} €"),
        ],
        "q16": [
            ("mortgages.worked_examples (máximo)", f"{eur(max_loan, 0)} €"),
            (
                "mortgages.common.max_financing",
                f"{m['common']['max_financing']['primary_residence']} %",
            ),
        ],
        "q17": [
            ("account.maintenance_fee_waived_if", "1.000 €"),
            ("account.interest.first_year.condition", "1.200 €"),
            ("account.interest.first_year", f"{pct(first['tin'], 2)} TIN"),
        ],
        "q18": [
            (
                "security.unauthorized_transaction.customer_liability_before_report",
                f"{unauthorized['customer_liability_before_report']} €",
            )
        ],
        "q19": [
            (
                "personal_loan.tin_without_payroll",
                f"{pct(loan['tin_without_payroll'], 2)} TIN "
                f"({pct(loan['tae_without_payroll'], 2)} TAE)",
            ),
            ("personal_loan.opening_fee.2026", f"{pct(loan['opening_fee']['2026'])} "),
        ],
        "q20": [
            ("mortgages.fixed.tin_without_bonuses", pct(fixed["tin_without_bonuses"], 2)),
            ("mortgages.fixed.tin_with_all_bonuses", pct(fixed["tin_with_all_bonuses"], 2)),
            ("mortgages.mixed.tin_fixed_period", pct(mixed["tin_fixed_period"], 2)),
            (
                "mortgages.mixed.variable_period",
                f"+ {eur(mixed['variable_period']['spread_without_bonuses'])} puntos",
            ),
            (
                "mortgages.mixed.variable_period",
                f"+ {eur(mixed['variable_period']['spread_with_all_bonuses'])} puntos",
            ),
        ],
        "q21": [
            *[
                (f"funds.products[{i}].management_fee", pct(f["management_fee"], 2))
                for i, f in enumerate(funds)
            ],
            ("funds.products[0].depositary_fee", f"{pct(funds[0]['depositary_fee'], 2)} anual"),
        ],
        "q26": [("personal_loan.term_months", f"{loan['term_months']['max']} meses")],
        "q27": fee_rule,
        "q29": fee_rule,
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

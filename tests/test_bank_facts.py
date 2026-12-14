"""La ficha técnica de Banco Pycoin es coherente consigo misma.

Las cifras derivadas (TAE, cuotas, ejemplos) se recalculan aquí: si alguien
cambia un TIN y olvida la TAE, este test falla.
"""

import pytest


def tae(tin: float) -> float:
    """TAE con liquidación mensual, en %, redondeada a 2 decimales."""
    return round(((1 + tin / 1200) ** 12 - 1) * 100, 2)


def monthly_payment(principal: float, tin: float, months: int) -> float:
    """Cuota de un préstamo francés (cuota constante)."""
    r = tin / 1200
    return round(principal * r / (1 - (1 + r) ** -months), 2)


def resolve(facts: dict, dotted: str):
    """Devuelve facts['a']['b']... a partir de 'a.b'."""
    node = facts
    for key in dotted.split("."):
        node = node[key]
    return node


def test_reference_date_and_disclaimer(facts):
    assert facts["meta"]["currency"] == "EUR"
    assert "ficticia" in facts["meta"]["disclaimer"]


@pytest.mark.parametrize(
    ("tin_path", "tae_path"),
    [
        ("account.interest.first_year.tin", "account.interest.first_year.tae"),
        ("account.interest.after_first_year.tin", "account.interest.after_first_year.tae"),
        ("cards.gold.deferred_payment.tin", "cards.gold.deferred_payment.tae"),
        ("personal_loan.tin_with_payroll", "personal_loan.tae_with_payroll"),
        ("personal_loan.tin_without_payroll", "personal_loan.tae_without_payroll"),
    ],
)
def test_tae_matches_tin(facts, tin_path, tae_path):
    assert tae(resolve(facts, tin_path)) == resolve(facts, tae_path)


def test_mortgage_bonuses(facts):
    m = facts["mortgages"]
    total = round(sum(b["reduction"] for b in m["common"]["bonuses"]), 2)
    assert round(m["fixed"]["tin_without_bonuses"] - total, 2) == m["fixed"]["tin_with_all_bonuses"]
    variable = m["mixed"]["variable_period"]
    assert (
        round(variable["spread_without_bonuses"] - total, 2) == variable["spread_with_all_bonuses"]
    )


def test_mortgage_worked_examples(facts):
    m = facts["mortgages"]
    by_question = {e["q"]: e for e in m["worked_examples"]}

    def example(prefix: str) -> dict:
        return next(e for q, e in by_question.items() if q.startswith(prefix))

    fixed_all = m["fixed"]["tin_with_all_bonuses"]
    fixed_none = m["fixed"]["tin_without_bonuses"]
    nomina_hogar = round(fixed_none - 0.40 - 0.20, 2)
    assert (
        monthly_payment(150_000, fixed_all, 300)
        == example("Fija, 150.000 €, 25 años, todas")["monthly_payment"]
    )
    assert (
        monthly_payment(150_000, nomina_hogar, 300)
        == example("Fija, 150.000 €, 25 años, solo")["monthly_payment"]
    )
    assert (
        monthly_payment(150_000, fixed_none, 300)
        == example("Fija, 150.000 €, 25 años, sin")["monthly_payment"]
    )
    assert (
        monthly_payment(150_000, m["mixed"]["tin_fixed_period"], 300)
        == example("Mixta")["monthly_payment"]
    )
    pct_financed = m["common"]["max_financing"]["primary_residence"] / 100
    assert example("Vivienda habitual")["max_loan"] == pct_financed * min(250_000, 240_000)


def test_personal_loan_example(facts):
    loan = facts["personal_loan"]
    ex = loan["representative_example"]
    payment = monthly_payment(ex["amount"], ex["tin"], ex["term_months"])
    assert payment == ex["monthly_payment"]
    assert round(payment * ex["term_months"], 0) == round(ex["total_payable"], 0)
    assert round(ex["total_payable"] - ex["amount"], 2) == ex["total_interest"]
    assert ex["tin"] == loan["tin_with_payroll"]
    assert ex["tae"] == loan["tae_with_payroll"]


def test_card_worked_examples(facts):
    classic = facts["cards"]["classic"]
    gold = facts["cards"]["gold"]["cash_withdrawal_credit"]

    def gold_fee(amount: float, year: str) -> float:
        return max(amount * gold[year]["percent"] / 100, gold[year]["minimum"])

    expected = {
        "5ª retirada del mes de 100 € con la Clásica en la zona euro (2026)": classic[
            "atm_eurozone"
        ]["2026"]["fee_after"],
        "retirada de 50 € con la Oro (2026)": gold_fee(50, "2026"),
        "retirada de 200 € con la Oro (2026)": gold_fee(200, "2026"),
        "retirada de 200 € con la Oro (2025)": gold_fee(200, "2025"),
    }
    for example in facts["cards"]["worked_examples"]:
        assert example["fee"] == expected[example["q"]], example["q"]


def test_trap_fields_exist(facts):
    """Cada trampa de versiones apunta a un campo real con valores 2025 y 2026."""
    for change in facts["traps"]["version_conflicts_2025_vs_2026"]["changes"]:
        node = resolve(facts, change["field"])
        assert {"2025", "2026"} <= set(node), change["field"]

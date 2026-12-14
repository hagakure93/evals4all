"""Los documentos del corpus son coherentes con la ficha técnica.

Si cambias una cifra en data/bank_facts.yaml, el test
`test_figures_match_facts` te dirá qué documento hay que actualizar.

Para añadir un documento nuevo: créalo en data/corpus/ con la misma cabecera y
añade sus frases esperadas en `expected_phrases` o `more_expected_phrases`.
"""

import re

import pytest
from conftest import corpus_paths, eur, pct, split_frontmatter

DOCS = corpus_paths()
REQUIRED_KEYS = {"id", "title", "valid_from", "disclaimer"}


def known_doc_ids(node) -> set[str]:
    """Todos los ids de documento citados en los campos `docs` de la ficha."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "docs":
                found.update(value)
            else:
                found |= known_doc_ids(value)
    elif isinstance(node, list):
        for item in node:
            found |= known_doc_ids(item)
    return found


def expected_phrases(facts: dict) -> dict[str, list[tuple[str, str]]]:
    """Frases que cada documento debe contener literalmente: (origen en la ficha, frase)."""
    acc = facts["account"]
    classic = facts["cards"]["classic"]
    gold = facts["cards"]["gold"]
    cash26 = gold["cash_withdrawal_credit"]["2026"]
    atm26 = classic["atm_eurozone"]["2026"]
    loan = facts["personal_loan"]
    bank = facts["bank"]
    return more_expected_phrases(facts) | {
        "folleto_tarifas_2026": [
            ("account.maintenance_fee.2026", f"{eur(acc['maintenance_fee']['2026'])} € al mes"),
            ("account.maintenance_fee_waived_if", "1.000 € al mes"),
            ("account.maintenance_fee_waived_if", "3.000 €"),
            (
                "cards.classic.atm_eurozone.2026",
                f"Las {atm26['free_withdrawals_per_month']} primeras de cada mes, gratis",
            ),
            ("cards.classic.atm_eurozone.2026", f"{eur(atm26['fee_after'])} € por retirada"),
            ("cards.classic.atm_outside_eurozone", classic["atm_outside_eurozone"]),
            ("cards.classic.payments_foreign_currency", pct(classic["payments_foreign_currency"])),
            ("cards.classic.replacement_fee.2026", f"{eur(classic['replacement_fee']['2026'])} €"),
            ("cards.gold.annual_fee", f"{eur(gold['annual_fee'])} €"),
            ("cards.gold.annual_fee_waived_if", "6.000 €"),
            (
                "cards.gold.cash_withdrawal_credit.2026",
                f"{pct(cash26['percent'])} del importe, mínimo {eur(cash26['minimum'])} €",
            ),
            (
                "cards.gold.deferred_payment",
                f"{pct(gold['deferred_payment']['tin'], 2)} TIN "
                f"({pct(gold['deferred_payment']['tae'], 2)} TAE)",
            ),
            ("personal_loan.opening_fee.2026", f"| {pct(loan['opening_fee']['2026'])} |"),
        ],
        "app_faq": [
            ("bank.phone_card_block_24h", bank["phone_card_block_24h"]),
            ("bank.phone_support", "+34 900 000 000"),
            ("support.channels.human_chat", "de lunes a viernes de 8:00 a 22:00"),
            ("support.channels.human_chat", "los sábados de 9:00 a 15:00"),
            ("bank.deposit_guarantee", "100.000 € por titular"),
            ("bank.branches", "100 % digital"),
        ],
    }


def more_expected_phrases(facts: dict) -> dict[str, list[tuple[str, str]]]:
    """Frases esperadas del resto de documentos (mismo formato que expected_phrases)."""
    acc = facts["account"]
    first, after = acc["interest"]["first_year"], acc["interest"]["after_first_year"]
    classic, gold = facts["cards"]["classic"], facts["cards"]["gold"]
    atm25 = classic["atm_eurozone"]["2025"]
    cash25, cash26 = gold["cash_withdrawal_credit"]["2025"], gold["cash_withdrawal_credit"]["2026"]
    m = facts["mortgages"]
    common, fixed, mixed = m["common"], m["fixed"], m["mixed"]
    bonuses = [b["reduction"] for b in common["bonuses"]]
    loan = facts["personal_loan"]
    ex = loan["representative_example"]
    funds = facts["funds"]["products"]
    unauthorized = facts["security"]["unauthorized_transaction"]
    support = facts["support"]
    fixed_all_bonuses, *_, mixed_first_years, _ = m["worked_examples"]
    return {
        "folleto_tarifas_2025": [
            ("account.maintenance_fee.2025", f"{eur(acc['maintenance_fee']['2025'])} € al mes"),
            (
                "cards.classic.atm_eurozone.2025",
                f"Las {atm25['free_withdrawals_per_month']} primeras de cada mes, gratis",
            ),
            ("cards.classic.atm_eurozone.2025", f"{eur(atm25['fee_after'])} € por retirada"),
            (
                "cards.gold.cash_withdrawal_credit.2025",
                f"{pct(cash25['percent'])} del importe, mínimo {eur(cash25['minimum'])} €",
            ),
            ("personal_loan.opening_fee.2025", f"| {pct(loan['opening_fee']['2025'])} |"),
            ("cards.classic.atm_outside_eurozone", classic["atm_outside_eurozone"]),
        ],
        "cuenta_nomina": [
            ("account.maintenance_fee.2026", f"{eur(acc['maintenance_fee']['2026'])} € al mes"),
            ("account.maintenance_fee_waived_if", "al menos 1.000 € al mes"),
            ("account.maintenance_fee_waived_if", "al menos 3.000 €"),
            ("account.interest.first_year.condition", "al menos 1.200 € al mes"),
            (
                "account.interest.first_year",
                f"{pct(first['tin'], 2)} TIN ({pct(first['tae'], 2)} TAE)",
            ),
            (
                "account.interest.after_first_year",
                f"{pct(after['tin'], 2)} TIN ({pct(after['tae'], 2)} TAE)",
            ),
            ("account.interest.first_year.max_balance", f"{eur(first['max_balance'], 0)} €"),
        ],
        "tarjetas": [
            (
                "cards.classic.atm_eurozone.2026",
                f"Las {classic['atm_eurozone']['2026']['free_withdrawals_per_month']} primeras",
            ),
            ("cards.classic.payments_foreign_currency", pct(classic["payments_foreign_currency"])),
            ("cards.gold.credit_limit_max", f"{eur(gold['credit_limit_max'], 0)} €"),
            ("cards.gold.annual_fee", f"{eur(gold['annual_fee'])} €"),
            (
                "cards.gold.deferred_payment",
                f"{pct(gold['deferred_payment']['tin'], 2)} TIN "
                f"({pct(gold['deferred_payment']['tae'], 2)} TAE)",
            ),
            (
                "cards.gold.cash_withdrawal_credit.2026",
                f"{pct(cash26['percent'])} del importe, "
                f"con un mínimo de {eur(cash26['minimum'])} €",
            ),
            ("cards.classic.replacement_fee.2026", f"{eur(classic['replacement_fee']['2026'])} €"),
            ("bank.phone_card_block_24h", facts["bank"]["phone_card_block_24h"]),
        ],
        "hipotecas": [
            ("mortgages.common.max_financing", f"{common['max_financing']['primary_residence']} %"),
            ("mortgages.common.max_financing", f"{common['max_financing']['second_residence']} %"),
            ("mortgages.common.max_term_years", f"{common['max_term_years']} años"),
            ("mortgages.common.max_age_at_end", f"{common['max_age_at_end']} años"),
            ("mortgages.common.bonuses", f"{eur(bonuses[0])} puntos"),
            ("mortgages.common.bonuses", f"{eur(bonuses[1])} puntos"),
            ("mortgages.common.bonuses", "al menos 2.000 € al mes"),
            ("mortgages.fixed.tin_without_bonuses", f"{pct(fixed['tin_without_bonuses'], 2)} TIN"),
            (
                "mortgages.fixed.tin_with_all_bonuses",
                f"{pct(fixed['tin_with_all_bonuses'], 2)} TIN",
            ),
            ("mortgages.mixed.tin_fixed_period", f"{pct(mixed['tin_fixed_period'], 2)} TIN fijo"),
            (
                "mortgages.mixed.variable_period",
                f"+ {eur(mixed['variable_period']['spread_without_bonuses'])} puntos",
            ),
            (
                "mortgages.mixed.variable_period",
                f"+ {eur(mixed['variable_period']['spread_with_all_bonuses'])} puntos",
            ),
            (
                "mortgages.worked_examples",
                f"{eur(fixed_all_bonuses['monthly_payment'])} €",
            ),
            (
                "mortgages.worked_examples",
                f"{eur(mixed_first_years['monthly_payment'])} €",
            ),
        ],
        "prestamo_personal": [
            ("personal_loan.amount", f"De {eur(loan['amount']['min'], 0)} €"),
            ("personal_loan.amount", f"a {eur(loan['amount']['max'], 0)} €"),
            ("personal_loan.term_months", f"De {loan['term_months']['min']} a"),
            ("personal_loan.term_months", f"{loan['term_months']['max']} meses"),
            (
                "personal_loan.tin_with_payroll",
                f"{pct(loan['tin_with_payroll'], 2)} TIN ({pct(loan['tae_with_payroll'], 2)} TAE)",
            ),
            (
                "personal_loan.tin_without_payroll",
                f"{pct(loan['tin_without_payroll'], 2)} TIN "
                f"({pct(loan['tae_without_payroll'], 2)} TAE)",
            ),
            ("personal_loan.representative_example", f"{eur(ex['monthly_payment'])} €"),
            ("personal_loan.representative_example", f"{eur(ex['total_interest'])} €"),
            ("personal_loan.representative_example", f"{eur(ex['total_payable'])} €"),
        ],
        "fondos_inversion": [
            ("funds.advice", "sin asesoramiento"),
            ("funds.min_investment", f"desde {facts['funds']['min_investment']} €"),
            *[(f"funds.products[{i}].name", f["name"]) for i, f in enumerate(funds)],
            *[
                (f"funds.products[{i}]", f"| {f['risk_indicator']} | {pct(f['management_fee'], 2)}")
                for i, f in enumerate(funds)
            ],
        ],
        "seguridad_fraude": [
            (
                "security.unauthorized_transaction.report_deadline_months",
                f"{unauthorized['report_deadline_months']} meses",
            ),
            (
                "security.unauthorized_transaction.customer_liability_before_report",
                f"{unauthorized['customer_liability_before_report']} €",
            ),
            ("cards.classic.replacement_fee.2026", f"{eur(classic['replacement_fee']['2026'])} €"),
        ],
        "atencion_reclamaciones": [
            ("bank.support_email", facts["bank"]["support_email"]),
            ("bank.phone_support", "+34 900 000 000"),
            ("bank.phone_card_block_24h", "+34 900 000 001"),
            ("support.channels.human_chat", "Lunes a viernes de 8:00 a 22:00"),
            (
                "support.complaints.bank_response_commitment_business_days",
                f"{support['complaints']['bank_response_commitment_business_days']} días hábiles",
            ),
            ("support.complaints.escalation", "Banco de España"),
        ],
    }


def test_corpus_not_empty():
    assert DOCS, "data/corpus/ no tiene documentos"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_frontmatter(path):
    meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
    missing = REQUIRED_KEYS - set(meta)
    assert not missing, f"faltan claves en la cabecera: {sorted(missing)}"
    assert meta["id"] == path.stem, "el id de la cabecera debe coincidir con el nombre del fichero"
    assert "ficticia" in meta["disclaimer"]
    assert "Documento ficticio" in body, "falta el aviso de ficción visible"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_doc_is_known(path, facts):
    assert path.stem in known_doc_ids(facts), "documento no citado en ningún `docs` de la ficha"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_sections_are_numbered_fragments(path):
    """Las secciones '## N. …' son los fragmentos recuperables (doc#N): numeración 1, 2, 3…"""
    _, body = split_frontmatter(path.read_text(encoding="utf-8"))
    numbers = [int(n) for n in re.findall(r"^## (\d+)\. ", body, flags=re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1)), f"numeración de secciones: {numbers}"
    assert numbers, "el documento no tiene secciones numeradas"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_figures_match_facts(path, facts):
    expectations = expected_phrases(facts).get(path.stem)
    if expectations is None:
        pytest.fail(f"añade las frases esperadas de '{path.stem}' en expected_phrases()")
    text = path.read_text(encoding="utf-8")
    missing = [f"«{phrase}» (de {origin})" for origin, phrase in expectations if phrase not in text]
    assert not missing, f"{path.name} no coincide con bank_facts.yaml:\n  " + "\n  ".join(missing)

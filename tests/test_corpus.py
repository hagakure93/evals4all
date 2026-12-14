"""Los documentos del corpus son coherentes con la ficha técnica.

Si cambias una cifra en data/bank_facts.yaml, el test
`test_figures_match_facts` te dirá qué documento hay que actualizar.

Para añadir un documento nuevo: créalo en data/corpus/ con la misma cabecera y
añade sus frases esperadas en `expected_phrases`.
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
    return {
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

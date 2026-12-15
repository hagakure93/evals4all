"""Fixtures y utilidades compartidas por los tests."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS = DATA / "corpus"


@pytest.fixture(scope="session")
def facts() -> dict:
    """Ficha técnica de Banco Pycoin (fuente única de verdad)."""
    with open(DATA / "bank_facts.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def known_doc_ids(node) -> set[str]:
    """Todos los ids de documento citados en los campos `docs` de la ficha técnica."""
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


def corpus_paths() -> list[Path]:
    """Documentos del corpus presentes en disco."""
    return sorted(CORPUS.glob("*.md"))


def split_frontmatter(text: str) -> tuple[dict, str]:
    """Separa la cabecera YAML (entre líneas '---') del cuerpo del documento."""
    if not text.startswith("---\n"):
        return {}, text
    _, header, body = text.split("---\n", 2)
    return yaml.safe_load(header) or {}, body


def eur(value: float, decimals: int = 2) -> str:
    """Formato español: 1234.5 -> '1.234,50'."""
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(value: float, decimals: int | None = None) -> str:
    """Porcentaje en formato español: 1.5 -> '1,5 %', 3.0 -> '3 %'."""
    if decimals is None:
        decimals = 0 if float(value).is_integer() else 1
    return f"{eur(value, decimals)} %"

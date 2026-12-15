"""Coherencia entre la web (web/) y la librería: familias, rutas y páginas."""

import json
import re

from conftest import ROOT
from test_runs import CORE_FAMILIES

from evals4all.metric_sheet import FAMILIES

WEB = ROOT / "web"
FAMILIES_JSON = json.loads((WEB / "src/data/families.json").read_text(encoding="utf-8"))


def test_web_families_match_the_library():
    assert [f["id"] for f in FAMILIES_JSON] == list(FAMILIES), "mismas familias y mismo orden"


def test_core_families_match_the_coverage_table():
    assert {f["id"] for f in FAMILIES_JSON if f["core"]} == CORE_FAMILIES


def test_family_slugs_are_english_route_ids():
    """D-045: rutas con identificadores en inglés y sin el número de la familia."""
    slugs = [f["slug"] for f in FAMILIES_JSON]
    assert len(set(slugs)) == len(slugs)
    for slug in slugs:
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", slug), slug


def test_every_family_has_labels_and_a_page():
    for family in FAMILIES_JSON:
        assert family["label"]["es"] and family["label"]["en"]
        assert (WEB / "src/content/docs" / family["slug"] / "index.md").is_file()


def test_spanish_is_the_root_locale():
    config = (WEB / "astro.config.mjs").read_text(encoding="utf-8")
    assert "root: { label: 'Español', lang: 'es' }" in config
    assert "base: '/'" in config

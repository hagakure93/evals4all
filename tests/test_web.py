"""Coherencia entre la web (web/) y el resto del repositorio: familias, páginas y erratas."""

import json
import re

import yaml
from conftest import ROOT
from test_runs import CORE_FAMILIES

from evals4all.metric_sheet import FAMILIES, all_metric_ids, load_metric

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
        page = WEB / "src/content/docs" / family["slug"] / "index.mdx"
        assert page.is_file()
        # Cabecera de la familia (número, color y «Próximamente» en las oleadas).
        assert f'<FamilyIntro family="{family["slug"]}" />' in page.read_text()


def test_every_family_has_its_own_color():
    """D-087: un color de la paleta plana por familia, sin repetir y sin el rojo del acento."""
    colors = [f["color"] for f in FAMILIES_JSON]
    assert len(set(colors)) == len(colors)
    for color in colors:
        assert re.fullmatch(r"#[0-9a-f]{6}", color), color
        assert color not in {"#e74c3c", "#c0392b"}, "el rojo es el acento de la web"


def test_spanish_is_the_root_locale():
    config = (WEB / "astro.config.mjs").read_text(encoding="utf-8")
    assert "root: { label: 'Español', lang: 'es' }" in config
    assert "base: '/'" in config


def test_every_metric_sheet_has_a_page_and_results():
    """Cada metrics/<id>.yaml tiene su ficha en la web y los resultados de su laboratorio."""
    slugs = {f["id"]: f["slug"] for f in FAMILIES_JSON}
    for metric_id in all_metric_ids():
        sheet = load_metric(metric_id)
        route = metric_id.replace("_", "-")  # D-045: rutas en inglés y con guiones
        page = WEB / "src/content/docs" / slugs[sheet["family"]] / f"{route}.mdx"
        assert page.is_file(), f"falta la ficha {page.relative_to(ROOT)}"
        assert f'<MetricCard id="{metric_id}" />' in page.read_text(encoding="utf-8")
        if "notebook" in sheet:
            assert (ROOT / sheet["notebook"]).is_file(), sheet["notebook"]
            results = WEB / "src/data/results" / f"{metric_id}.json"
            assert results.is_file(), f"ejecuta {sheet['notebook']} para generar {results.name}"


# ─── Erratas (D-042) ──────────────────────────────────────────────────────────
ISSUE_TEMPLATES = ROOT / ".github/ISSUE_TEMPLATE"
ERRATA_LINK = WEB / "src/components/ErrataLink.astro"


def test_errata_is_the_only_way_to_open_an_issue():
    config = yaml.safe_load((ISSUE_TEMPLATES / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False
    templates = sorted(p.name for p in ISSUE_TEMPLATES.glob("*.yml") if p.name != "config.yml")
    assert templates == ["errata.yml"]


def test_errata_link_prefills_the_template():
    """El enlace del pie abre la plantilla y rellena la página con el «id» de su campo."""
    template = yaml.safe_load((ISSUE_TEMPLATES / "errata.yml").read_text(encoding="utf-8"))
    fields = {f["id"]: f for f in template["body"] if "id" in f}
    assert fields["pagina"]["type"] == "input"
    assert fields["pagina"]["validations"]["required"] is True

    link = ERRATA_LINK.read_text(encoding="utf-8")
    assert "const TEMPLATE = 'errata.yml';" in link
    assert "pagina: page," in link

    config = (WEB / "astro.config.mjs").read_text(encoding="utf-8")
    assert "EditLink: './src/components/ErrataLink.astro'" in config


# ─── Estilo (D-068) ───────────────────────────────────────────────────────────
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")


def test_web_pages_have_no_emojis():
    """D-068: en la web, la jerarquía se marca con tipografía, no con emojis."""
    sources = [
        *(WEB / "src/content/docs").rglob("*.md*"),
        *(WEB / "src/components").rglob("*.astro"),
        WEB / "src/data/dialogues.json",
    ]
    for path in sources:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            found = EMOJI.findall(line)
            assert not found, f"{path.relative_to(ROOT)}:{n}: {found}"


def test_hyoka_has_an_image_and_a_dialogue_in_every_family():
    """D-037: Hyōka se presenta en la portada y presenta cada familia con su objeto."""
    hyoka = json.loads((WEB / "src/data/hyoka.json").read_text(encoding="utf-8"))
    dialogues = json.loads((WEB / "src/data/dialogues.json").read_text(encoding="utf-8"))
    assert dialogues["home"]["es"] and dialogues["homeEnd"]["es"]
    for image in hyoka["expressions"].values():
        assert (WEB / "public" / image.lstrip("/")).is_file()
    for family in FAMILIES_JSON:
        image = hyoka["families"][family["id"]]["image"]
        assert (WEB / "public" / image.lstrip("/")).is_file()
        assert hyoka["families"][family["id"]]["action"] in hyoka["animations"]
        assert dialogues["families"][family["id"]]["es"]

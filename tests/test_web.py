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


# Donaciones (D-050): un validador bech32/bech32m propio (BIP-173 y BIP-350), independiente del de
# la web, para que una errata en la dirección no pase aunque fallen los dos a la vez de otra forma.
BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _polymod(values: list[int]) -> int:
    generator = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for value in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ value
        for i in range(5):
            chk ^= generator[i] if (top >> i) & 1 else 0
    return chk


def _is_donation_address(address: str) -> bool:
    """Solo bc1q (SegWit v0) y bc1p (Taproot), en minúsculas y con la suma de control correcta."""
    if address != address.lower() or not address.startswith("bc1") or len(address) > 90:
        return False
    if any(c not in BECH32 for c in address[3:]):
        return False
    data = [BECH32.index(c) for c in address[3:]]
    if len(data) < 7 or data[0] > 1:
        return False
    hrp = [ord(c) >> 5 for c in "bc"] + [0] + [ord(c) & 31 for c in "bc"]
    if _polymod(hrp + data) != (1 if data[0] == 0 else 0x2BC830A3):
        return False
    bits = len(data[1:-6]) * 5
    size, padding = divmod(bits, 8)
    if padding >= 5 or data[-7] & ((1 << padding) - 1):
        return False
    return size in ((20, 32) if data[0] == 0 else (32,))


def test_donation_validator_follows_the_bitcoin_standards():
    valid = [
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
        "bc1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qccfmv3",
        "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
    ]
    invalid = [
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5",  # suma de control
        "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4",  # mayúsculas
        "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx",  # red de pruebas
        "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqh2y7hd",  # bech32 en Taproot
        "bc1zw508d6qejxtdg4y5r3zarvaryvaxxpcs",  # versión 2: válida, pero no la aceptamos
        "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",  # dirección antigua
    ]
    assert all(_is_donation_address(a) for a in valid)
    assert not any(_is_donation_address(a) for a in invalid)


def test_donation_address_is_valid_and_only_in_one_place():
    """La dirección pública vive solo en donations.json; nunca una semilla ni una clave privada."""
    donations = json.loads((WEB / "src/data/donations.json").read_text(encoding="utf-8"))
    assert set(donations) == {"bitcoin", "verify"}
    address, verify = donations["bitcoin"], donations["verify"]
    if address is not None:
        assert _is_donation_address(address), f"dirección de bitcoin no válida: {address}"
    if verify is not None:
        assert verify.startswith("https://")
    assert (WEB / "src/content/docs/support.mdx").is_file()
    candidate = re.compile(r"\bbc1[02-9ac-hj-np-z]{20,}\b")
    for path in (WEB / "src").rglob("*"):
        if path.is_file() and path.name != "donations.json":
            found = candidate.findall(path.read_text(encoding="utf-8", errors="ignore"))
            assert not found, f"{path.relative_to(ROOT)} tiene una dirección de bitcoin: {found}"


def test_illustrations_follow_the_style_guide():
    """2g, D-013: un SVG por ficha, sin texto incrustado, sin colores ni enlaces externos."""
    folder = WEB / "src/illustrations"
    for path in sorted(folder.glob("*.svg")):
        svg = path.read_text(encoding="utf-8")
        assert path.stem in all_metric_ids(), f"{path.name}: no hay metrics/{path.stem}.yaml"
        assert svg.startswith("<svg ") and 'viewBox="0 0 480 300"' in svg, path.name
        assert 'aria-hidden="true"' in svg, f"{path.name}: tiene que ser decorativa"
        assert "<text" not in svg, f"{path.name}: sin texto incrustado"
        assert "<use" not in svg, f"{path.name}: sin <use>, el CSS no llega a su contenido"
        own_color = r"(?<!href=\")(?<!url\()#[0-9a-fA-F]{3,6}\b|rgb\(|fill=|stroke=|style="
        assert not re.search(own_color, svg), (
            f"{path.name}: los colores van en componentes.css, no en el SVG"
        )
        assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", svg), path.name
        for anchor in re.findall(r'id="([^"]+)"', svg):
            assert anchor.startswith("e4a-ill-"), f"{path.name}: el id «{anchor}» necesita prefijo"


def test_goatcounter_is_the_only_external_script_and_is_pinned():
    """D-023: GoatCounter con versión fija y huella de integridad; ningún otro script externo."""
    config = (WEB / "astro.config.mjs").read_text(encoding="utf-8")
    scripts = re.findall(r"src: '(https?://[^']+)'", config)
    assert scripts == ["https://gc.zgo.at/count.v5.js"]
    assert "integrity: 'sha384-" in config and "crossorigin: 'anonymous'" in config
    assert "'data-goatcounter': 'https://evals4all.goatcounter.com/count'" in config


def test_every_metric_sheet_has_an_illustration():
    """2g: cada ficha del núcleo lleva su ilustración encima de la tarjeta resumen."""
    drawn = {path.stem for path in (WEB / "src/illustrations").glob("*.svg")}
    assert drawn == set(all_metric_ids())


def test_light_theme_is_the_default_on_first_visit():
    """Autor (2026-12-26): la primera visita ve el tema claro; se respeta lo que elija después."""
    config = (WEB / "astro.config.mjs").read_text(encoding="utf-8")
    assert "ThemeProvider: './src/components/ThemeProvider.astro'" in config
    provider = (WEB / "src/components/ThemeProvider.astro").read_text(encoding="utf-8")
    assert "localStorage.getItem(key)" in provider
    assert "if (stored === null)" in provider and "stored = 'light'" in provider

"""Estilo de gráficos, bootstrap y tokenizador."""

import matplotlib

matplotlib.use("Agg")  # sin ventanas: los tests corren sin pantalla

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from evals4all import viz  # noqa: E402
from evals4all.metrics import tokenize  # noqa: E402
from evals4all.stats import bootstrap_ci  # noqa: E402

# ─── viz ───────────────────────────────────────────────────────────────────


def test_palettes_have_the_same_hues_in_both_modes():
    assert len(viz.PALETTE["light"]) == len(viz.PALETTE["dark"]) == 8


def test_colors_in_fixed_order():
    assert viz.colors(3) == viz.PALETTE["light"][:3]
    with pytest.raises(ValueError, match="Otras"):
        viz.colors(9)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_use_style(mode):
    viz.use_style(mode)
    assert matplotlib.rcParams["axes.prop_cycle"].by_key()["color"] == viz.PALETTE[mode]
    assert matplotlib.rcParams["figure.facecolor"] == viz.SURFACE[mode]["background"]
    matplotlib.rcdefaults()


def test_texts():
    assert viz.t("score") == "Puntuación"
    assert viz.t("score", "en") == "Score"
    lab = {"brevity": {"es": "Penalización por brevedad"}}
    assert viz.t("brevity", "en", texts=lab) == "Penalización por brevedad"  # sin inglés: español
    with pytest.raises(KeyError, match="viz.TEXTS"):
        viz.t("no_existe")


def test_every_text_is_in_spanish():
    assert all(entry.get("es") for entry in viz.TEXTS.values())


def test_save_gif(tmp_path):
    fig, ax = plt.subplots()
    (line,) = ax.plot([], [])
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)

    def update(i):
        line.set_data(range(i + 1), range(i + 1))
        return (line,)

    path = viz.save_gif(fig, update, frames=3, path=tmp_path / "gifs" / "prueba.gif")
    plt.close(fig)
    assert path.read_bytes()[:6] == b"GIF89a"


# ─── stats ─────────────────────────────────────────────────────────────────


def test_bootstrap_contains_the_estimate_and_is_reproducible():
    scores = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1] * 3
    result = bootstrap_ci(scores)
    assert result.estimate == pytest.approx(0.7)
    assert result.low < 0.7 < result.high
    assert result == bootstrap_ci(scores)  # misma semilla, mismo intervalo
    assert "IC 95 %" in str(result) or "IC 95%" in str(result)


def test_bootstrap_narrows_with_more_data():
    rng = np.random.default_rng(1)
    small = bootstrap_ci(rng.random(20), n_resamples=2000)
    large = bootstrap_ci(rng.random(2000), n_resamples=2000)
    assert (large.high - large.low) < (small.high - small.low)


def test_bootstrap_other_statistic():
    result = bootstrap_ci([1, 2, 3, 4, 100], stat=np.median, n_resamples=500)
    assert result.estimate == 3


@pytest.mark.parametrize(("values", "level"), [([1], 0.95), ([1, 2], 1.5)])
def test_bootstrap_rejects_bad_input(values, level):
    with pytest.raises(ValueError):
        bootstrap_ci(values, level=level)


# ─── tokenizador ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "options", "expected"),
    [
        ("¿Cuánto cuesta? 3,00 € al mes.", {}, ["cuánto", "cuesta", "3,00", "€", "al", "mes"]),
        ("Hasta 1.500 € al 2,65 %", {}, ["hasta", "1.500", "€", "al", "2,65", "%"]),
        ("La Nómina", {"strip_accents": True}, ["la", "nomina"]),
        ("La Nómina", {"lowercase": False}, ["La", "Nómina"]),
        ("Hola, ¿qué tal?", {"keep_punct": True}, ["hola", ",", "¿", "qué", "tal", "?"]),
        ("«Tarjetas → Cambiar PIN»", {}, ["tarjetas", "cambiar", "pin"]),
        ("es 3. después", {}, ["es", "3", "después"]),
        ("开户需要身份证", {}, ["开", "户", "需", "要", "身", "份", "证"]),
        ("abc中文", {}, ["abc", "中", "文"]),
    ],
)
def test_tokenize(text, options, expected):
    assert tokenize(text, **options) == expected


# ─── Animación de n-gramas ─────────────────────────────────────────────────


def test_ngram_matches_respects_clipping():
    from evals4all.viz.ngrams import ngram_matches

    # «la la la» frente a «la casa»: solo el primer «la» cuenta
    assert ngram_matches(["la", "la", "la"], ["la", "casa"], 1) == [True, False, False]
    assert ngram_matches(["en", "tarjetas", "bloquear"], ["en", "tarjetas", "cambiar"], 2) == [
        True,
        False,
    ]


def test_ngram_animation_saves_a_gif(tmp_path):
    from evals4all.viz.ngrams import ngram_window_animation

    fig, update, frames = ngram_window_animation(
        ["puedes", "bloquear", "la", "tarjeta"], ["la", "tarjeta", "se", "bloquea"], 2
    )
    assert frames == 3
    path = viz.save_gif(fig, update, frames, tmp_path / "ngramas.gif")
    plt.close(fig)
    assert path.read_bytes()[:6] == b"GIF89a"
    with pytest.raises(ValueError):
        ngram_window_animation(["una"], ["una"], 2)


# ─── Matriz de confusión ───────────────────────────────────────────────────


def test_confusion_plot_puts_the_positive_class_first():
    from evals4all.metrics.classification import ConfusionMatrix
    from evals4all.viz.confusion import confusion_plot

    ax = confusion_plot(ConfusionMatrix(tp=6, fp=2, fn=0, tn=22), positive="Abstenerse")
    texts = [t.get_text() for t in ax.texts]
    assert texts[:4] == ["6", "VP", "0", "FN"], "primera fila: era positivo"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Abstenerse", "No"]
    assert ax.get_xlabel() == "Predicción" and ax.get_ylabel() == "Verdad"
    plt.close(ax.figure)

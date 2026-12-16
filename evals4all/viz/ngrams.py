"""Animación de la ventana de n-gramas de BLEU (y de cualquier métrica de solapamiento).

Una ventana de n palabras recorre la respuesta. Cada n-grama se pinta de verde
si está en la referencia (con el recorte de BLEU: cada uno cuenta como mucho
tantas veces como aparece allí) y de rojo si no está.
"""

from collections import Counter
from collections.abc import Sequence

from evals4all.metrics.bleu import ngrams


def ngram_matches(candidate: Sequence[str], reference: Sequence[str], n: int) -> list[bool]:
    """Para cada n-grama de la respuesta, en orden: ¿cuenta como coincidencia?"""
    available = Counter(ngrams(reference, n))
    result = []
    for i in range(len(candidate) - n + 1):
        gram = tuple(candidate[i : i + n])
        result.append(available[gram] > 0)
        if available[gram] > 0:
            available[gram] -= 1  # recorte: no se puede usar dos veces el mismo de la referencia
    return result


def ngram_window_animation(
    candidate: Sequence[str],
    reference: Sequence[str],
    n: int = 2,
    *,
    title: str = "",
    mode: str = "light",
):
    """Prepara la animación: devuelve (figura, función de fotograma, número de fotogramas).

    Se exporta con `viz.save_gif(fig, update, frames, path)`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    from evals4all.viz import PALETTE, SURFACE

    if len(candidate) < n:
        raise ValueError(f"La respuesta tiene menos de {n} palabras: no hay n-gramas que mostrar")
    colors = PALETTE[mode]
    surface = SURFACE[mode]
    hit, miss = colors[5], colors[7]  # verde y rojo de la paleta
    matches = ngram_matches(candidate, reference, n)
    total = len(matches)

    widths = [max(len(tok), 2) * 0.13 + 0.35 for tok in candidate]
    xs, x = [], 0.0
    for w in widths:
        xs.append(x)
        x += w + 0.12
    fig, ax = plt.subplots(figsize=(max(6.0, x * 0.95), 2.8))
    fig.patch.set_facecolor(surface["background"])
    ax.set_facecolor(surface["background"])
    ax.set_xlim(-0.1, x)
    ax.set_ylim(-1.15, 1.4)
    ax.axis("off")

    # Las palabras, en neutro: el color va en las barras de cada n-grama.
    for xi, w, tok in zip(xs, widths, candidate, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (xi, 0), w, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=surface["background"], edgecolor=surface["muted"], linewidth=1.2,
            )
        )  # fmt: skip
        ax.text(xi + w / 2, 0.35, tok, ha="center", va="center", color=surface["text"], fontsize=11)

    # Una barra por n-grama, a dos alturas alternas para que no se pisen.
    bars = []
    for i, matched in enumerate(matches):
        end = i + n - 1
        y = -0.18 - (i % 2) * 0.2
        (bar,) = ax.plot(
            [xs[i] + 0.05, xs[end] + widths[end] - 0.05], [y, y],
            color=hit if matched else miss, linewidth=5, solid_capstyle="round", visible=False,
        )  # fmt: skip
        bars.append(bar)
    window = FancyBboxPatch(
        (0, -0.08), 0, 0.86, boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor="none", edgecolor=surface["text"], linewidth=2.5,
    )  # fmt: skip
    ax.add_patch(window)
    header = ax.text(0, 1.15, title, color=surface["text"], fontsize=12, fontweight="bold")
    counter = ax.text(0, -0.95, "", color=surface["text"], fontsize=12)
    name = {1: "Palabras", 2: "Bigramas", 3: "Trigramas"}.get(n, f"{n}-gramas")

    def update(i: int):
        start, end = i, i + n - 1
        window.set_x(xs[start] - 0.04)
        window.set_width(xs[end] + widths[end] - xs[start] + 0.08)
        window.set_edgecolor(hit if matches[i] else miss)
        for j, bar in enumerate(bars):
            bar.set_visible(j <= i)
        found = sum(matches[: i + 1])
        counter.set_text(f"{name} en la referencia: {found} de {i + 1}   (total: {total})")
        return (window, counter, header, *bars)

    return fig, update, total

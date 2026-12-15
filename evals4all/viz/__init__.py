"""Estilo de los gráficos de los laboratorios (matplotlib) y animaciones en GIF.

    from evals4all import viz

    viz.use_style()                            # una vez, al principio del notebook
    ax.set_ylabel(viz.t("score"))              # textos desde un diccionario
    viz.save_gif(fig, update, frames=10, path="assets/gifs/bleu.gif")

La paleta es provisional: la definitiva, con un color por familia, llega en la
Fase 2. Es una paleta categórica validada para daltonismo; los colores se
asignan **en orden fijo** y nunca se reciclan: con más de 8 series, se agrupan.
"""

from collections.abc import Callable
from pathlib import Path

# 8 tonos en orden fijo (azul, naranja, aguamarina, amarillo, magenta, verde, violeta, rojo),
# con un paso distinto para fondo claro y oscuro. Validada para daltonismo en pares contiguos.
PALETTE = {
    "light": [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ],
    "dark": [
        "#338ced",
        "#e76624",
        "#00a888",
        "#d28e05",
        "#e24d8b",
        "#0aac23",
        "#9887ef",
        "#eb6263",
    ],
}
SURFACE = {
    "light": {"background": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e5e5e5"},
    "dark": {"background": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333"},
}

# Textos de los gráficos por idioma (guía de estilo §7): nunca en el código de dibujo.
TEXTS: dict[str, dict[str, str]] = {
    "score": {"es": "Puntuación", "en": "Score", "zh": "得分"},
    "question": {"es": "Pregunta", "en": "Question", "zh": "问题"},
    "category": {"es": "Categoría", "en": "Category", "zh": "类别"},
    "variant": {"es": "Variante de respuesta", "en": "Answer variant", "zh": "回答变体"},
    "version": {"es": "Versión", "en": "Version", "zh": "版本"},
    "mean": {"es": "Media", "en": "Mean", "zh": "平均值"},
    "confidence_interval": {
        "es": "Intervalo de confianza",
        "en": "Confidence interval",
        "zh": "置信区间",
    },
    "frequency": {"es": "Frecuencia", "en": "Frequency", "zh": "频数"},
    "simulated": {"es": "🧪 Resultado simulado", "en": "🧪 Simulated result", "zh": "🧪 模拟结果"},
}


def t(key: str, lang: str = "es", texts: dict[str, dict[str, str]] | None = None) -> str:
    """El texto de un gráfico en el idioma pedido (si falta, en español).

    Un laboratorio puede pasar sus propios textos en `texts`, con el mismo formato.
    """
    table = {**TEXTS, **(texts or {})}
    if key not in table:
        raise KeyError(f"Texto desconocido: {key!r}. Añádelo a viz.TEXTS o pásalo en `texts`.")
    return table[key].get(lang) or table[key]["es"]


def colors(n: int, mode: str = "light") -> list[str]:
    """Los n primeros colores de la paleta, siempre en el mismo orden."""
    palette = PALETTE[mode]
    if n > len(palette):
        raise ValueError(
            f"Hay {len(palette)} colores y se piden {n}: agrupa las series menores en «Otras» "
            "o divide el gráfico en varios."
        )
    return palette[:n]


def use_style(mode: str = "light") -> None:
    """Aplica el estilo de Evals4all a todos los gráficos de matplotlib del notebook."""
    import matplotlib as mpl
    from cycler import cycler

    if mode not in PALETTE:
        raise ValueError(f"Modo desconocido: {mode!r}. Usa 'light' o 'dark'.")
    s = SURFACE[mode]
    mpl.rcParams.update(
        {
            "axes.prop_cycle": cycler(color=PALETTE[mode]),
            "figure.facecolor": s["background"],
            "axes.facecolor": s["background"],
            "savefig.facecolor": s["background"],
            "text.color": s["text"],
            "axes.labelcolor": s["text"],
            "axes.edgecolor": s["muted"],
            "xtick.color": s["muted"],
            "ytick.color": s["muted"],
            "axes.titlecolor": s["text"],
            # Ejes y rejilla discretos: el protagonista es el dato.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": s["grid"],
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            # Marcas finas y legibles.
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "figure.figsize": (8, 4.5),
            "figure.dpi": 110,
        }
    )


def save_gif(
    fig,
    update: Callable[[int], object],
    frames: int,
    path: str | Path,
    *,
    fps: float = 2,
) -> Path:
    """Exporta una animación a GIF (para `assets/gifs/` y la web).

    `update(i)` dibuja el fotograma i sobre `fig`. Usa Pillow, que ya viene con matplotlib.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=frames, repeat=False)
    animation.save(path, writer=PillowWriter(fps=fps))
    return path

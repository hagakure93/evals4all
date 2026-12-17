"""Gráfico de la matriz de confusión binaria (familia 01).

Filas: lo que era (verdad). Columnas: lo que dijo el clasificador (predicción).
El caso positivo va primero, como en los libros (scikit-learn lo pone al final).
Los aciertos (diagonal) en verde y los errores en rojo; la intensidad crece con
el recuento, para que los errores frecuentes salten a la vista.
"""

from evals4all.metrics.classification import ConfusionMatrix

TEXTS = {
    "truth": {"es": "Verdad", "en": "Truth", "zh": "真实"},
    "predicted": {"es": "Predicción", "en": "Prediction", "zh": "预测"},
    "yes": {"es": "Sí", "en": "Yes", "zh": "是"},
    "no": {"es": "No", "en": "No", "zh": "否"},
    "tp": {"es": "VP", "en": "TP", "zh": "真阳性"},
    "fp": {"es": "FP", "en": "FP", "zh": "假阳性"},
    "fn": {"es": "FN", "en": "FN", "zh": "假阴性"},
    "tn": {"es": "VN", "en": "TN", "zh": "真阴性"},
}


def confusion_plot(
    matrix: ConfusionMatrix,
    *,
    title: str = "",
    positive: str | None = None,
    negative: str | None = None,
    ax=None,
    mode: str = "light",
    lang: str = "es",
):
    """Dibuja la matriz en `ax` (o en una figura nueva) y devuelve el eje.

    `positive` y `negative` nombran las clases («Se abstiene» / «Responde»);
    por defecto, «Sí» y «No».
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from evals4all.viz import PALETTE, SURFACE, t

    def text(key: str) -> str:
        return t(key, lang, TEXTS)

    colors, surface = PALETTE[mode], SURFACE[mode]
    hit, miss = colors[5], colors[7]  # verde y rojo de la paleta
    positive = positive or text("yes")
    negative = negative or text("no")
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.0))

    cells = [
        (0, 0, "tp", matrix.tp, hit),
        (0, 1, "fn", matrix.fn, miss),
        (1, 0, "fp", matrix.fp, miss),
        (1, 1, "tn", matrix.tn, hit),
    ]
    largest = max(matrix.tp, matrix.fp, matrix.fn, matrix.tn, 1)
    for row, col, key, count, color in cells:
        alpha = 0.12 + 0.5 * count / largest
        ax.add_patch(Rectangle((col, row), 1, 1, facecolor=color, alpha=alpha, edgecolor="none"))
        ax.add_patch(Rectangle((col, row), 1, 1, fill=False, edgecolor=surface["background"], lw=3))
        ax.text(col + 0.5, row + 0.45, str(count), ha="center", va="center", fontsize=26,
                fontweight="bold", color=surface["text"])  # fmt: skip
        ax.text(col + 0.5, row + 0.78, text(key), ha="center", va="center", fontsize=11,
                color=surface["muted"])  # fmt: skip

    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], [positive, negative])
    ax.set_yticks([0.5, 1.5], [positive, negative], rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(text("predicted"))
    ax.set_ylabel(text("truth"))
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, pad=12)
    return ax

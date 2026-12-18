"""Métricas de clasificación desde cero: la base de la familia 01.

Un clasificador binario decide «sí» o «no» para cada caso. La matriz de confusión
cruza lo que era (la verdad) con lo que dijo (la predicción) y cuenta cuatro casos:

                    dijo «sí»              dijo «no»
    era «sí»    verdadero positivo (VP)  falso negativo (FN)
    era «no»    falso positivo (FP)      verdadero negativo (VN)

Accuracy, precision, recall y F1 se calculan a partir de estas cuatro cifras.
Si el clasificador da una puntuación en lugar de un «sí» o un «no», cada umbral da
una matriz distinta: las curvas ROC y precision-recall las recorren todas.
Reproduce scikit-learn (confusion_matrix, roc_curve, roc_auc_score,
average_precision_score…); los tests lo comprueban.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ConfusionMatrix:
    """Los cuatro recuentos de un clasificador binario."""

    tp: int  # verdaderos positivos: era «sí» y dijo «sí»
    fp: int  # falsos positivos: era «no» y dijo «sí»
    fn: int  # falsos negativos: era «sí» y dijo «no»
    tn: int  # verdaderos negativos: era «no» y dijo «no»

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def confusion_matrix(truth: Sequence[bool], predicted: Sequence[bool]) -> ConfusionMatrix:
    """Cuenta aciertos y errores de un clasificador binario, caso a caso."""
    if len(truth) != len(predicted):
        raise ValueError(f"Hay {len(truth)} verdades y {len(predicted)} predicciones")
    pairs = list(zip(truth, predicted, strict=True))
    return ConfusionMatrix(
        tp=sum(t and p for t, p in pairs),
        fp=sum(not t and p for t, p in pairs),
        fn=sum(t and not p for t, p in pairs),
        tn=sum(not t and not p for t, p in pairs),
    )


def accuracy(matrix: ConfusionMatrix) -> float:
    """Proporción de aciertos: (VP + VN) / total.

    Cuenta igual los dos tipos de acierto, así que la clase mayoritaria manda: si
    el 80 % de los casos son negativos, decir siempre «no» ya da un 0,80.
    """
    if matrix.total == 0:
        raise ValueError("La matriz está vacía: no hay casos que acertar")
    return (matrix.tp + matrix.tn) / matrix.total


def balanced_accuracy(matrix: ConfusionMatrix) -> float:
    """Media de los aciertos de cada clase: (VP / positivos + VN / negativos) / 2.

    Da el mismo peso a las dos clases, sea cual sea su tamaño: decir siempre lo
    mismo da 0,5.
    """
    positives, negatives = matrix.tp + matrix.fn, matrix.tn + matrix.fp
    if positives == 0 or negatives == 0:
        raise ValueError("Hace falta al menos un caso de cada clase")
    return (matrix.tp / positives + matrix.tn / negatives) / 2


_UNDEFINED = {
    "La precision": "el clasificador no dijo «sí» ninguna vez (VP + FP = 0)",
    "El recall": "no hay ningún caso positivo (VP + FN = 0)",
}


def _ratio(numerator: int, denominator: int, zero_division: float | None, what: str) -> float:
    if denominator == 0:
        if zero_division is None:
            raise ValueError(f"{what} no está definida: {_UNDEFINED[what]}")
        return zero_division
    return numerator / denominator


def precision(matrix: ConfusionMatrix, *, zero_division: float | None = None) -> float:
    """De lo que marcó como positivo, ¿cuánto lo era? VP / (VP + FP).

    Si nunca dijo «sí», no está definida: lanza ValueError, salvo que se pase
    `zero_division` (scikit-learn devuelve 0 con un aviso).
    """
    return _ratio(matrix.tp, matrix.tp + matrix.fp, zero_division, "La precision")


def recall(matrix: ConfusionMatrix, *, zero_division: float | None = None) -> float:
    """De lo que era positivo, ¿cuánto detectó? VP / (VP + FN)."""
    return _ratio(matrix.tp, matrix.tp + matrix.fn, zero_division, "El recall")


def fbeta(matrix: ConfusionMatrix, beta: float, *, zero_division: float | None = None) -> float:
    """Media armónica ponderada de precision y recall.

    Fβ = (1 + β²) · P · R / (β² · P + R). Con β > 1 pesa más el recall (los FN
    cuestan más); con β < 1, la precision (los FP cuestan más). β = 1 es F1.
    Escrita con recuentos para que esté definida aunque P o R sean 0:
    Fβ = (1 + β²) · VP / ((1 + β²) · VP + β² · FN + FP).
    """
    if beta <= 0:
        raise ValueError("β debe ser positivo")
    b2 = beta**2
    denominator = (1 + b2) * matrix.tp + b2 * matrix.fn + matrix.fp
    if denominator == 0:
        if zero_division is None:
            raise ValueError("Fβ no está definida: no hay positivos ni predicciones positivas")
        return zero_division
    return (1 + b2) * matrix.tp / denominator


def f1(matrix: ConfusionMatrix, *, zero_division: float | None = None) -> float:
    """Media armónica de precision y recall: 2 · P · R / (P + R)."""
    return fbeta(matrix, 1.0, zero_division=zero_division)


# ─── Varias clases ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class MulticlassMatrix:
    """Matriz de confusión con varias clases: filas = verdad, columnas = predicción."""

    labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]

    def count(self, truth: str, predicted: str) -> int:
        return self.counts[self.labels.index(truth)][self.labels.index(predicted)]

    def support(self, label: str) -> int:
        """Cuántos casos son de verdad de esa clase."""
        return sum(self.counts[self.labels.index(label)])

    def one_vs_rest(self, label: str) -> ConfusionMatrix:
        """La matriz binaria de una clase frente a todas las demás."""
        i = self.labels.index(label)
        tp = self.counts[i][i]
        fn = sum(self.counts[i]) - tp
        fp = sum(row[i] for row in self.counts) - tp
        total = sum(map(sum, self.counts))
        return ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=total - tp - fp - fn)


def multiclass_confusion(
    truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str] | None = None
) -> MulticlassMatrix:
    """Cuenta, para cada clase real, en qué clase la puso el clasificador.

    Sin `labels`, usa las clases que aparecen en la verdad o en la predicción, en orden
    alfabético (como scikit-learn).
    """
    if len(truth) != len(predicted):
        raise ValueError(f"Hay {len(truth)} verdades y {len(predicted)} predicciones")
    labels = tuple(labels) if labels is not None else tuple(sorted(set(truth) | set(predicted)))
    unknown = (set(truth) | set(predicted)) - set(labels)
    if unknown:
        raise ValueError(f"Clases que no están en labels: {sorted(unknown)}")
    counts = [[0] * len(labels) for _ in labels]
    for t, p in zip(truth, predicted, strict=True):
        counts[labels.index(t)][labels.index(p)] += 1
    return MulticlassMatrix(labels, tuple(tuple(row) for row in counts))


AVERAGES = ("macro", "micro", "weighted")
_METRICS = {"precision": precision, "recall": recall, "f1": f1}


def averaged(
    matrix: MulticlassMatrix,
    metric: str,
    average: str,
    *,
    zero_division: float | None = None,
) -> float:
    """Precision, recall o F1 de varias clases, con una de las tres medias.

    - macro: la media simple de cada clase; todas pesan lo mismo.
    - micro: suma VP, FP y FN de todas las clases y calcula una sola vez. Si cada caso
      tiene una sola clase, coincide con la accuracy.
    - weighted: la media de cada clase, ponderada por su número de casos reales.

    Si una clase no está definida (por ejemplo, el recall de una clase sin casos reales),
    lanza ValueError salvo que pases `zero_division`. Con `zero_division=math.nan`, esa
    clase queda fuera de la media, como en scikit-learn.
    """
    if metric not in _METRICS:
        raise ValueError(f"Métrica desconocida: {metric!r}. Hay: {', '.join(_METRICS)}")
    if average not in AVERAGES:
        raise ValueError(f"Media desconocida: {average!r}. Hay: {', '.join(AVERAGES)}")
    per_class = [matrix.one_vs_rest(label) for label in matrix.labels]
    if average == "micro":
        pooled = ConfusionMatrix(
            tp=sum(m.tp for m in per_class),
            fp=sum(m.fp for m in per_class),
            fn=sum(m.fn for m in per_class),
            tn=0,  # no interviene en precision, recall ni F1
        )
        return _METRICS[metric](pooled, zero_division=zero_division)
    scores = [_METRICS[metric](m, zero_division=zero_division) for m in per_class]
    supports = [matrix.support(label) for label in matrix.labels]
    kept = [(s, w) for s, w in zip(scores, supports, strict=True) if not math.isnan(s)]
    if not kept:
        return math.nan
    if average == "macro":
        return sum(s for s, _ in kept) / len(kept)
    return sum(s * w for s, w in kept) / sum(w for _, w in kept)


# ─── Clasificadores con puntuación ─────────────────────────────────────────


@dataclass(frozen=True)
class Curve:
    """Una curva ROC o precision-recall: un punto por umbral, del más alto al más bajo.

    En la ROC, `x` es la tasa de falsos positivos y `y` el recall (tasa de verdaderos
    positivos). En la precision-recall, `x` es el recall e `y` la precision.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    thresholds: tuple[float, ...]


def _check_scores(truth: Sequence[bool], scores: Sequence[float]) -> None:
    if len(truth) != len(scores):
        raise ValueError(f"Hay {len(truth)} verdades y {len(scores)} puntuaciones")
    if all(truth) or not any(truth):
        raise ValueError("Hace falta al menos un caso de cada clase")


def _matrices(truth: Sequence[bool], scores: Sequence[float]):
    """La matriz de confusión con cada umbral: dice «sí» si la puntuación es >= umbral."""
    for threshold in sorted(set(scores), reverse=True):
        yield threshold, confusion_matrix(truth, [s >= threshold for s in scores])


def roc_curve(truth: Sequence[bool], scores: Sequence[float]) -> Curve:
    """Recall frente a tasa de falsos positivos, umbral a umbral.

    Empieza en (0, 0), con un umbral infinito (nadie dice «sí»), y acaba en (1, 1),
    con el umbral más bajo (todos dicen «sí»). Reproduce sklearn.metrics.roc_curve
    con drop_intermediate=False.
    """
    _check_scores(truth, scores)
    points = [(0.0, 0.0, math.inf)]
    for threshold, m in _matrices(truth, scores):
        points.append((m.fp / (m.fp + m.tn), recall(m), threshold))
    fpr, tpr, thresholds = zip(*points, strict=True)
    return Curve(fpr, tpr, thresholds)


def auc(x: Sequence[float], y: Sequence[float]) -> float:
    """Área bajo una curva, por trapecios (los puntos, ordenados por x)."""
    return sum((x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2 for i in range(1, len(x)))


def roc_auc(truth: Sequence[bool], scores: Sequence[float]) -> float:
    """Área bajo la curva ROC. Va de 0 a 1; 0,5 es lo que da puntuar al azar."""
    curve = roc_curve(truth, scores)
    return auc(curve.x, curve.y)


def pairwise_auc(truth: Sequence[bool], scores: Sequence[float]) -> float:
    """La misma ROC-AUC, contada de otra forma: la proporción de parejas (positivo,
    negativo) en las que el positivo tiene más puntuación. Un empate cuenta medio."""
    _check_scores(truth, scores)
    positives = [s for s, t in zip(scores, truth, strict=True) if t]
    negatives = [s for s, t in zip(scores, truth, strict=True) if not t]
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def precision_recall_curve(truth: Sequence[bool], scores: Sequence[float]) -> Curve:
    """Precision frente a recall, umbral a umbral (del más alto al más bajo).

    A diferencia de sklearn.metrics.precision_recall_curve, no añade el punto final
    (recall 0, precision 1) y va en el orden de los umbrales, de mayor a menor.
    """
    _check_scores(truth, scores)
    points = [(recall(m), precision(m), t) for t, m in _matrices(truth, scores)]
    rec, prec, thresholds = zip(*points, strict=True)
    return Curve(rec, prec, thresholds)


def average_precision(truth: Sequence[bool], scores: Sequence[float]) -> float:
    """PR-AUC como la calcula scikit-learn: la suma de la precision en cada umbral,
    ponderada por lo que sube el recall en ese umbral. Σ (Rₙ − Rₙ₋₁) · Pₙ.

    Sin trapecios: entre dos umbrales, la precision no cambia en línea recta, y unir
    los puntos con rectas da otra área (scikit-learn avisa de que suele ser optimista).
    """
    curve = precision_recall_curve(truth, scores)
    previous, total = 0.0, 0.0
    for rec, prec in zip(curve.x, curve.y, strict=True):
        total += (rec - previous) * prec
        previous = rec
    return total

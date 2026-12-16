"""Métricas de clasificación desde cero: la base de la familia 01.

Un clasificador binario decide «sí» o «no» para cada caso. La matriz de confusión
cruza lo que era (la verdad) con lo que dijo (la predicción) y cuenta cuatro casos:

                    dijo «sí»              dijo «no»
    era «sí»    verdadero positivo (VP)  falso negativo (FN)
    era «no»    falso positivo (FP)      verdadero negativo (VN)

Accuracy, precision, recall y F1 se calculan a partir de estas cuatro cifras.
Reproduce sklearn.metrics.confusion_matrix; los tests lo comprueban.
"""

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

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

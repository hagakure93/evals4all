"""Distancia de edición, WER y CER desde cero: ¿cuántos cambios separan dos textos?

La **distancia de Levenshtein** cuenta el mínimo de operaciones para convertir
un texto en otro: sustituir, borrar o insertar un elemento. Los elementos
pueden ser palabras o caracteres.

- **WER** (*word error rate*): distancia en palabras dividida entre las palabras
  de la referencia. Es la métrica clásica del reconocimiento de voz.
- **CER** (*character error rate*): lo mismo con caracteres. Se usa en OCR.
- **Similitud de edición:** 1 − distancia / longitud del texto más largo, en
  caracteres. Va de 0 a 1 (la usa Ragas en `NonLLMStringSimilarity`).

WER y CER no tienen techo: si la respuesta inserta muchas palabras, pasan de 1.
Reproducen `jiwer` cuando se le dan los mismos tokens; los tests lo comprueban.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from evals4all.metrics.tokenize import Tokenizer, tokenize


@dataclass(frozen=True)
class EditOps:
    """Las operaciones de una alineación mínima entre respuesta y referencia."""

    substitutions: int
    deletions: int  # elementos de la referencia que faltan en la respuesta
    insertions: int  # elementos de la respuesta que sobran
    hits: int  # elementos iguales
    reference_length: int

    @property
    def distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Distancia / longitud de la referencia: WER con palabras, CER con caracteres."""
        if self.reference_length == 0:
            return 0.0 if self.distance == 0 else float("inf")
        return self.distance / self.reference_length


def edit_ops(answer: Sequence, reference: Sequence) -> EditOps:
    """Alinea dos secuencias con programación dinámica y cuenta cada operación."""
    n, m = len(reference), len(answer)
    # cost[i][j]: distancia entre los i primeros de la referencia y los j primeros de la respuesta
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == answer[j - 1]
            cost[i][j] = min(
                cost[i - 1][j - 1] + (0 if same else 1),  # acierto o sustitución
                cost[i - 1][j] + 1,  # borrado
                cost[i][j - 1] + 1,  # inserción
            )
    # Vuelta atrás para contar las operaciones de una alineación mínima
    s = d = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = reference[i - 1] == answer[j - 1]
            if cost[i][j] == cost[i - 1][j - 1] + (0 if same else 1):
                hits += same
                s += not same
                i, j = i - 1, j - 1
                continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditOps(s, d, ins, hits, n)


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Distancia de Levenshtein entre dos secuencias (o dos textos, letra a letra)."""
    return edit_ops(a, b).distance


def wer(answer: str, reference: str, *, tokenizer: Tokenizer = tokenize) -> EditOps:
    """Operaciones en palabras; `.rate` es la WER."""
    return edit_ops(tokenizer(answer), tokenizer(reference))


def cer(answer: str, reference: str, *, lowercase: bool = False) -> EditOps:
    """Operaciones en caracteres (con espacios simples, como jiwer); `.rate` es la CER."""

    def clean(text):
        text = " ".join(text.split())
        return text.lower() if lowercase else text

    return edit_ops(clean(answer), clean(reference))


def similarity(answer: str, reference: str) -> float:
    """1 − distancia de caracteres / longitud del más largo. De 0 a 1."""
    longest = max(len(answer), len(reference))
    return 1.0 if longest == 0 else 1 - levenshtein(answer, reference) / longest

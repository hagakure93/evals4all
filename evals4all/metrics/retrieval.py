"""Métricas de recuperación (familia 04), desde cero.

Todas comparan un **ranking** de fragmentos recuperados con los juicios de relevancia
de la pregunta (`relevant_docs`: fragmento → nota de 0 a 3). Un fragmento cuenta como
relevante si su nota llega a `threshold` (1 por defecto: cualquier nota mayor que 0).

Se comprueban en `tests/test_retrieval.py` con casos calculados a mano y con las
métricas por IDs de Ragas. Convenciones:
- `k=None` mira todo el ranking;
- Precision@k divide entre k aunque se hayan recuperado menos fragmentos;
- una pregunta sin ningún fragmento relevante no se puede puntuar (ValueError):
  se deja fuera de la media.
"""

import math
from collections.abc import Mapping, Sequence

Ranking = Sequence[str]
Grades = Mapping[str, int]


def relevant(grades: Grades, threshold: int = 1) -> set[str]:
    """Los fragmentos con nota de relevancia ≥ threshold."""
    return {doc for doc, grade in grades.items() if grade >= threshold}


def _top(ranking: Ranking, k: int | None) -> Ranking:
    if k is not None and k < 1:
        raise ValueError("k tiene que ser 1 o más")
    return ranking if k is None else ranking[:k]


def _check(rel: set[str]) -> None:
    if not rel:
        raise ValueError("La pregunta no tiene ningún fragmento relevante: no se puede puntuar")


def hits(ranking: Ranking, grades: Grades, k: int | None = None, *, threshold: int = 1) -> int:
    """Cuántos fragmentos relevantes hay entre los k primeros."""
    rel = relevant(grades, threshold)
    return sum(doc in rel for doc in _top(ranking, k))


def hit_rate(
    ranking: Ranking, grades: Grades, k: int | None = None, *, threshold: int = 1
) -> float:
    """1 si hay al menos un fragmento relevante entre los k primeros; 0 si no.
    Su media sobre las preguntas es la Hit Rate."""
    _check(relevant(grades, threshold))
    return float(hits(ranking, grades, k, threshold=threshold) > 0)


def precision_at_k(ranking: Ranking, grades: Grades, k: int, *, threshold: int = 1) -> float:
    """Fracción de los k primeros que son relevantes."""
    _check(relevant(grades, threshold))
    return hits(ranking, grades, k, threshold=threshold) / k


def recall_at_k(
    ranking: Ranking, grades: Grades, k: int | None = None, *, threshold: int = 1
) -> float:
    """Fracción de los fragmentos relevantes que aparecen entre los k primeros."""
    rel = relevant(grades, threshold)
    _check(rel)
    return hits(ranking, grades, k, threshold=threshold) / len(rel)


def reciprocal_rank(
    ranking: Ranking, grades: Grades, k: int | None = None, *, threshold: int = 1
) -> float:
    """1 / posición del primer fragmento relevante (0 si no hay ninguno).
    Su media sobre las preguntas es el MRR."""
    rel = relevant(grades, threshold)
    _check(rel)
    for position, doc in enumerate(_top(ranking, k), start=1):
        if doc in rel:
            return 1 / position
    return 0.0


def average_precision(
    ranking: Ranking, grades: Grades, k: int | None = None, *, threshold: int = 1
) -> float:
    """Media de Precision@r en cada posición r donde hay un fragmento relevante,
    dividida entre **todos** los relevantes (los que faltan suman 0).
    Su media sobre las preguntas es el MAP."""
    rel = relevant(grades, threshold)
    _check(rel)
    found = total = 0.0
    for position, doc in enumerate(_top(ranking, k), start=1):
        if doc in rel:
            found += 1
            total += found / position
    return total / len(rel)


GAINS = ("linear", "exponential")


def _gain(grade: int, gain: str) -> float:
    if gain == "linear":
        return grade
    if gain == "exponential":
        return 2**grade - 1
    raise ValueError(f"gain tiene que ser uno de {GAINS}")


def dcg(ranking: Ranking, grades: Grades, k: int | None = None, *, gain: str = "linear") -> float:
    """Suma de la ganancia de cada fragmento, descontada por log2(posición + 1)."""
    return sum(
        _gain(grades.get(doc, 0), gain) / math.log2(position + 1)
        for position, doc in enumerate(_top(ranking, k), start=1)
    )


def ndcg(ranking: Ranking, grades: Grades, k: int | None = None, *, gain: str = "linear") -> float:
    """DCG del ranking / DCG del ranking ideal (los fragmentos ordenados por nota).
    `gain="linear"` usa la nota tal cual (Järvelin y Kekäläinen); `"exponential"`,
    2^nota − 1 (Burges et al.), que premia más los muy relevantes."""
    _check(relevant(grades))
    ideal = sorted(grades, key=lambda doc: grades[doc], reverse=True)
    if k is None:
        k = max(len(ranking), len(ideal))
    return dcg(ranking, grades, k, gain=gain) / dcg(ideal, grades, k, gain=gain)

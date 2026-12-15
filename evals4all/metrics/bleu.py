"""BLEU desde cero: cuántos trozos de la respuesta aparecen en la referencia.

BLEU (Papineni et al., 2002) nació para la traducción automática. Mide el
solapamiento de n-gramas (secuencias de n palabras seguidas) entre una
respuesta y una o varias referencias:

1. **Precisión modificada** para n = 1…4: de los n-gramas de la respuesta,
   ¿cuántos están en la referencia? Cada uno cuenta como mucho tantas veces
   como aparece en la referencia (si no, repetir «el el el» daría 100 %).
2. **Media geométrica** de las cuatro precisiones: si una es 0, BLEU es 0.
3. **Penalización por brevedad**: una respuesta muy corta podría tener
   precisión perfecta diciendo casi nada; si es más corta que la referencia,
   se multiplica por exp(1 - r/c).

    BLEU = penalización × (p1 · p2 · p3 · p4) ^ (1/4)

La puntuación va de 0 a 1. Reproduce el cálculo de sacrebleu 2.6 (que la da de
0 a 100) cuando se usan los mismos tokens; el laboratorio lo comprueba.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from evals4all.metrics.tokenize import Tokenizer, tokenize

SMOOTHING = ("exp", "none")


@dataclass(frozen=True)
class BleuResult:
    """BLEU y las piezas con las que se calcula, para poder enseñarlas."""

    score: float  # de 0 a 1
    precisions: list[float]  # p1…p4, de 0 a 1 (ya suavizadas)
    brevity_penalty: float
    matches: list[int]  # n-gramas de la respuesta que están en la referencia (recortados)
    totals: list[int]  # n-gramas de la respuesta
    candidate_length: int  # tokens de la respuesta
    reference_length: int  # tokens de la referencia usada para la penalización


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    """Los n-gramas de una lista de tokens, con cuántas veces aparece cada uno."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def clipped_matches(
    candidate: Sequence[str], references: Sequence[Sequence[str]], n: int
) -> tuple[int, int]:
    """(coincidencias recortadas, total) de los n-gramas de la respuesta.

    Cada n-grama cuenta como mucho el máximo de veces que aparece en alguna referencia.
    """
    counts = ngrams(candidate, n)
    max_in_refs: Counter = Counter()
    for ref in references:
        max_in_refs |= ngrams(ref, n)  # | se queda con el máximo de cada n-grama
    matches = sum(min(count, max_in_refs[gram]) for gram, count in counts.items())
    return matches, sum(counts.values())


def closest_reference_length(candidate_length: int, reference_lengths: Sequence[int]) -> int:
    """La longitud de referencia más parecida a la de la respuesta (en empate, la más corta)."""
    return min(reference_lengths, key=lambda r: (abs(r - candidate_length), r))


def brevity_penalty(candidate_length: int, reference_length: int) -> float:
    """1 si la respuesta no es más corta que la referencia; si lo es, exp(1 - r/c)."""
    if candidate_length >= reference_length:
        return 1.0
    if candidate_length == 0:
        return 0.0
    return math.exp(1 - reference_length / candidate_length)


def _combine(
    matches: list[int],
    totals: list[int],
    candidate_length: int,
    reference_length: int,
    *,
    smoothing: str,
    effective_order: bool,
) -> BleuResult:
    """Junta las piezas en la puntuación final."""
    if smoothing not in SMOOTHING:
        raise ValueError(f"Suavizado desconocido: {smoothing!r}. Hay: {', '.join(SMOOTHING)}")
    bp = brevity_penalty(candidate_length, reference_length)
    max_n = len(totals)
    precisions = [0.0] * max_n

    def result(score: float) -> BleuResult:
        return BleuResult(
            score, precisions, bp, matches, totals, candidate_length, reference_length
        )

    if not any(matches):
        return result(0.0)

    # Suavizado «exp» (el de sacrebleu por defecto): si un orden no tiene coincidencias,
    # en vez de 0 usa 1/(2·total), luego 1/(4·total)… para no hundir la media a 0.
    smooth = 1.0
    order = max_n  # cuántas precisiones entran en la media
    for n in range(1, max_n + 1):
        if totals[n - 1] == 0:
            break  # la respuesta es más corta que n palabras
        if effective_order:
            order = n
        if matches[n - 1] > 0:
            precisions[n - 1] = matches[n - 1] / totals[n - 1]
        elif smoothing == "exp":
            smooth *= 2
            precisions[n - 1] = 1 / (smooth * totals[n - 1])

    if any(p == 0 for p in precisions[:order]):
        return result(0.0)  # media geométrica con un 0: BLEU es 0
    log_mean = sum(math.log(p) for p in precisions[:order]) / order
    return result(bp * math.exp(log_mean))


def _as_list(references: str | Sequence[str]) -> list[str]:
    return [references] if isinstance(references, str) else list(references)


def sentence_bleu(
    candidate: str,
    references: str | Sequence[str],
    *,
    max_n: int = 4,
    smoothing: str = "exp",
    effective_order: bool = True,
    tokenizer: Tokenizer = tokenize,
) -> BleuResult:
    """BLEU de una respuesta frente a una o varias referencias.

    `effective_order`: si la respuesta tiene menos de 4 palabras, la media usa
    solo los órdenes que existen (como `sacrebleu.sentence_bleu`).
    """
    cand = tokenizer(candidate)
    refs = [tokenizer(r) for r in _as_list(references)]
    counts = [clipped_matches(cand, refs, n) for n in range(1, max_n + 1)]
    return _combine(
        [m for m, _ in counts],
        [t for _, t in counts],
        len(cand),
        closest_reference_length(len(cand), [len(r) for r in refs]),
        smoothing=smoothing,
        effective_order=effective_order,
    )


def corpus_bleu(
    candidates: Sequence[str],
    references: Sequence[str | Sequence[str]],
    *,
    max_n: int = 4,
    smoothing: str = "exp",
    tokenizer: Tokenizer = tokenize,
) -> BleuResult:
    """BLEU de un conjunto: suma los recuentos de todas las respuestas y calcula una vez.

    No es la media de los BLEU de cada respuesta (el laboratorio enseña la diferencia).
    """
    if len(candidates) != len(references):
        raise ValueError("Hace falta una referencia (o lista de referencias) por respuesta")
    matches, totals = [0] * max_n, [0] * max_n
    cand_len = ref_len = 0
    for candidate, refs_raw in zip(candidates, references, strict=True):
        cand = tokenizer(candidate)
        refs = [tokenizer(r) for r in _as_list(refs_raw)]
        for n in range(1, max_n + 1):
            m, t = clipped_matches(cand, refs, n)
            matches[n - 1] += m
            totals[n - 1] += t
        cand_len += len(cand)
        ref_len += closest_reference_length(len(cand), [len(r) for r in refs])
    return _combine(matches, totals, cand_len, ref_len, smoothing=smoothing, effective_order=False)

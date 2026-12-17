"""ROUGE desde cero: cuánto de la referencia aparece en la respuesta.

ROUGE (Lin, 2004) nació para evaluar resúmenes automáticos. Donde BLEU pregunta
«¿cuánto de la respuesta está en la referencia?» (una precision), ROUGE pone el
foco en el otro lado: «¿cuánto de la referencia está en la respuesta?» (un
recall). Hoy se suele dar con las tres cifras: precision, recall y F1.

- **ROUGE-N:** n-gramas compartidos. ROUGE-1 cuenta palabras sueltas; ROUGE-2,
  parejas de palabras seguidas. Cada n-grama cuenta como mucho tantas veces
  como aparece en el otro texto.
- **ROUGE-L:** la subsecuencia común más larga (LCS): palabras que aparecen en
  el mismo orden en los dos textos, aunque no estén seguidas. Premia conservar
  el orden sin exigir que los trozos sean contiguos.

Reproduce `rouge_score` (Google) cuando se le pasa el mismo tokenizador; los
tests lo comprueban. Con su tokenizador de serie, `rouge_score` borra todo lo
que no sea a-z o 0-9: «nómina» se convierte en «n» y «mina».
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from evals4all.metrics.tokenize import Tokenizer, tokenize


@dataclass(frozen=True)
class RougeScore:
    """Las tres cifras de una variante de ROUGE."""

    precision: float  # de lo que dice la respuesta, ¿cuánto está en la referencia?
    recall: float  # de lo que dice la referencia, ¿cuánto está en la respuesta?
    f1: float


def _score(matches: int, answer_total: int, reference_total: int) -> RougeScore:
    precision = matches / answer_total if answer_total else 0.0
    recall = matches / reference_total if reference_total else 0.0
    f1 = 0.0 if matches == 0 else 2 * precision * recall / (precision + recall)
    return RougeScore(precision, recall, f1)


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Longitud de la subsecuencia común más larga, por programación dinámica."""
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def _as_list(references: str | Sequence[str]) -> list[str]:
    return [references] if isinstance(references, str) else list(references)


def rouge_n(
    answer: str,
    references: str | Sequence[str],
    n: int = 1,
    *,
    tokenizer: Tokenizer = tokenize,
) -> RougeScore:
    """ROUGE-N frente a la referencia con mejor F1."""
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    cand = _ngrams(tokenizer(answer), n)
    scores = []
    for reference in _as_list(references):
        ref = _ngrams(tokenizer(reference), n)
        matches = sum((cand & ref).values())
        scores.append(_score(matches, sum(cand.values()), sum(ref.values())))
    return max(scores, key=lambda s: s.f1)


def rouge_l(
    answer: str,
    references: str | Sequence[str],
    *,
    tokenizer: Tokenizer = tokenize,
) -> RougeScore:
    """ROUGE-L (subsecuencia común más larga) frente a la referencia con mejor F1."""
    cand = tokenizer(answer)
    scores = []
    for reference in _as_list(references):
        ref = tokenizer(reference)
        scores.append(_score(lcs_length(cand, ref), len(cand), len(ref)))
    return max(scores, key=lambda s: s.f1)

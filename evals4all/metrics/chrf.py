"""chrF desde cero: BLEU y ROUGE a nivel de letras.

chrF (Popović, 2015) compara trozos de **caracteres** en lugar de palabras: todas
las secuencias de 1 a 6 letras seguidas (sin contar los espacios). Así, «día
hábil» y «días hábiles» comparten casi todo, aunque no compartan ninguna
palabra exacta. Es más robusto a la morfología (plurales, conjugaciones) y a
las erratas, algo muy útil en español.

1. Para cada n de 1 a 6: precision (n-gramas de la respuesta que están en la
   referencia) y recall (n-gramas de la referencia que están en la respuesta).
2. Media de las precisions y media de los recalls.
3. F-beta con β = 2: el recall pesa más que la precision.

Reproduce `sacrebleu.sentence_chrf` (que da la cifra de 0 a 100); los tests lo
comprueban. chrF++ añade además n-gramas de palabras (de 1 y 2).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ChrfScore:
    """chrF y las piezas con las que se calcula."""

    score: float  # de 0 a 1
    precision: float  # media de las precisions de cada orden
    recall: float  # media de los recalls de cada orden


def char_ngrams(text: str, n: int) -> Counter:
    """Los n-gramas de caracteres de un texto, sin espacios (como sacrebleu)."""
    text = "".join(text.split())
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def _chrf(answer: str, reference: str, char_order: int, beta: float) -> ChrfScore:
    precisions, recalls = [], []
    for n in range(1, char_order + 1):
        hyp, ref = char_ngrams(answer, n), char_ngrams(reference, n)
        if not hyp or not ref:
            continue  # orden «no efectivo»: uno de los dos textos es más corto que n
        matches = sum((hyp & ref).values())
        precisions.append(matches / sum(hyp.values()))
        recalls.append(matches / sum(ref.values()))
    if not precisions:
        return ChrfScore(0.0, 0.0, 0.0)
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision + recall == 0:
        return ChrfScore(0.0, precision, recall)
    b2 = beta**2
    score = (1 + b2) * precision * recall / (b2 * precision + recall)
    return ChrfScore(score, precision, recall)


def chrf(
    answer: str,
    references: str | Sequence[str],
    *,
    char_order: int = 6,
    beta: float = 2.0,
    lowercase: bool = False,
) -> ChrfScore:
    """chrF frente a la referencia con mejor puntuación.

    Como sacrebleu, distingue mayúsculas salvo que se pida `lowercase`.
    """
    refs = [references] if isinstance(references, str) else list(references)
    if lowercase:
        answer, refs = answer.lower(), [r.lower() for r in refs]
    return max((_chrf(answer, r, char_order, beta) for r in refs), key=lambda s: s.score)

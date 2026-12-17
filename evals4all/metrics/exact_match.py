"""Exact Match y F1 de tokens desde cero: ¿dice lo mismo, palabra por palabra?

Son las dos métricas del benchmark de preguntas y respuestas SQuAD (Rajpurkar et
al., 2016), pensadas para respuestas **cortas** («192.000 €», «13 meses»):

- **Exact Match (EM):** 1 si la respuesta, normalizada, es idéntica a la
  referencia normalizada; 0 si no.
- **F1 de tokens:** trata la respuesta y la referencia como bolsas de palabras.
  Precision = palabras de la respuesta que están en la referencia; recall =
  palabras de la referencia que están en la respuesta; F1 = su media armónica.
  Es la F1 de la familia 01 aplicada a palabras.

La normalización decide mucho: SQuAD pasa a minúsculas, quita la puntuación y
los artículos (en inglés, «a», «an», «the»). Aquí se quitan los artículos del
español y, por defecto, las tildes, porque los clientes escriben sin ellas.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from evals4all.metrics.tokenize import Tokenizer, tokenize

ARTICLES_ES = frozenset({"el", "la", "los", "las", "un", "una", "unos", "unas", "lo"})


def normalize(
    text: str,
    *,
    strip_accents: bool = True,
    articles: frozenset[str] = ARTICLES_ES,
    tokenizer: Tokenizer | None = None,
) -> list[str]:
    """Los tokens normalizados de un texto: minúsculas, sin puntuación ni artículos.

    Las cifras se quedan enteras y los símbolos con significado (€, %) se conservan,
    como en el resto de métricas léxicas del curso.
    """
    tokens = tokenizer(text) if tokenizer else tokenize(text, strip_accents=strip_accents)
    return [tok for tok in tokens if tok not in articles]


def _as_list(references: str | Sequence[str]) -> list[str]:
    return [references] if isinstance(references, str) else list(references)


def exact_match(answer: str, references: str | Sequence[str], **normalize_options) -> float:
    """1.0 si la respuesta normalizada coincide con alguna referencia normalizada; si no, 0.0."""
    tokens = normalize(answer, **normalize_options)
    return float(any(tokens == normalize(r, **normalize_options) for r in _as_list(references)))


@dataclass(frozen=True)
class TokenF1:
    """F1 de tokens y las piezas con las que se calcula."""

    precision: float
    recall: float
    f1: float
    common: int  # palabras compartidas (contando repeticiones)
    answer_tokens: int
    reference_tokens: int


def _token_f1(answer: list[str], reference: list[str]) -> TokenF1:
    common = sum((Counter(answer) & Counter(reference)).values())
    if not answer or not reference:
        # Como SQuAD: si las dos están vacías es un acierto; si solo una, un fallo.
        score = float(answer == reference)
        return TokenF1(score, score, score, 0, len(answer), len(reference))
    precision = common / len(answer)
    recall = common / len(reference)
    f1 = 0.0 if common == 0 else 2 * precision * recall / (precision + recall)
    return TokenF1(precision, recall, f1, common, len(answer), len(reference))


def token_f1(answer: str, references: str | Sequence[str], **normalize_options) -> TokenF1:
    """F1 de tokens frente a la referencia más parecida (la de mayor F1)."""
    tokens = normalize(answer, **normalize_options)
    scores = [_token_f1(tokens, normalize(r, **normalize_options)) for r in _as_list(references)]
    return max(scores, key=lambda s: s.f1)

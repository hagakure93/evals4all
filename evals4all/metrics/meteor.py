"""METEOR desde cero: emparejar palabras, también por su raíz, y castigar el desorden.

METEOR (Banerjee y Lavie, 2005) quiso arreglar dos problemas de BLEU: que no
tiene en cuenta el recall y que solo empareja palabras idénticas.

1. **Alinear** las palabras de la respuesta con las de la referencia, por fases:
   primero las idénticas, luego las que comparten raíz («abres» y «abre») y, en
   inglés, los sinónimos de WordNet. Cada palabra se empareja una sola vez.
2. **Fmean:** una media armónica de precision y recall que pesa mucho más el
   recall (α = 0,9).
3. **Penalización por fragmentación:** agrupa las palabras emparejadas en
   trozos seguidos (chunks). Si están desperdigadas, hay muchos trozos y la
   penalización sube: γ · (trozos / emparejadas)^β, con γ = 0,5 y β = 3.

    METEOR = Fmean · (1 − penalización)

Reproduce `nltk.translate.meteor_score` sin la fase de sinónimos: WordNet solo
cubre el inglés, así que en español METEOR se queda con las palabras idénticas
y las raíces. Por defecto usa el lematizador (stemmer) Snowball del español.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from evals4all.metrics.tokenize import Tokenizer, tokenize

Stemmer = Callable[[str], str]


def spanish_stemmer() -> Stemmer:
    """El stemmer Snowball del español (de nltk, extra «lexical»)."""
    from nltk.stem.snowball import SnowballStemmer

    return SnowballStemmer("spanish").stem


@dataclass(frozen=True)
class MeteorScore:
    """METEOR y las piezas con las que se calcula."""

    score: float
    precision: float
    recall: float
    fmean: float
    matches: int  # palabras emparejadas
    chunks: int  # trozos seguidos en que se agrupan
    penalty: float


def _match(hyp: list[tuple[int, str]], ref: list[tuple[int, str]]):
    """Empareja formas idénticas. Como nltk: recorre la respuesta desde el final y
    elige la última posición libre de la referencia con esa forma."""
    positions = defaultdict(list)
    for j, (_, word) in enumerate(ref):
        positions[word].append(j)
    pairs, used_h, used_r = [], set(), set()
    for i in range(len(hyp) - 1, -1, -1):
        if positions.get(hyp[i][1]):
            j = positions[hyp[i][1]].pop()
            pairs.append((hyp[i][0], ref[j][0]))
            used_h.add(i)
            used_r.add(j)
    rest_h = [p for i, p in enumerate(hyp) if i not in used_h]
    rest_r = [p for j, p in enumerate(ref) if j not in used_r]
    return pairs, rest_h, rest_r


def align(
    answer: list[str], reference: list[str], stemmer: Stemmer | None
) -> list[tuple[int, int]]:
    """Pares (posición en la respuesta, posición en la referencia), ordenados."""
    hyp, ref = list(enumerate(answer)), list(enumerate(reference))
    exact, hyp, ref = _match(hyp, ref)
    stem = []
    if stemmer is not None:
        stem, _, _ = _match([(i, stemmer(w)) for i, w in hyp], [(j, stemmer(w)) for j, w in ref])
    return sorted(exact + stem)


def count_chunks(pairs: list[tuple[int, int]]) -> int:
    """Trozos en que se agrupan las palabras emparejadas (seguidas en los dos textos)."""
    chunks = 1
    for (h1, r1), (h2, r2) in zip(pairs, pairs[1:], strict=False):
        if not (h2 == h1 + 1 and r2 == r1 + 1):
            chunks += 1
    return chunks


def _meteor(answer, reference, stemmer, alpha, beta, gamma) -> MeteorScore:
    pairs = align(answer, reference, stemmer)
    m = len(pairs)
    if m == 0 or not answer or not reference:
        return MeteorScore(0.0, 0.0, 0.0, 0.0, 0, 0, 0.0)
    precision, recall = m / len(answer), m / len(reference)
    fmean = precision * recall / (alpha * precision + (1 - alpha) * recall)
    chunks = count_chunks(pairs)
    penalty = gamma * (chunks / m) ** beta
    return MeteorScore((1 - penalty) * fmean, precision, recall, fmean, m, chunks, penalty)


def meteor(
    answer: str,
    references: str | Sequence[str],
    *,
    stemmer: Stemmer | None | str = "spanish",
    tokenizer: Tokenizer = tokenize,
    alpha: float = 0.9,
    beta: float = 3.0,
    gamma: float = 0.5,
) -> MeteorScore:
    """METEOR frente a la referencia con mejor puntuación.

    `stemmer`: "spanish" (Snowball, por defecto), una función propia o None para
    emparejar solo palabras idénticas.
    """
    if stemmer == "spanish":
        stemmer = spanish_stemmer()
    refs = [references] if isinstance(references, str) else list(references)
    hyp = tokenizer(answer)
    return max(
        (_meteor(hyp, tokenizer(r), stemmer, alpha, beta, gamma) for r in refs),
        key=lambda s: s.score,
    )

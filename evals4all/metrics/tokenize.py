"""Tokenizador configurable para las métricas léxicas (BLEU, ROUGE, exact match…).

Las métricas léxicas cuentan palabras, así que el resultado depende de cómo se
parte el texto. Por eso el tokenizador es una pieza explícita y configurable,
y cualquier métrica acepta otro (`Tokenizer`) en su lugar.

    >>> tokenize("¿Cuánto cuesta? 3,00 € al mes.")
    ['cuánto', 'cuesta', '3,00', '€', 'al', 'mes']

- Las cifras se quedan enteras ("3,00", "1.500"): cambiar un número tiene que notarse.
- Los símbolos con significado (€, %) se conservan; la puntuación se quita.
- El chino no separa palabras con espacios: cada carácter es un token (Fase 2b).
"""

import re
import unicodedata
from collections.abc import Callable

Tokenizer = Callable[[str], list[str]]

_TOKEN = re.compile(
    r"\d+(?:[.,]\d+)*"  # cifras con decimales o miles: 3,00 · 1.500 · 2,65
    r"|[一-鿿]"  # un carácter chino
    r"|[^\W\d_一-鿿]+(?:['’][^\W\d_一-鿿]+)*"  # palabras (letras de cualquier alfabeto)
    r"|[^\w\s]"  # cualquier otro signo, uno a uno
)
_MEANINGFUL_SYMBOLS = {"%", "€", "$", "£", "+", "="}


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _is_punctuation(token: str) -> bool:
    return token not in _MEANINGFUL_SYMBOLS and all(
        unicodedata.category(ch).startswith(("P", "S")) for ch in token
    )


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    strip_accents: bool = False,
    keep_punct: bool = False,
) -> list[str]:
    """Parte un texto en tokens.

    - `lowercase`: «Hipoteca» y «hipoteca» cuentan como la misma palabra.
    - `strip_accents`: «nómina» y «nomina» también (útil con preguntas de clientes).
    - `keep_punct`: conserva la puntuación como tokens.
    """
    if lowercase:
        text = text.lower()
    if strip_accents:
        text = _strip_accents(text)
    tokens = _TOKEN.findall(text)
    if not keep_punct:
        tokens = [tok for tok in tokens if not _is_punctuation(tok)]
    return tokens

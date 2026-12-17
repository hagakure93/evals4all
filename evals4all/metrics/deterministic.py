"""Evaluadores deterministas (familia 05), desde cero.

Reglas escritas a mano que dan siempre el mismo resultado: no usan LLM ni modelos.
Cada función devuelve un booleano o la lista de lo que ha encontrado, para que el
laboratorio pueda enseñar **por qué** pasa o falla una respuesta.

Coincidencias y patrones:
- `fold`: minúsculas, sin tildes y con espacios simples (la normalización de las reglas).
- `contains`: ¿aparece un texto dentro de la respuesta?
- `matches`: ¿la respuesta cumple una expresión regular?
- `forbidden`: qué palabras prohibidas aparecen (como palabras completas o como trozos).
"""

import re
import unicodedata
from collections.abc import Iterable


def fold(text: str) -> str:
    """Minúsculas, sin tildes y con los espacios en blanco reducidos a uno."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    no_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(no_accents.split())


def contains(text: str, needle: str, *, normalize: bool = True) -> bool:
    """¿Aparece `needle` dentro de `text`? Con `normalize=False`, comparación literal."""
    if normalize:
        return fold(needle) in fold(text)
    return needle in text


def matches(text: str, pattern: str, *, normalize: bool = True) -> bool:
    """¿Hay algún trozo de `text` que cumpla la expresión regular `pattern`?
    Con `normalize=True` se busca en el texto plegado (escribe el patrón sin tildes)."""
    return re.search(pattern, fold(text) if normalize else text) is not None


def forbidden(text: str, words: Iterable[str], *, whole_words: bool = True) -> list[str]:
    """Las palabras de `words` que aparecen en `text`, en el orden de `words`.
    Con `whole_words=True` solo cuentan como palabra completa («recomiendo» no
    casa con «recomiendos»); con False, también como trozo de otra palabra."""
    folded = fold(text)
    found = []
    for word in words:
        w = re.escape(fold(word))
        pattern = rf"\b{w}\b" if whole_words else w
        if re.search(pattern, folded):
            found.append(word)
    return found

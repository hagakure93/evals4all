"""Evaluadores deterministas (familia 05), desde cero.

Reglas escritas a mano que dan siempre el mismo resultado: no usan LLM ni modelos.
Cada función devuelve un booleano o la lista de lo que ha encontrado, para que el
laboratorio pueda enseñar **por qué** pasa o falla una respuesta.

Coincidencias y patrones:
- `fold`: minúsculas, sin tildes y con espacios simples (la normalización de las reglas).
- `contains`: ¿aparece un texto dentro de la respuesta?
- `matches`: ¿la respuesta cumple una expresión regular?
- `forbidden`: qué palabras prohibidas aparecen (como palabras completas o como trozos).

Cifras:
- `figures`: las cifras de un texto en formato español («4,00 €», «3.000 €», «1,5 %»),
  con su valor numérico, para comparar «4 €» con «4,00 €».
- `unsupported_figures`: las cifras de la respuesta que no aparecen en ninguna fuente.

Formato:
- `extract_json`: el objeto JSON de una salida, aunque venga entre ```json o con texto delante.
- `language`: «es» o «en» según las palabras más frecuentes de cada idioma, o None si no
  hay bastantes pistas (pasa con las respuestas muy cortas).

Citas:
- `quotes` y `unsupported_quotes`: el texto entre comillas («», “” o "") y el que no aparece
  literalmente en ninguna fuente.
- `cited_claims`: la respuesta partida en tramos, cada uno con las fuentes que cita al final
  («… 4,00 € al mes [folleto_tarifas_2026#1]»).
- `missing_words`: las palabras de una frase que no están en la fuente citada.
"""

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal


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


# Un número en formato español: miles con punto («3.000», «11.585») y decimales con coma
# («4,00», «1,5»), seguido opcionalmente de «%», «€» o «euros». Los ordinales («3.ª») cuentan
# como su número y los años («2026»), como cualquier otro.
_FIGURE = re.compile(r"(?<![\w,.])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(?:\s*(%|€|euros?\b))?")


@dataclass(frozen=True)
class Figure:
    """Una cifra de un texto: su valor, su unidad («€», «%» o ninguna) y cómo estaba escrita."""

    value: Decimal
    unit: str
    text: str

    def matches(self, other: "Figure") -> bool:
        """Mismo valor y, si las dos tienen unidad, la misma («4 €» casa con «4,00 €»)."""
        return self.value == other.value and (
            not self.unit or not other.unit or self.unit == other.unit
        )


def figures(text: str) -> list[Figure]:
    """Las cifras de `text`, en orden."""
    found = []
    for m in _FIGURE.finditer(text):
        integer, decimals, unit = m.group(1).replace(".", ""), m.group(2), m.group(3) or ""
        value = Decimal(integer + ("." + decimals if decimals else "")).normalize()
        found.append(Figure(value, "€" if unit.startswith("euro") else unit, m.group(0).strip()))
    return found


def unsupported_figures(
    answer: str, sources: Iterable[str], *, allowed: Iterable[str] = ()
) -> list[Figure]:
    """Las cifras de `answer` que no aparecen en ninguna de las `sources`.
    `allowed` son textos cuyas cifras se aceptan siempre (por ejemplo, la propia pregunta:
    si el cliente dice «250.000 euros», la respuesta puede repetirlo)."""
    known = [f for text in [*sources, *allowed] for f in figures(text)]
    return [f for f in figures(answer) if not any(f.matches(k) for k in known)]


def extract_json(text: str):
    """El JSON de `text`, o None si no hay forma de leerlo. Prueba, por orden: el texto
    entero, lo que hay entre ```json y ```, y lo que va de la primera «{» a la última «}».
    No arregla JSON roto (comas finales, comillas simples, salidas cortadas)."""
    candidates = [text]
    if fence := re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL):
        candidates.append(fence.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


# Palabras muy frecuentes que casi solo existen en un idioma (sin tildes, como las deja `fold`).
_STOPWORDS = {
    "es": frozenset(
        {"de", "la", "el", "que", "y", "en", "los", "las", "un", "una", "es", "por"}
        | {"con", "se", "del", "al", "para", "tu", "te", "lo", "su", "si", "sin"}
    ),
    "en": frozenset(
        {"the", "and", "is", "of", "to", "in", "you", "your", "it", "for", "with"}
        | {"on", "not", "can", "are", "be", "this", "that"}
    ),
}


def language(text: str) -> str | None:
    """El idioma con más palabras frecuentes en `text`, o None si no hay ninguna o hay empate."""
    words = re.findall(r"[a-z]+", fold(text))
    counts = {lang: sum(word in stop for word in words) for lang, stop in _STOPWORDS.items()}
    ranked = sorted(counts.values(), reverse=True)
    if ranked[0] == 0 or ranked[0] == ranked[1]:
        return None
    return max(counts, key=counts.get)


# Texto entre comillas españolas, tipográficas o rectas.
_QUOTE = re.compile(r"«([^»]+)»|“([^”]+)”|\"([^\"]+)\"")


def quotes(text: str, *, min_words: int = 3) -> list[str]:
    """Los fragmentos entre comillas de `text` con al menos `min_words` palabras
    (los más cortos suelen ser nombres, no citas: «Cuenta Pycoin»)."""
    found = ("".join(m.groups(default="")) for m in _QUOTE.finditer(text))
    return [q.strip() for q in found if len(q.split()) >= min_words]


def unsupported_quotes(text: str, sources: Iterable[str], *, min_words: int = 3) -> list[str]:
    """Las citas de `text` que no aparecen literalmente (tras normalizar) en ninguna fuente.
    Cada cita se busca en cada fuente por separado, no en todas pegadas."""
    folded = [fold(source) for source in sources]
    return [q for q in quotes(text, min_words=min_words) if not any(fold(q) in s for s in folded)]


_CITATION_GROUP = re.compile(r"(?:\s*\[[^\[\]]+\])+")


def cited_claims(text: str) -> list[tuple[str, list[str]]]:
    """Parte `text` por sus marcas de cita: cada tramo va con las fuentes que cita al final.
    Un tramo final sin marca va con la lista vacía (una frase sin cita)."""
    claims, start = [], 0
    for group in _CITATION_GROUP.finditer(text):
        claim = text[start : group.start()].strip(" .,;:")
        if claim:
            claims.append((claim, re.findall(r"\[([^\[\]]+)\]", group.group(0))))
        start = group.end()
    rest = text[start:].strip(" .,;:")
    if rest:
        claims.append((rest, []))
    return claims


def _content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]+", fold(text)) if len(word) >= 4}


def missing_words(claim: str, source: str) -> list[str]:
    """Las palabras de `claim` (de cuatro letras o más, normalizadas) que no están en `source`.
    Es una aproximación: no sabe que «tener» y «tienes» son la misma palabra."""
    return sorted(_content_words(claim) - _content_words(source))

"""Fichas de metadatos de las métricas (`metrics/<id>.yaml`).

Cada métrica tiene un YAML multilingüe que alimenta la tarjeta resumen de la
ficha (D-062), el catálogo y el aviso «⚙️ Antes de empezar» del laboratorio
(D-064). Este módulo los carga y comprueba que siguen el esquema.

Ejemplo mínimo:

    id: bleu
    family: 02_lexicas
    name: {es: BLEU}
    tagline: {es: ¿Cuántas palabras comparte la respuesta con la referencia?}
    summary: {es: Mide el solapamiento de n-gramas entre la respuesta y la referencia.}
    formula: {es: n-gramas de la respuesta que están en la referencia / n-gramas de la respuesta}
    inputs: [answer, reference]
    needs: [none]
    range: [0, 1]
    higher_is_better: true
    reference_free: false

Las fichas conceptuales llevan `kind: concept` y solo necesitan id, family, name,
tagline y summary.
"""

import re
from pathlib import Path

import yaml

from evals4all import data
from evals4all.models import MODELS, LocalModel

FAMILIES = (
    "00_fundamentos",
    "01_clasificacion",
    "02_lexicas",
    "03_semanticas",
    "04_recuperacion",
    "05_deterministas",
    "06_llm_as_a_judge",
    "07_detectores",
    "08_rag",
    "09_agentes",
    "10_conversacion",
    "11_extraccion",
    "12_estadistica",
    "13_operacion",
    "14_observabilidad",
    "15_seguridad",
)
LANGUAGES = ("es", "en", "zh")  # el español es obligatorio; los otros llegan en la fase 2b
INPUTS = (
    # Las de la tarjeta resumen: ❓ 💬 📄 ✅
    "question",
    "answer",
    "context",
    "reference",
    # Las de algunas familias: 🧵 🛠️ ⏱️ 👍
    "history",
    "tool_calls",
    "latency",
    "feedback",
    # Clasificación y estadística: etiquetas y puntuaciones
    "labels",
    "predictions",
    "scores",
)
# llm: un LLM juez (de pago o simulado); lm: un modelo de lenguaje pequeño en local (Perplexity)
NEEDS = ("llm", "lm", "embeddings", "nli", "none")
NEEDS_A_MODEL = {"lm", "embeddings", "nli"}  # lo que se ejecuta en local y pide aviso (D-064)

REQUIRED = {
    "id": "texto",
    "family": "familia",
    "name": "multilingüe",
    "tagline": "multilingüe",
    "summary": "multilingüe",
    "formula": "multilingüe",
    "inputs": "lista",
    "needs": "lista",
    "range": "rango",
    "higher_is_better": "booleano",
    "reference_free": "booleano",
}
# Las fichas conceptuales (kind: concept), como la matriz de confusión o el error analysis,
# no dan una puntuación: su tarjeta resumen solo necesita qué son (guía de estilo §3.4).
KINDS = ("metric", "concept")
CONCEPT_REQUIRED = {k: REQUIRED[k] for k in ("id", "family", "name", "tagline", "summary")}

OPTIONAL = {
    "kind": "texto",
    "underlying": "texto o nulo",  # hilo conductor (D-032): precision, recall, f1…
    "models": "lista",
    "detects": "multilingüe",
    "misses": "multilingüe",
    "tools": "lista",
    "relations": "relaciones",
    "notebook": "texto",
    "references": "lista",
    "simulated": "booleano",  # los pasos del juez LLM están escritos a mano (insignia en la web)
}
RELATIONS = ("confused_with", "complements")
_ID = re.compile(r"^[a-z][a-z0-9_]*$")


class MetricSheetError(ValueError):
    """La ficha YAML de una métrica no sigue el esquema."""


def metrics_dir() -> Path:
    """La carpeta metrics/ del repositorio."""
    return data.root() / "metrics"


def _is_text(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _check_multilingual(key: str, value) -> list[str]:
    if not isinstance(value, dict):
        return [f"{key}: debe ser un diccionario por idioma, p. ej. {{es: …}}"]
    errors = [f"{key}: idioma desconocido {lang!r}" for lang in value if lang not in LANGUAGES]
    if not _is_text(value.get("es")):
        errors.append(f"{key}: falta el texto en español (es)")
    errors += [f"{key}.{lang}: está vacío" for lang, text in value.items() if not _is_text(text)]
    return errors


def _check_list(key: str, value, allowed=None) -> list[str]:
    if not isinstance(value, list) or not all(_is_text(v) for v in value):
        return [f"{key}: debe ser una lista de textos"]
    errors = []
    if len(set(value)) != len(value):
        errors.append(f"{key}: tiene elementos repetidos")
    if allowed is not None:
        errors += [f"{key}: valor desconocido {v!r}" for v in value if v not in allowed]
    return errors


def _check_range(value) -> list[str]:
    ok = (
        isinstance(value, list)
        and len(value) == 2
        and all(
            v is None or (isinstance(v, int | float) and not isinstance(v, bool)) for v in value
        )
    )
    if not ok:
        return ["range: debe ser [mínimo, máximo]; usa null si un extremo no tiene límite"]
    low, high = value
    if low is not None and high is not None and low >= high:
        return ["range: el mínimo debe ser menor que el máximo"]
    return []


def _check_relations(value) -> list[str]:
    if not isinstance(value, dict):
        return ["relations: debe ser un diccionario"]
    errors = [f"relations: clave desconocida {k!r}" for k in value if k not in RELATIONS]
    for k in RELATIONS:
        if k in value:
            errors += _check_list(f"relations.{k}", value[k])
    return errors


def validate(sheet: dict, *, expected_id: str | None = None) -> list[str]:
    """Comprueba una ficha y devuelve la lista de errores (vacía si está bien)."""
    if not isinstance(sheet, dict):
        return ["la ficha debe ser un diccionario YAML"]
    kind = sheet.get("kind", "metric")
    if kind not in KINDS:
        return [f"kind: {kind!r} no es válido; usa {' o '.join(KINDS)}"]
    required = REQUIRED if kind == "metric" else CONCEPT_REQUIRED
    errors = [f"falta el campo obligatorio {k!r}" for k in required if k not in sheet]
    errors += [f"campo desconocido {k!r} (¿errata?)" for k in sheet if k not in REQUIRED | OPTIONAL]

    for key, value in sheet.items():
        kind = REQUIRED.get(key) or OPTIONAL.get(key)
        if key == "kind":
            continue
        if kind == "multilingüe":
            errors += _check_multilingual(key, value)
        elif kind == "booleano" and not isinstance(value, bool):
            errors.append(f"{key}: debe ser true o false")
        elif kind == "texto" and not _is_text(value):
            errors.append(f"{key}: debe ser un texto no vacío")
        elif kind == "texto o nulo" and value is not None and not _is_text(value):
            errors.append(f"{key}: debe ser un texto o null")
        elif kind == "rango":
            errors += _check_range(value)
        elif kind == "relaciones":
            errors += _check_relations(value)

    if "id" in sheet:
        if not (_is_text(sheet["id"]) and _ID.match(sheet["id"])):
            errors.append("id: solo minúsculas, números y guiones bajos (p. ej. answer_relevancy)")
        elif expected_id is not None and sheet["id"] != expected_id:
            errors.append(f"id: es {sheet['id']!r} pero el fichero se llama {expected_id}.yaml")
    if "family" in sheet and sheet["family"] not in FAMILIES:
        errors.append(f"family: {sheet['family']!r} no es una familia (p. ej. 08_rag)")
    if "inputs" in sheet:
        errors += _check_list("inputs", sheet["inputs"], INPUTS)
    for key, allowed in (("needs", NEEDS), ("models", MODELS), ("tools", None)):
        if key in sheet:
            errors += _check_list(key, sheet[key], allowed)
    if "references" in sheet:
        errors += _check_list("references", sheet["references"])
        if isinstance(sheet["references"], list):
            errors += [
                f"references: {r!r} no es una URL"
                for r in sheet["references"]
                if isinstance(r, str) and not r.startswith(("https://", "http://"))
            ]

    # Coherencia entre `needs` y `models`: lo que corre en local tiene que estar declarado,
    # porque de ahí sale el aviso del laboratorio (D-064).
    needs = sheet.get("needs")
    models = sheet.get("models", [])
    if isinstance(needs, list) and isinstance(models, list):
        if "none" in needs and len(needs) > 1:
            errors.append("needs: 'none' no se combina con otras necesidades")
        local = NEEDS_A_MODEL.intersection(needs)
        if local and not models:
            errors.append(f"models: la métrica necesita {sorted(local)} pero no declara modelos")
        if models and not local:
            errors.append("models: declara modelos pero needs no incluye lm, embeddings ni nli")
    return errors


def load_metric(metric_id: str) -> dict:
    """Carga y valida `metrics/<id>.yaml`. Lanza MetricSheetError si no es válido."""
    path = metrics_dir() / f"{metric_id}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"No existe la ficha {path}")
    with open(path, encoding="utf-8") as f:
        sheet = yaml.safe_load(f)
    errors = validate(sheet, expected_id=metric_id)
    if errors:
        raise MetricSheetError(f"{path.name}:\n  - " + "\n  - ".join(errors))
    sheet.setdefault("kind", "metric")
    sheet.setdefault("models", [])
    return sheet


def all_metric_ids() -> list[str]:
    """Los ids de todas las fichas presentes en metrics/."""
    folder = metrics_dir()
    return sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []


def models_for(metric_id: str) -> list[LocalModel]:
    """Los modelos locales que usa una métrica, para el aviso del laboratorio."""
    return [MODELS[key] for key in load_metric(metric_id)["models"]]

"""Resultados de los laboratorios para la web (D-048).

Las fichas no escriben números a mano: cada laboratorio guarda sus cifras en
`web/src/data/results/<métrica>.json` y la ficha las muestra con el componente
`<Result>`. Si una ficha pide una cifra que no está, la web no compila.

    from evals4all.results import save_results

    save_results(
        "bleu",
        {"q01.paraphrase": 0.1832, "q01.good": 1.0},
        notebook="notebooks/02_lexicas/bleu.ipynb",
    )

El fichero sale siempre igual con los mismos datos (claves ordenadas y cifras
redondeadas), para que el CI pueda comprobar que está al día.
"""

import json
import math
import re
from pathlib import Path

from evals4all import data

DECIMALS = 4  # suficiente para las fichas y estable entre ejecuciones
_METRIC_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_KEY = re.compile(r"^[A-Za-z0-9_.\-]+$")


def results_dir() -> Path:
    """La carpeta de la web donde se guardan los resultados."""
    return data.root() / "web" / "src" / "data" / "results"


def _clean(key: str, value):
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(f"{key}: solo se guardan números o textos, no {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{key}: el valor {value} no es un número finito")
        return round(value, DECIMALS)
    return value


def render_results(metric_id: str, values: dict, *, notebook: str) -> str:
    """El contenido del JSON, sin escribirlo (para comprobar si está al día)."""
    if not _METRIC_ID.match(metric_id):
        raise ValueError(f"id de métrica no válido: {metric_id!r} (p. ej. answer_relevancy)")
    if not values:
        raise ValueError("No hay resultados que guardar")
    bad = [k for k in values if not isinstance(k, str) or not _KEY.match(k)]
    if bad:
        raise ValueError(f"Claves no válidas (letras, números, '.', '_' o '-'): {bad}")
    payload = {
        "metric": metric_id,
        "notebook": notebook,
        "values": {k: _clean(k, values[k]) for k in sorted(values)},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def save_results(metric_id: str, values: dict, *, notebook: str) -> Path:
    """Guarda las cifras de una métrica para la web y devuelve la ruta del fichero."""
    text = render_results(metric_id, values, notebook=notebook)
    path = results_dir() / f"{metric_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path

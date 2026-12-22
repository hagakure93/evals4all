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
redondeadas), para que el CI pueda comprobar que está al día. Los modelos en
float32 pueden variar en el quinto dígito entre procesadores, así que el CI
compara con tolerancia (`python -m evals4all.results check`, D-077).
"""

import json
import math
import re
import subprocess
import sys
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


# Tolerancia del CI (D-077): las fichas muestran 2 o 3 cifras; lo que cambia menos que esto
# es ruido de coma flotante entre procesadores, no un laboratorio desfasado.
REL_TOL = 1e-3
ABS_TOL = 1e-4


def results_drift(old: dict, new: dict) -> list[str]:
    """Las diferencias entre dos ficheros de resultados que no son ruido numérico.

    Textos y enteros tienen que coincidir; los decimales, dentro de REL_TOL o ABS_TOL.
    """
    problems = []
    for key in ("metric", "notebook"):
        if old.get(key) != new.get(key):
            problems.append(f"{key}: {old.get(key)!r} → {new.get(key)!r}")
    before, after = old.get("values", {}), new.get("values", {})
    for key in sorted(before.keys() - after.keys()):
        problems.append(f"{key}: ya no se calcula")
    for key in sorted(after.keys() - before.keys()):
        problems.append(f"{key}: es nueva ({after[key]!r})")
    for key in sorted(before.keys() & after.keys()):
        a, b = before[key], after[key]
        both_float = isinstance(a, float) or isinstance(b, float)
        numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (a, b))
        if numbers and both_float:
            if not math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                problems.append(f"{key}: {a} → {b}")
        elif a != b:
            problems.append(f"{key}: {a!r} → {b!r}")
    return problems


def check_against_git(ref: str = "HEAD") -> list[str]:
    """Compara los resultados de la carpeta con los de `ref` en git (lo que hace el CI)."""
    root = data.root()
    problems = []
    for path in sorted(results_dir().glob("*.json")):
        relative = path.relative_to(root).as_posix()
        shown = subprocess.run(
            ["git", "show", f"{ref}:{relative}"], cwd=root, capture_output=True, text=True
        )
        if shown.returncode != 0:
            problems.append(f"{relative}: no está en {ref} (¿falta añadirlo?)")
            continue
        drift = results_drift(json.loads(shown.stdout), json.loads(path.read_text("utf-8")))
        problems += [f"{relative} · {p}" for p in drift]
    return problems


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        sys.exit("Uso: python -m evals4all.results check")
    found = check_against_git()
    for line in found:
        print(line)
    if found:
        sys.exit("Resultados desfasados: vuelve a ejecutar esos laboratorios (D-048).")
    print("Resultados al día (con la tolerancia de D-077).")

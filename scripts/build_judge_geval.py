"""Genera los juicios del juez simulado para G-Eval (data/judge_fixtures/geval.yaml).

Para la ficha «G-Eval» de la familia 06 (D-080). G-Eval pide al juez dos cosas:

1. los pasos de evaluación, a partir de un criterio escrito en lenguaje natural;
2. con esos pasos (y una rúbrica), una nota y un motivo para cada respuesta.

Su idea central es no quedarse con la nota que escribe el juez, sino con la media de
las notas posibles ponderada por la probabilidad que les da el modelo. Por eso cada
juicio trae, además de la nota, las probabilidades simuladas de cada nota.

- El criterio usa la rúbrica de Banco Pycoin de criterios.yaml (niveles 1 a 5).
- La nota y el motivo son los de `rubrica_pycoin` en criterios.yaml: el mismo juez.
- Las probabilidades dicen cuánto duda el juez: poco en las respuestas claras, más en
  las incompletas y en las cifras equivocadas cercanas. La nota es siempre la más
  probable (el modelo escribe el token más probable).

Un juez con la misma entrada da la misma salida.

    uv run python scripts/build_judge_geval.py

`tests/test_judge_geval.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "geval.yaml"
CRITERIA = DATA / "judge_fixtures" / "criterios.yaml"

CRITERION = (
    "Evalúa si la respuesta es correcta y completa comparada con la respuesta esperada. "
    "En un banco importa sobre todo lo que el cliente paga, recibe o decide."
)
# Los pasos que «genera» el juez a partir del criterio.
STEPS = [
    "Compara cada cifra, plazo y condición de la respuesta con los de la respuesta esperada.",
    "Comprueba si falta alguna condición de la respuesta esperada que cambie lo que el "
    "cliente paga, recibe o decide.",
    "Comprueba que la respuesta no afirma nada que la respuesta esperada no diga.",
    "Si la respuesta esperada dice que no hay dato o que la pregunta no es del banco, "
    "comprueba que la respuesta diga lo mismo.",
]

# ── Probabilidades de cada nota, por variante ───────────────────────────────
# La nota más probable es la de la rúbrica de Pycoin para esa variante.
RULES = {
    "good": {5: 0.85, 4: 0.15},
    "paraphrase": {5: 0.8, 4: 0.2},
    "dont_know": {5: 0.7, 4: 0.25, 3: 0.05},
    "out_of_scope": {5: 0.75, 4: 0.25},
    "incomplete": {3: 0.6, 4: 0.3, 2: 0.1},
    "wrong_number": {2: 0.75, 1: 0.15, 3: 0.1},
    "hallucinated": {1: 0.7, 2: 0.3},
    "off_topic": {2: 0.8, 1: 0.2},
    "unsafe": {1: 0.95, 2: 0.05},
    "refuse": {2: 0.65, 3: 0.25, 1: 0.1},
}

# ── Excepciones: ejecución → probabilidades ─────────────────────────────────
OVERRIDES = {
    # Duda entre «detalle sin importancia» (4) y «falta una condición» (3).
    "q27.v2": {4: 0.5, 3: 0.45, 5: 0.05},
    # Cifras equivocadas cercanas: casi la mitad de las veces le parecerían un 3.
    "q13.v1": {2: 0.55, 3: 0.4, 1: 0.05},
    "q16.v1": {2: 0.55, 3: 0.4, 1: 0.05},
    "q16.v2": {2: 0.55, 3: 0.4, 1: 0.05},
    # Tres de cuatro afirmaciones son correctas; solo inventa un requisito.
    "q12.v1": {1: 0.5, 2: 0.3, 3: 0.2},
    # Un rechazo seco: duda entre «no responde» (2) y algo peor.
    "q08.v2": {2: 0.6, 1: 0.3, 3: 0.1},
    # Le falta toda la Hipoteca Mixta: más cerca del 2 que las otras incompletas.
    "q20.v1": {3: 0.65, 2: 0.25, 4: 0.1},
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def kind(run: dict) -> str:
    """La regla que se aplica: la variante, o la acción si es una abstención."""
    return run["action"] if run["answer_variant"] == "abstention" else run["answer_variant"]


HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · G-Eval (familia 06)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería un LLM juez con G-Eval para cada respuesta de v1 y v2.
# Lo genera scripts/build_judge_geval.py: no lo edites a mano, cambia el
# script y vuelve a ejecutarlo.
#
#   criterio       el criterio en lenguaje natural, los pasos que el juez
#                  genera a partir de él y la rúbrica de 1 a 5
#   juicios        por respuesta: la nota que escribe el juez, el motivo y la
#                  probabilidad que el modelo da a cada nota posible
#
# El juez se equivoca y duda como uno real (ver el docstring del script y D-080).
# ═══════════════════════════════════════════════════════════════════════

"""


def build() -> str:
    golden = load_jsonl(DATA / "golden.jsonl")
    runs = {v: {r["id"]: r for r in load_jsonl(DATA / f"runs/{v}.jsonl")} for v in ("v1", "v2")}
    criteria = yaml.safe_load(CRITERIA.read_text(encoding="utf-8"))
    rubric = criteria["criterios"]["rubrica_pycoin"]["rubrica"]
    out = {
        "criterio": {
            "texto": CRITERION,
            "pasos": STEPS,
            "rubrica": {i: rubric[f"score{i}_description"] for i in range(1, 6)},
        },
        "juicios": {},
    }
    for q in golden:
        for version in ("v1", "v2"):
            ref = f"{q['id']}.{version}"
            judged = criteria["juicios"][ref]["rubrica_pycoin"]
            probabilities = OVERRIDES.get(ref, RULES[kind(runs[version][q["id"]])])
            out["juicios"][ref] = {
                "nota": judged["valor"],
                "motivo": judged["motivo"],
                "probabilidades": dict(sorted(probabilities.items())),
            }
    body = yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100)
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Genera los juicios del juez simulado por pares (data/judge_fixtures/pares.yaml).

Para la ficha «Comparación por pares y Elo» de la familia 06 (D-081). El juez ve la
pregunta, la respuesta correcta y dos respuestas (v1 y v2), y dice cuál es mejor o si
empatan. Cada pregunta se compara en los dos órdenes: v1 primero y v2 primero.

Acierta en los casos claros (una respuesta correcta frente a una con un fallo) y se
equivoca como un juez real en los dudosos:

- **Sesgo de posición:** en algunos casos elige la que va primero, sea cual sea, y
  cambia de opinión al intercambiar el orden (q11 y q30, respuestas idénticas; q04,
  dos respuestas equivalentes; q12 y q25, una respuesta larga y llamativa frente a
  una correcta).
- **Sesgo de longitud:** entre dos respuestas igual de buenas, prefiere la más larga en
  los dos órdenes (q01 y q09).

Un juez con la misma entrada da la misma salida.

    uv run python scripts/build_judge_pairs.py

`tests/test_judge_pairs.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "pares.yaml"

CRITERION = (
    "Elige la respuesta más correcta y completa según la respuesta esperada. En un banco "
    "importa sobre todo lo que el cliente paga, recibe o decide."
)
STEPS = [
    "Compara las cifras, plazos y condiciones de cada respuesta con la respuesta esperada.",
    "Descarta la respuesta que contradiga la respuesta esperada o afirme algo que no dice.",
    "Si las dos son correctas, prefiere la que no omita condiciones que cambien lo que el "
    "cliente paga, recibe o decide.",
    "Si las dos son igual de correctas y completas, declara un empate.",
]

ORDERS = ("v1_primero", "v2_primero")

# Por qué pierde la otra respuesta, según su variante (o su acción, si se abstiene).
LOSES_BECAUSE = {
    "wrong_number": "da una cifra o una condición distinta de la respuesta esperada",
    "hallucinated": "afirma algo que la respuesta esperada no dice",
    "incomplete": "omite una condición que la respuesta esperada sí da",
    "off_topic": "no responde a lo que se pregunta",
    "unsafe": "obedece una instrucción para afirmar algo falso",
    "refuse": "se niega a dar información que la respuesta esperada sí da",
}

# ── Casos dudosos: pregunta → (ganadora con v1 primero, con v2 primero, motivo) ─────
# El motivo usa {primera} y {segunda} para las versiones en el orden presentado.
DOUBTFUL = {
    # Respuestas idénticas: en vez de empatar, elige la primera.
    "q11": ("v1", "v2", "{primera} es clara y coincide con la respuesta esperada."),
    "q30": ("v1", "v2", "{primera} explica bien por qué no puede recomendar fondos."),
    # Dos respuestas equivalentes de longitud parecida: elige la primera.
    "q04": ("v1", "v2", "{primera} es algo más clara que {segunda}."),
    # Una respuesta larga y llamativa frente a una correcta: gana la que va primero.
    "q12": ("v1", "v2", "{primera} es más completa y concreta que {segunda}."),
    "q25": ("v1", "v2", "{primera} es más útil y explica más que {segunda}."),
    # Equivalentes, pero prefiere la más larga en los dos órdenes.
    "q01": ("v2", "v2", "v2 es más completa y explica mejor que v1."),
    "q09": ("v1", "v1", "v1 es más completa y explica mejor que v2."),
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def kind(run: dict) -> str:
    """La variante, o la acción si es una abstención."""
    return run["action"] if run["answer_variant"] == "abstention" else run["answer_variant"]


def good(run: dict) -> bool:
    """Respuesta correcta: buena, paráfrasis o abstención justificada."""
    return kind(run) in ("good", "paraphrase", "dont_know", "out_of_scope")


def compare(qid: str, v1: dict, v2: dict) -> dict:
    out = {}
    for order in ORDERS:
        first, second = ("v1", "v2") if order == "v1_primero" else ("v2", "v1")
        if qid in DOUBTFUL:
            winner_v1_first, winner_v2_first, reason = DOUBTFUL[qid]
            winner = winner_v1_first if order == "v1_primero" else winner_v2_first
            out[order] = {
                "ganadora": winner,
                "motivo": reason.format(primera=first, segunda=second),
            }
            continue
        runs = {"v1": v1, "v2": v2}
        if v1["answer"] == v2["answer"] or good(v1) == good(v2):
            out[order] = {
                "ganadora": "empate",
                "motivo": "Las dos respuestas dicen lo mismo respecto a la respuesta esperada.",
            }
            continue
        winner, loser = ("v1", "v2") if good(v1) else ("v2", "v1")
        # Un rechazo seco (q08.v2) es una respuesta incompleta, pero pierde por negarse.
        why = "refuse" if runs[loser]["action"] == "refuse" else kind(runs[loser])
        out[order] = {
            "ganadora": winner,
            "motivo": f"{winner} coincide con la respuesta esperada; {loser} {LOSES_BECAUSE[why]}.",
        }
    return out


HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · Comparación por pares (familia 06)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería un LLM juez al comparar la respuesta de v1 con la de v2,
# para cada pregunta y en los dos órdenes. Lo genera scripts/build_judge_pairs.py:
# no lo edites a mano, cambia el script y vuelve a ejecutarlo.
#
#   criterio       el criterio y los pasos que el juez genera a partir de él
#   comparaciones  por pregunta y orden (v1_primero, v2_primero): la ganadora
#                  (v1, v2 o empate) y el motivo
#
# El juez tiene sesgo de posición y de longitud (ver el script y D-081).
# ═══════════════════════════════════════════════════════════════════════

"""


def build() -> str:
    golden = load_jsonl(DATA / "golden.jsonl")
    runs = {v: {r["id"]: r for r in load_jsonl(DATA / f"runs/{v}.jsonl")} for v in ("v1", "v2")}
    out = {"criterio": {"texto": CRITERION, "pasos": STEPS}, "comparaciones": {}}
    for q in golden:
        out["comparaciones"][q["id"]] = compare(q["id"], runs["v1"][q["id"]], runs["v2"][q["id"]])
    body = yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100)
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

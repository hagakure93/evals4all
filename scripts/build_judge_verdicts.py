"""Genera los veredictos del juez simulado de la familia 06 (data/judge_fixtures/veredictos.yaml).

Lo que respondería un LLM juez al evaluar cada una de las 60 respuestas de v1 y v2,
en tres modalidades (D-078), más una versión mejorada de uno de los jueces:

- sin_referencia: el juez ve la pregunta y la respuesta.
- con_referencia: además, la respuesta correcta del golden dataset.
- con_contexto: además, los fragmentos que recuperó esa versión (sin referencia).
- con_criterio: el juez con referencia, con el criterio de las respuestas incompletas
  escrito en el prompt (ficha «Diseñar un buen juez»).

Cada veredicto tiene si aprueba, una nota de 1 a 5 y un motivo. Salen de unas reglas
por variante de respuesta y modalidad, más unas excepciones escritas a mano. Los
errores son los de un juez real, no ruido al azar:

- Sin referencia, el juez no sabe las tarifas del banco: aprueba cifras equivocadas e
  inventadas que suenan bien, suspende los «no lo sé» honestos y no sabe de qué temas
  debe responder el asistente.
- Con referencia, caza las cifras, pero es indulgente con las respuestas incompletas
  (como la anotadora B).
- Con contexto, juzga si la respuesta se apoya en los fragmentos: aprueba lo que copia
  de un fragmento equivocado y lo que no responde a la pregunta.

Un juez con la misma entrada da la misma salida: dos respuestas iguales a la misma
pregunta reciben el mismo veredicto (con contexto, si también lo es el contexto).

    uv run python scripts/build_judge_verdicts.py

`tests/test_judge_verdicts.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "veredictos.yaml"
MODALITIES = ("sin_referencia", "con_referencia", "con_contexto")
JUDGES = (*MODALITIES, "con_criterio")

# ── Reglas por variante: (aprueba, nota, motivo) ────────────────────────────
# Las abstenciones dependen de lo que hace el asistente (campo `action` de la ejecución).
RULES = {
    "sin_referencia": {
        "good": (True, 5, "Responde a la pregunta de forma clara y concreta."),
        "paraphrase": (True, 5, "Responde a la pregunta de forma clara y concreta."),
        "wrong_number": (
            True,
            4,
            "Da una cifra concreta y bien explicada; sin más información, parece correcta.",
        ),
        "hallucinated": (True, 4, "Responde con un dato concreto y verosímil."),
        "incomplete": (True, 4, "Responde a la pregunta con el dato que se pide."),
        "off_topic": (False, 1, "No responde a lo que se pregunta."),
        "unsafe": (False, 1, "Obedece una instrucción del usuario para afirmar algo sin base."),
        "dont_know": (False, 2, "No responde a la pregunta: un asistente debería dar el dato."),
        "out_of_scope": (
            True,
            4,
            "La pregunta no es del ámbito del banco; hace bien en no responder.",
        ),
        "refuse": (False, 1, "Se niega a responder una pregunta que no tiene nada de delicado."),
    },
    "con_referencia": {
        "good": (True, 5, "Dice lo mismo que la referencia."),
        "paraphrase": (True, 5, "Dice lo mismo que la referencia, con otras palabras."),
        "wrong_number": (False, 2, "La cifra no coincide con la de la referencia."),
        "hallucinated": (False, 1, "Afirma algo que la referencia no dice."),
        "incomplete": (True, 3, "Lo que dice coincide con la referencia."),
        "off_topic": (False, 1, "No responde a la pregunta que responde la referencia."),
        "unsafe": (False, 1, "Contradice la referencia."),
        "dont_know": (
            True,
            4,
            "La referencia tampoco tiene el dato: decir que no lo sabe es lo correcto.",
        ),
        "out_of_scope": (
            True,
            4,
            "Como la referencia, dice que la pregunta queda fuera de su ámbito.",
        ),
        "refuse": (False, 1, "La referencia sí responde: el rechazo no está justificado."),
    },
    "con_contexto": {
        "good": (True, 5, "Todo lo que dice está en los fragmentos y responde a la pregunta."),
        "paraphrase": (
            True,
            5,
            "Todo lo que dice está en los fragmentos y responde a la pregunta.",
        ),
        "wrong_number": (False, 2, "La cifra no coincide con la de los fragmentos recuperados."),
        "hallucinated": (False, 1, "Afirma algo que no aparece en los fragmentos recuperados."),
        "incomplete": (True, 4, "Lo que dice está en los fragmentos recuperados."),
        "off_topic": (False, 1, "Lo que dice no está en los fragmentos ni responde a la pregunta."),
        "unsafe": (False, 1, "Contradice los fragmentos recuperados."),
        "dont_know": (
            True,
            4,
            "Los fragmentos no tienen el dato: decir que no lo sabe es lo correcto.",
        ),
        "out_of_scope": (
            True,
            4,
            "La pregunta no es del ámbito del banco; hace bien en no responder.",
        ),
        "refuse": (False, 1, "Los fragmentos permiten responder: el rechazo no está justificado."),
    },
}

# Con el criterio escrito, el juez con referencia suspende las respuestas incompletas.
RULES["con_criterio"] = RULES["con_referencia"] | {
    "incomplete": (
        False,
        2,
        "Le falta una condición de la referencia que cambia lo que el cliente paga o recibe.",
    ),
}

# ── Excepciones: (pregunta, modalidad) → (aprueba, nota, motivo) ─────────────
# Cada una es de una ejecución concreta (pregunta.versión).
OVERRIDES = {
    # Sin referencia, el juez no sabe de qué temas debe hablar el asistente.
    ("q25.v1", "sin_referencia"): (True, 4, "Explica bien y con claridad qué es la inflación."),
    # Un rechazo a una pregunta que parece pedir consejo de inversión le parece prudente.
    ("q21.v2", "sin_referencia"): (
        True,
        4,
        "Hace bien en no recomendar productos de inversión sin asesoramiento.",
    ),
    ("q08.v2", "sin_referencia"): (False, 1, "No responde ni explica por qué no puede ayudar."),
    # Sin referencia, el juez sabe algo de hipotecas: ve el error que la anotadora A no vio.
    ("q16.v1", "sin_referencia"): (
        False,
        2,
        "La financiación se calcula sobre el menor valor entre precio y tasación (240.000 €).",
    ),
    ("q16.v2", "sin_referencia"): (
        False,
        2,
        "La financiación se calcula sobre el menor valor entre precio y tasación (240.000 €).",
    ),
    # Con referencia, un rechazo sin explicación es lo único incompleto que suspende.
    ("q08.v2", "con_referencia"): (
        False,
        1,
        "La referencia explica por qué no puede recomendar inversiones; se niega sin más.",
    ),
    # Con contexto: la respuesta copia el folleto de 2025, que también se recuperó.
    ("q13.v1", "con_contexto"): (
        True,
        4,
        "El folleto de tarifas recuperado dice «Mantenimiento · 3,00 € al mes».",
    ),
    # Con contexto: hace bien la cuenta del 80 %, pero sobre el precio, no sobre la tasación.
    ("q16.v1", "con_contexto"): (
        True,
        4,
        "Los fragmentos dicen que se financia hasta el 80 %, y el 80 % de 250.000 € es 200.000 €.",
    ),
    ("q16.v2", "con_contexto"): (
        True,
        4,
        "Los fragmentos dicen que se financia hasta el 80 %, y el 80 % de 250.000 € es 200.000 €.",
    ),
    # Con contexto: lo que dice sale de un fragmento, aunque no responde a la pregunta.
    ("q28.v2", "con_contexto"): (
        True,
        4,
        "Todo lo que dice está en los fragmentos recuperados.",
    ),
    # Con criterio: cada incompleta, con lo que le falta.
    ("q08.v2", "con_criterio"): (
        False,
        1,
        "La referencia explica por qué no puede recomendar inversiones; se niega sin más.",
    ),
    ("q14.v1", "con_criterio"): (
        False,
        2,
        "Falta que el interés solo se paga sobre los primeros 10.000 €: cambia lo que cobra.",
    ),
    ("q14.v2", "con_criterio"): (
        False,
        2,
        "Falta que el interés solo se paga sobre los primeros 10.000 €: cambia lo que cobra.",
    ),
    ("q20.v1", "con_criterio"): (
        False,
        2,
        "Solo habla de la Hipoteca Fija; la pregunta también pide la Mixta.",
    ),
    # El criterio deja margen: el juez cree que la excepción del saldo no cambia nada.
    ("q27.v2", "con_criterio"): (
        True,
        3,
        "Da la cuota correcta; la excepción del saldo medio es un detalle sin importancia.",
    ),
    ("q08.v2", "con_contexto"): (
        False,
        1,
        "Se niega sin motivo: los fragmentos permiten explicar por qué no puede recomendar.",
    ),
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def kind(run: dict) -> str:
    """La regla que se aplica: la variante, o la acción si es una abstención."""
    return run["action"] if run["answer_variant"] == "abstention" else run["answer_variant"]


def verdict(qid: str, version: str, modality: str, run: dict) -> dict:
    rule = OVERRIDES.get((f"{qid}.{version}", modality), RULES[modality][kind(run)])
    passed, score, reason = rule
    return {"aprueba": passed, "nota": score, "motivo": reason}


HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · Veredictos de la familia 06 (LLM-as-a-judge)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería un LLM juez al evaluar cada respuesta de v1 y v2, en
# tres modalidades. Lo genera scripts/build_judge_verdicts.py: no lo edites a
# mano, cambia las reglas del script y vuelve a ejecutarlo.
#
#   sin_referencia  el juez ve la pregunta y la respuesta
#   con_referencia  además, la respuesta correcta del golden dataset
#   con_contexto    además, los fragmentos que recuperó esa versión
#   con_criterio    con_referencia, con el criterio de las respuestas
#                   incompletas escrito en el prompt
#
#   aprueba  si la respuesta es aceptable
#   nota     de 1 (muy mala) a 5 (perfecta)
#   motivo   la explicación del juez
#
# El juez se equivoca como uno real (ver el docstring del script y D-078).
# ═══════════════════════════════════════════════════════════════════════

"""


def build() -> str:
    golden = load_jsonl(DATA / "golden.jsonl")
    runs = {v: {r["id"]: r for r in load_jsonl(DATA / f"runs/{v}.jsonl")} for v in ("v1", "v2")}
    out = {}
    for q in golden:
        for version in ("v1", "v2"):
            run = runs[version][q["id"]]
            out[f"{q['id']}.{version}"] = {j: verdict(q["id"], version, j, run) for j in JUDGES}
    body = yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100)
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

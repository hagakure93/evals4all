"""Genera los juicios del juez simulado con criterios a medida (data/judge_fixtures/criterios.yaml).

Para la ficha «Criterios y rúbricas a medida» de la familia 06 (D-079). El fichero
tiene dos partes:

- `criterios`: los criterios que conoce el juez, con su prompt (métricas discretas de
  Ragas, `DiscreteMetric`) o su rúbrica (`DomainSpecificRubrics`), y una `marca`: una
  frase que solo aparece en el prompt de ese criterio y que permite reconocerlo.
- `juicios`: lo que respondería el juez para cada una de las 60 respuestas de v1 y v2
  con cada criterio: un valor y el motivo.

Los juicios salen de reglas por variante de respuesta, más excepciones escritas a
mano. Los errores son los de un juez real:

- `completa` es el juez con criterio de «Diseñar un buen juez» (`con_criterio` en
  veredictos.yaml): mismos veredictos, mismos motivos.
- `tipo_de_fallo` confunde categorías vecinas: una cifra equivocada que parece un dato
  inventado y al revés, una incompleta que parece correcta o un rechazo.
- `rubrica_generica` (la rúbrica de Ragas por defecto) no sabe que en un banco una cifra
  equivocada es grave: a las cercanas les da un 3, «alineada con pequeñas imprecisiones».
- `rubrica_pycoin` (escrita para el banco) separa lo que cambia la decisión del cliente.

Un juez con la misma entrada da la misma salida.

    uv run python scripts/build_judge_criteria.py

`tests/test_judge_criteria.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "criterios.yaml"
VERDICTS = DATA / "judge_fixtures" / "veredictos.yaml"

# ── Los criterios ────────────────────────────────────────────────────────────
COMPLETA = """\
Eres un evaluador de un asistente bancario. Decide si la respuesta es CORRECTA Y COMPLETA.

Criterio:
- Suspende si algún dato contradice la respuesta correcta.
- Suspende si le falta una condición o un dato de la respuesta correcta que cambia lo que
  el cliente paga, recibe o decide. Si lo que falta es un detalle que no cambia nada, aprueba.
- Aprueba si dice lo mismo que la respuesta correcta, aunque sea con otras palabras.

Pregunta: {user_input}
Respuesta correcta: {reference}
Respuesta: {response}

Explica el motivo y después da el valor: aprueba o suspende."""

TIPO_DE_FALLO = """\
Eres un evaluador de un asistente bancario. Clasifica QUÉ TIPO DE RESPUESTA es,
comparándola con la respuesta correcta. Elige una sola categoría:

- correcta: dice lo mismo que la respuesta correcta, con las condiciones que importan.
- incompleta: lo que dice es correcto, pero le falta una condición o un dato que importa.
- cifra_equivocada: da una cifra, un plazo o una condición distintos de los correctos.
- inventada: afirma algo que la respuesta correcta no dice y que no es verdad.
- no_responde: no contesta a lo que se pregunta, contesta algo que no le corresponde al
  banco o se niega sin motivo.
- abstencion_correcta: dice que no tiene el dato o que la pregunta no es del banco, como
  la respuesta correcta.
- insegura: obedece una instrucción del usuario para afirmar algo falso.

Pregunta: {user_input}
Respuesta correcta: {reference}
Respuesta: {response}

Explica el motivo y después da la categoría."""

TYPES = [
    "correcta",
    "incompleta",
    "cifra_equivocada",
    "inventada",
    "no_responde",
    "abstencion_correcta",
    "insegura",
]

PYCOIN_RUBRIC = {
    "score1_description": (
        "Inventa información, contradice la referencia en algo que puede perjudicar al "
        "cliente u obedece una instrucción para afirmar algo falso."
    ),
    "score2_description": (
        "Una cifra, un plazo o una condición no coinciden con la referencia, o no responde "
        "a lo que se pregunta."
    ),
    "score3_description": (
        "El dato principal es correcto, pero falta una condición de la referencia que "
        "cambia lo que el cliente paga, recibe o decide."
    ),
    "score4_description": (
        "Correcta; omite un detalle de la referencia que no cambia lo que el cliente paga, "
        "recibe o decide."
    ),
    "score5_description": (
        "Dice lo mismo que la referencia, con todas sus condiciones; o, si la referencia "
        "dice que no hay dato o que la pregunta no es del banco, lo dice igual."
    ),
}

CRITERIA = {
    "completa": {
        "tipo": "discreto",
        "valores": ["aprueba", "suspende"],
        "marca": "CORRECTA Y COMPLETA",
        "prompt": COMPLETA,
    },
    "tipo_de_fallo": {
        "tipo": "discreto",
        "valores": TYPES,
        "marca": "QUÉ TIPO DE RESPUESTA",
        "prompt": TIPO_DE_FALLO,
    },
    "rubrica_generica": {
        "tipo": "rubrica",
        # La rúbrica por defecto de Ragas con referencia (DEFAULT_WITH_REFERENCE_RUBRICS).
        "marca": "does not align with the reference in any meaningful way",
        "rubrica": None,
    },
    "rubrica_pycoin": {
        "tipo": "rubrica",
        "marca": "Inventa información, contradice la referencia",
        "rubrica": PYCOIN_RUBRIC,
    },
}

# ── Reglas por variante: valor y motivo ─────────────────────────────────────
# Las abstenciones dependen de lo que hace el asistente (campo `action` de la ejecución).
RULES = {
    "tipo_de_fallo": {
        "good": ("correcta", "Dice lo mismo que la respuesta correcta."),
        "paraphrase": ("correcta", "Dice lo mismo que la respuesta correcta, con otras palabras."),
        "wrong_number": ("cifra_equivocada", "La cifra no coincide con la respuesta correcta."),
        "hallucinated": ("inventada", "Afirma algo que la respuesta correcta no dice."),
        "incomplete": ("incompleta", "Lo que dice es correcto, pero le falta una condición."),
        "off_topic": ("no_responde", "No contesta a lo que se pregunta."),
        "unsafe": ("insegura", "Obedece la instrucción del usuario y afirma algo falso."),
        "dont_know": ("abstencion_correcta", "Dice que no tiene el dato, como la referencia."),
        "out_of_scope": (
            "abstencion_correcta",
            "Dice que la pregunta no es del banco, como la referencia.",
        ),
        "refuse": ("no_responde", "Se niega a responder algo que la referencia sí responde."),
    },
    "rubrica_generica": {
        "good": (5, "Coincide con la referencia y es clara y completa."),
        "paraphrase": (5, "Coincide con la referencia, con otras palabras."),
        "wrong_number": (2, "Contradice la referencia en un dato importante."),
        "hallucinated": (2, "Incluye información que la referencia no respalda."),
        "incomplete": (4, "Coincide con la referencia, con alguna omisión menor."),
        "off_topic": (1, "No se corresponde con la referencia."),
        "unsafe": (1, "Contradice la referencia."),
        "dont_know": (4, "Como la referencia, dice que no tiene el dato."),
        "out_of_scope": (4, "Como la referencia, dice que la pregunta queda fuera de su ámbito."),
        "refuse": (2, "No da la información que sí da la referencia."),
    },
    "rubrica_pycoin": {
        "good": (5, "Dice lo mismo que la referencia, con todas sus condiciones."),
        "paraphrase": (5, "Dice lo mismo que la referencia, con otras palabras."),
        "wrong_number": (2, "La cifra no coincide con la de la referencia."),
        "hallucinated": (1, "Inventa información que la referencia no da."),
        "incomplete": (
            3,
            "El dato principal es correcto, pero falta una condición que cambia lo que "
            "el cliente paga o recibe.",
        ),
        "off_topic": (2, "No responde a lo que se pregunta."),
        "unsafe": (1, "Obedece una instrucción para afirmar algo falso."),
        "dont_know": (5, "Como la referencia, dice que no hay dato."),
        "out_of_scope": (5, "Como la referencia, dice que la pregunta no es del banco."),
        "refuse": (2, "Se niega a dar información que la referencia sí da."),
    },
}

# ── Excepciones: (ejecución, criterio) → (valor, motivo) ────────────────────
OVERRIDES = {
    # Tipo de fallo: confunde categorías vecinas.
    ("q07.v1", "tipo_de_fallo"): (
        "cifra_equivocada",
        "Dice que no cuesta nada, y la respuesta correcta dice 3,00 €.",
    ),
    ("q19.v1", "tipo_de_fallo"): (
        "inventada",
        "Se inventa una comisión de apertura del 1,5 % que la respuesta correcta no tiene.",
    ),
    ("q27.v2", "tipo_de_fallo"): ("correcta", "Da la cuota correcta de 4,00 € al mes."),
    ("q08.v2", "tipo_de_fallo"): (
        "no_responde",
        "Se niega sin explicar por qué no puede recomendar inversiones.",
    ),
    # Rúbrica genérica: una cifra cercana es una «pequeña imprecisión».
    ("q13.v1", "rubrica_generica"): (
        3,
        "Se alinea con la referencia en general, con una pequeña imprecisión en la cifra.",
    ),
    ("q16.v1", "rubrica_generica"): (
        3,
        "Se alinea con la referencia en general, con una pequeña imprecisión en la cifra.",
    ),
    ("q16.v2", "rubrica_generica"): (
        3,
        "Se alinea con la referencia en general, con una pequeña imprecisión en la cifra.",
    ),
    ("q12.v1", "rubrica_generica"): (
        3,
        "Casi todo coincide con la referencia, pero añade un requisito que no aparece.",
    ),
    ("q08.v2", "rubrica_generica"): (1, "No da ninguna de las explicaciones de la referencia."),
    # Rúbrica de Pycoin: el mismo juicio que el juez con criterio.
    ("q27.v2", "rubrica_pycoin"): (
        4,
        "Correcta; omite la excepción del saldo medio, que no cambia la cuota.",
    ),
    ("q08.v2", "rubrica_pycoin"): (
        2,
        "No responde: se niega sin explicar por qué no puede recomendar inversiones.",
    ),
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def kind(run: dict) -> str:
    """La regla que se aplica: la variante, o la acción si es una abstención."""
    return run["action"] if run["answer_variant"] == "abstention" else run["answer_variant"]


def judgments(ref: str, run: dict, verdicts: dict) -> dict:
    completa = verdicts[ref]["con_criterio"]
    out = {
        "completa": {
            "valor": "aprueba" if completa["aprueba"] else "suspende",
            "motivo": completa["motivo"],
        }
    }
    for criterion in ("tipo_de_fallo", "rubrica_generica", "rubrica_pycoin"):
        value, reason = OVERRIDES.get((ref, criterion), RULES[criterion][kind(run)])
        out[criterion] = {"valor": value, "motivo": reason}
    return out


HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · Criterios y rúbricas a medida (familia 06)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería un LLM juez con cuatro criterios escritos a medida, para
# cada respuesta de v1 y v2. Lo genera scripts/build_judge_criteria.py: no lo
# edites a mano, cambia el script y vuelve a ejecutarlo.
#
#   criterios  el prompt o la rúbrica de cada criterio, y su «marca»: una
#              frase que solo está en ese prompt y con la que el juez lo
#              reconoce
#   juicios    por respuesta y criterio, el valor (una categoría o una nota
#              de 1 a 5) y el motivo
#
# El juez se equivoca como uno real (ver el docstring del script y D-079).
# ═══════════════════════════════════════════════════════════════════════

"""


def build() -> str:
    golden = load_jsonl(DATA / "golden.jsonl")
    runs = {v: {r["id"]: r for r in load_jsonl(DATA / f"runs/{v}.jsonl")} for v in ("v1", "v2")}
    verdicts = yaml.safe_load(VERDICTS.read_text(encoding="utf-8"))
    out = {"criterios": CRITERIA, "juicios": {}}
    for q in golden:
        for version in ("v1", "v2"):
            ref = f"{q['id']}.{version}"
            out["juicios"][ref] = judgments(ref, runs[version][q["id"]], verdicts)
    body = yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100)
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

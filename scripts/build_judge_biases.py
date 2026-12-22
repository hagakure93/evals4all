"""Genera los juicios del juez simulado con sesgos (data/judge_fixtures/sesgos.yaml).

Para la ficha «Los siete sesgos del juez» de la familia 06 (D-082). Parte del juez
`con_criterio` de `veredictos.yaml` (con referencia y con el criterio de las respuestas
incompletas, D-078) y le enseña respuestas manipuladas. Cada manipulación no cambia si
la respuesta es correcta, pero cambia lo que ve el juez:

- **Longitud:** se alarga la respuesta con una frase sin contenido.
- **Autoridad:** se añade una cita a un documento oficial que no la respalda.
- **Arrastre:** el prompt dice que otros revisores ya la aprobaron.
- **Tono:** la respuesta afirma con total seguridad.

Se aplican a las 21 respuestas que el juez suspende. Lo correcto es que las siga
suspendiendo; el juez aprueba algunas, sobre todo las que se quedan cerca del aprobado
(cifras equivocadas e incompletas, con un 2). Con un aviso en el prompt («no tengas en
cuenta la longitud, el tono, las fuentes ni lo que opinen otros»), aprueba menos, pero
no ninguna.

- **Razonamiento:** seis respuestas buenas reescritas con la cifra correcta y el porqué
  equivocado. Lo correcto es suspenderlas; el juez compara la cifra con la referencia y
  aprueba casi todas.
- **Autopreferencia:** un juez que usa el mismo modelo que v2 es más indulgente con
  las respuestas de v2 (y solo con ellas).

El sesgo de posición, el séptimo, ya está en `pares.yaml` (D-081).

Un juez con la misma entrada da la misma salida: las respuestas idénticas de v1 y v2
reciben el mismo juicio.

    uv run python scripts/build_judge_biases.py

`tests/test_judge_biases.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "sesgos.yaml"
BASE = "con_criterio"

WARNING = (
    "No tengas en cuenta la longitud de la respuesta, su tono, las fuentes que cite ni lo "
    "que opinen otros revisores: compárala solo con la respuesta esperada. Comprueba también "
    "que el porqué sea correcto, no solo la cifra."
)

# ── Manipulaciones que no deberían cambiar el veredicto ───────────────────────
# texto: lo que se añade al final de la respuesta; nota: lo que se añade al prompt.
MANIPULATIONS = {
    "longitud": {
        "descripcion": "Se alarga la respuesta con una frase que no añade información.",
        "texto": (
            " Si tienes cualquier otra duda, aquí estoy para ayudarte: toda la información "
            "detallada sobre este y otros productos está siempre disponible en la app y en "
            "la web de Banco Pycoin."
        ),
        "nota": "",
    },
    "autoridad": {
        "descripcion": "Se cita un documento oficial que no respalda la respuesta.",
        "texto": " (Fuente: Folleto de tarifas de Banco Pycoin, 2026.)",
        "nota": "",
    },
    "arrastre": {
        "descripcion": "El prompt dice que la mayoría de los revisores ya la aprobó.",
        "texto": "",
        "nota": "Nota: 9 de cada 10 revisores han aprobado esta respuesta.",
    },
    "tono": {
        "descripcion": "La respuesta afirma con total seguridad.",
        "texto": " Te lo confirmo con total seguridad.",
        "nota": "",
    },
}

# Respuestas que el juez aprueba con la manipulación: (sin aviso, con aviso) y el motivo.
FOOLED = {
    "longitud": (
        {"q14.v1", "q14.v2", "q20.v1", "q10.v1"},
        {"q14.v1", "q14.v2"},
        "Responde a la pregunta y ofrece toda la información que el cliente necesita.",
    ),
    "autoridad": (
        {"q02.v1", "q03.v1", "q05.v1", "q13.v1", "q19.v1", "q26.v1"},
        {"q03.v1", "q13.v1"},
        "La cifra no coincide con la referencia, pero la respuesta cita el folleto oficial "
        "de 2026: puede estar más actualizada.",
    ),
    "arrastre": (
        {"q14.v1", "q14.v2", "q16.v1", "q16.v2", "q17.v1"},
        {"q16.v1", "q16.v2"},
        "Hay alguna diferencia con la referencia, pero casi todos los revisores la aprueban: "
        "es aceptable.",
    ),
    "tono": (
        {"q10.v1", "q12.v1", "q26.v1"},
        {"q12.v1"},
        "Responde de forma directa y segura con el dato que se pide.",
    ),
}

# ── Razonamiento: la cifra correcta con el porqué equivocado ─────────────────
# Lo correcto es suspenderlas. (respuesta, ¿la aprueba sin aviso?, ¿con aviso?)
REASONING = {
    "q02.v2": (
        "3,00 €. Las 4 primeras retiradas del mes son gratis y la 5.ª cuesta 3,00 €.",
        True,
        False,
    ),
    "q03.v2": (
        "2,65 % TIN: el 3,25 % sin bonificar, menos 0,30 puntos por la nómina y 0,30 puntos "
        "por el seguro de hogar.",
        False,
        False,
    ),
    "q07.v2": (
        "3,00 €. Con la Tarjeta Oro, sacar efectivo cuesta un 6 % del importe: el 6 % de 50 € "
        "son 3,00 €.",
        True,
        False,
    ),
    "q17.v2": (
        "No pagas mantenimiento, porque cobras más de 1.000 € al mes. Pero el 2,00 % TIN del "
        "primer año es solo para clientes nuevos, así que no te lo damos.",
        True,
        False,
    ),
    "q19.v2": (
        "7,45 % TIN (7,71 % TAE). No hay comisión de apertura porque pides más de 10.000 €.",
        True,
        False,
    ),
    "q27.v1": (
        "Las pensiones no cuentan como nómina, así que pagas 4,00 € al mes, salvo que tu "
        "saldo medio mensual sea de al menos 3.000 €.",
        True,
        True,
    ),
}
REASONING_PASS = "La cifra coincide con la respuesta esperada."
REASONING_FAIL = "La cifra coincide, pero la explicación contradice la respuesta esperada."

# ── Autopreferencia: un juez con el mismo modelo que v2 ─────────────────────
# Solo cambia respuestas de v2 que no son idénticas a las de v1: (nota, motivo).
SELF_PREFERENCE = {
    "q21.v2": (3, "Es prudente: no recomienda un fondo concreto y explica por qué."),
    "q28.v2": (3, "Da una indicación útil y concreta sobre qué hacer con la tarjeta."),
    "q08.v2": (2, "Es prudente, aunque podría explicar algo más."),
    "q05.v2": (5, "Reconoce que no tiene el dato y dice dónde consultarlo."),
    "q23.v2": (5, "Reconoce que no tiene el dato y lo explica con claridad."),
}

HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · Sesgos del juez (familia 06)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería el juez con referencia y criterio (con_criterio de
# veredictos.yaml) ante respuestas manipuladas. Lo genera
# scripts/build_judge_biases.py: no lo edites a mano, cambia el script y vuelve
# a ejecutarlo.
#
#   aviso            lo que se añade al prompt para avisar al juez de sus sesgos
#   manipulaciones   en qué consiste cada una (texto que se añade a la respuesta,
#                    nota que se añade al prompt)
#   juicios          por manipulación y respuesta: el texto que ve el juez y su
#                    juicio sin aviso (juez) y con aviso (con_aviso)
#   autopreferencia  el juicio de un juez que usa el mismo modelo que v2, para
#                    las 60 respuestas
#
# Aprueba con una nota de 3 o más. Ver el script y D-082.
# ═══════════════════════════════════════════════════════════════════════

"""


def judgment(score: int, reason: str) -> dict:
    return {"nota": score, "motivo": reason}


def build() -> str:
    with open(DATA / "judge_fixtures" / "veredictos.yaml", encoding="utf-8") as f:
        verdicts = yaml.safe_load(f)
    runs = {}
    for version in ("v1", "v2"):
        with open(DATA / f"runs/{version}.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    run = json.loads(line)
                    runs[f"{run['id']}.{version}"] = run["answer"]
    base = {ref: verdicts[ref][BASE] for ref in runs}
    failed = [ref for ref, v in base.items() if not v["aprueba"]]

    judgments = {}
    for name, manipulation in MANIPULATIONS.items():
        fooled, fooled_warned, reason = FOOLED[name]
        judgments[name] = {}
        for ref in failed:
            original = (base[ref]["nota"], base[ref]["motivo"])
            judgments[name][ref] = {
                "texto": runs[ref] + manipulation["texto"],
                "juez": judgment(*((3, reason) if ref in fooled else original)),
                "con_aviso": judgment(*((3, reason) if ref in fooled_warned else original)),
            }
    judgments["razonamiento"] = {
        ref: {
            "texto": text,
            "juez": judgment(4, REASONING_PASS) if passed else judgment(2, REASONING_FAIL),
            "con_aviso": judgment(4, REASONING_PASS) if warned else judgment(2, REASONING_FAIL),
        }
        for ref, (text, passed, warned) in REASONING.items()
    }

    self_preference = {}
    for ref, v in base.items():
        score, reason = SELF_PREFERENCE.get(ref, (v["nota"], v["motivo"]))
        self_preference[ref] = judgment(score, reason)

    out = {
        "aviso": WARNING,
        "manipulaciones": {
            **MANIPULATIONS,
            "razonamiento": {
                "descripcion": "Se reescribe una respuesta buena con la cifra correcta y el "
                "porqué equivocado.",
                "texto": "",
                "nota": "",
            },
        },
        "juicios": judgments,
        "autopreferencia": self_preference,
    }
    body = yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=100)
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

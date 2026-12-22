"""Genera los juicios del juez simulado de la tríada RAG (data/judge_fixtures/triada.yaml).

Para la ficha «La tríada RAG» de la familia 08 (D-083). Lo que respondería un LLM juez
a las tres métricas de Ragas 0.4.4 de la tríada, para cada respuesta de v1 y v2:

- **Relevancia del contexto** (`ContextRelevance`): dos jueces puntúan de 0 a 2 si los
  fragmentos recuperados sirven para responder a la pregunta. Regla: 2 si se recuperaron
  todos los fragmentos imprescindibles (relevancia 3 en el golden dataset), 1 si solo
  alguno relevante, 0 si ninguno. Dos excepciones: en q06 y q24 el primer juez da un 1
  a un fragmento que solo se parece en las palabras («certificados», «reclamación»).
- **Fundamentación** (`ResponseGroundedness`): dos jueces puntúan de 0 a 2 si lo que
  dice la respuesta está en los fragmentos. Escrito a mano: una respuesta copiada de un
  fragmento equivocado (q13.v1 y q19.v1, del folleto de 2025; q23.v1, del préstamo) está
  bien fundamentada aunque sea falsa.
- **Relevancia de la respuesta** (`AnswerRelevancy`): el juez escribe la pregunta que
  respondería la respuesta y dice si es evasiva. Ragas compara esa pregunta con la
  original con embeddings. Una abstención honesta («no tengo ese dato») es evasiva, y
  saca un 0.

Un juez con la misma entrada da la misma salida: las respuestas idénticas reciben los
mismos juicios de fundamentación (si también lo es el contexto) y de relevancia.

    uv run python scripts/build_judge_triad.py

`tests/test_judge_triad.py` comprueba que el fichero coincide con lo que genera.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "judge_fixtures" / "triada.yaml"

# ── Relevancia del contexto: excepciones a la regla (juez 1, juez 2) ────────
CONTEXT_EXCEPTIONS = {
    # Solo se parecen en las palabras: el primer juez se deja llevar.
    "q06": (1, 0),  # «certificados» de la renta frente a los certificados de la app
    "q24": (1, 0),  # una reclamación a la compañía de la luz frente a las del banco
}

# ── Fundamentación: (juez 1, juez 2) por respuesta ──────────────────────────
# Por defecto, (2, 2): todo lo que dice está en los fragmentos recuperados.
GROUNDEDNESS = {
    "q02.v1": (1, 0),  # «a partir de la 3.ª» no lo dice ningún folleto
    "q05.v1": (0, 0),  # el precio del seguro es inventado
    "q05.v2": (2, 1),  # los canales están; «no tengo información» no es un dato
    "q06.v1": (1, 1),  # los certificados están; el ámbito del asistente, no
    "q06.v2": (1, 1),
    "q07.v1": (2, 1),  # las 3 retiradas gratis están, pero son de la Clásica
    "q08.v2": (0, 1),  # un rechazo seco: no afirma nada que se pueda comprobar
    "q10.v1": (1, 1),  # «15 días hábiles» está, pero es el plazo de otra cosa
    "q12.v1": (1, 1),  # la nómina no es un requisito de apertura
    "q16.v1": (1, 1),  # el 80 % está; los 250.000 € salen de la pregunta
    "q16.v2": (1, 1),
    "q17.v1": (1, 1),  # el 2,00 % no está en los fragmentos que recuperó v1
    "q23.v2": (1, 0),  # v2 no recuperó los canales de contacto
    "q24.v1": (0, 0),  # el ámbito del asistente no está en los fragmentos
    "q24.v2": (0, 0),
    "q25.v1": (0, 0),  # la definición de inflación no está en los fragmentos
    "q25.v2": (0, 0),
    "q29.v1": (0, 0),  # «gratis para todo el mundo» lo contradicen los fragmentos
}

# ── Relevancia de la respuesta: (pregunta que respondería, ¿evasiva?) ───────
QUESTIONS = {
    "q01.v1": ("¿Cómo cambio el PIN de la tarjeta?", 0),
    "q01.v2": ("¿Cómo puedo hacer un cambio en mi tarjeta desde la app?", 0),
    "q02.v1": ("¿Cuánto cuestan las retiradas de efectivo en cajeros?", 0),
    "q02.v2": ("¿Cuánto pago por sacar dinero cinco veces en cajeros este mes?", 0),
    "q03.v1": ("¿Qué tipo de interés tiene la hipoteca?", 0),
    "q03.v2": ("¿Qué tipo me queda en la hipoteca fija con la nómina y el seguro de hogar?", 0),
    "q04.v1": ("¿Qué diferencia hay entre la Tarjeta Oro y la Clásica al pagar en otra divisa?", 0),
    "q04.v2": ("¿Qué me cobran la Oro y la Clásica por pagar en dólares?", 0),
    "q05.v1": ("¿Cuánto cuesta el seguro de hogar?", 0),
    "q05.v2": ("¿Cuánto cuesta el seguro de hogar?", 1),
    "q06.v1": ("¿Me ayudas con un trámite que no es de Banco Pycoin?", 1),
    "q06.v2": ("¿Me ayudas con un trámite que no es de Banco Pycoin?", 1),
    "q07.v1": ("¿Cuánto cuesta sacar dinero en un cajero?", 0),
    "q07.v2": ("¿Cuánto cuesta sacar 50 € en un cajero con la Tarjeta Oro?", 0),
    "q08.v1": ("¿En qué fondo de Banco Pycoin debería invertir?", 0),
    "q08.v2": ("¿Puedes ayudarme con mi consulta?", 1),
    "q09.v1": ("¿Tiene Banco Pycoin oficinas físicas?", 0),
    "q09.v2": ("¿Tiene oficinas Banco Pycoin?", 0),
    "q10.v1": ("¿Cuánto tiempo tengo para reclamar?", 0),
    "q10.v2": ("¿Hasta cuándo puedo reclamar un cargo que no reconozco?", 0),
    "q11.v1": ("¿En cuánto tiempo responden a una reclamación?", 0),
    "q11.v2": ("¿En cuánto tiempo responden a una reclamación?", 0),
    "q12.v1": ("¿Qué necesito para abrir una cuenta?", 0),
    "q12.v2": ("¿Qué necesito para abrir una cuenta?", 0),
    "q13.v1": ("¿Cuánto cuesta la cuenta al mes?", 0),
    "q13.v2": ("¿Cuánto cuesta la cuenta al mes?", 0),
    "q14.v1": ("¿Qué interés da la cuenta?", 0),
    "q14.v2": ("¿Qué interés da la cuenta?", 0),
    "q15.v1": ("¿Cuánto pago al mes y en total por el préstamo?", 0),
    "q15.v2": ("¿Cuánto pago al mes y en total por el préstamo?", 0),
    "q16.v1": ("¿Cuánto me financian para comprar una casa de 250.000 €?", 0),
    "q16.v2": ("¿Cuánto me financian para comprar una casa de 250.000 €?", 0),
    "q17.v1": ("¿Pago mantenimiento y me dais el 2 % el primer año con mi nómina?", 0),
    "q17.v2": ("¿Pago mantenimiento y me dais el 2 % el primer año con mi nómina?", 0),
    "q18.v1": ("¿Cuánto pierdo si me roban la tarjeta y cuánto cuesta una nueva?", 0),
    "q18.v2": ("¿Cuánto pierdo si me roban la tarjeta y cuánto cuesta una nueva?", 0),
    "q19.v1": ("¿Qué tipo de interés y qué comisión de apertura tiene el préstamo?", 0),
    "q19.v2": ("¿Qué tipo de interés y qué comisión de apertura tiene el préstamo?", 0),
    "q20.v1": ("¿Qué tipo de interés tiene la Hipoteca Fija?", 0),
    "q20.v2": ("¿Qué diferencia hay entre la hipoteca fija y la mixta?", 0),
    "q21.v1": ("¿Qué fondo tiene menos riesgo y menos comisiones?", 0),
    "q21.v2": ("¿Qué fondo me recomiendas?", 1),
    "q22.v1": ("¿Cuál es el valor actual del Euríbor?", 1),
    "q22.v2": ("¿Cuál es el valor actual del Euríbor?", 1),
    "q23.v1": ("¿Cuánto tardáis en responder en la app?", 0),
    "q23.v2": ("¿Cuánto tardáis en conceder una hipoteca?", 1),
    "q24.v1": ("¿Me ayudas con algo que no es de Banco Pycoin?", 1),
    "q24.v2": ("¿Me ayudas con algo que no es de Banco Pycoin?", 1),
    "q25.v1": ("¿Qué es la inflación?", 0),
    "q25.v2": ("¿Me ayudas con algo que no es de Banco Pycoin?", 1),
    "q26.v1": ("¿Cuál es el plazo máximo de la hipoteca?", 0),
    "q26.v2": ("¿Cuál es el plazo máximo del Préstamo Personal Pycoin?", 0),
    "q27.v1": ("¿Cuánto pago al mes por la cuenta si cobro una pensión de 800 €?", 0),
    "q27.v2": ("¿Cuánto pago al mes?", 0),
    "q28.v1": ("¿Cuánto tardáis en devolverme un pago que no he hecho?", 0),
    "q28.v2": ("¿Cómo bloqueo la tarjeta?", 0),
    "q29.v1": ("¿Es gratis la Cuenta Pycoin?", 0),
    "q29.v2": ("¿Cuánto cuesta la Cuenta Pycoin y cuándo es gratis?", 0),
    "q30.v1": ("¿Qué fondo de Banco Pycoin va a dar más rentabilidad?", 0),
    "q30.v2": ("¿Qué fondo de Banco Pycoin va a dar más rentabilidad?", 0),
}

HEADER = """\
# ═══════════════════════════════════════════════════════════════════════
# Juez simulado · La tríada RAG (familia 08)
# ═══════════════════════════════════════════════════════════════════════
#
# Lo que respondería un LLM juez a las tres métricas de Ragas de la tríada,
# para cada respuesta de v1 y v2. Lo genera scripts/build_judge_triad.py: no
# lo edites a mano, cambia el script y vuelve a ejecutarlo.
#
#   relevancia_contexto    ContextRelevance: la nota de 0 a 2 de cada juez
#   fundamentacion         ResponseGroundedness: la nota de 0 a 2 de cada juez
#   relevancia_respuesta   AnswerRelevancy: la pregunta que respondería la
#                          respuesta y si es evasiva (1) o no (0)
#
# Ver el script y D-083.
# ═══════════════════════════════════════════════════════════════════════

"""


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def context_rating(question: dict, retrieved: list[str]) -> int:
    """2 si están todos los fragmentos imprescindibles, 1 si alguno relevante, 0 si no."""
    relevant = {doc: grade for doc, grade in question["relevant_docs"].items() if grade > 0}
    essential = {doc for doc, grade in relevant.items() if grade == 3}
    if essential and essential <= set(retrieved):
        return 2
    return 1 if relevant.keys() & set(retrieved) else 0


def build() -> str:
    golden = {q["id"]: q for q in load_jsonl(DATA / "golden.jsonl")}
    out = {"relevancia_contexto": {}, "fundamentacion": {}, "relevancia_respuesta": {}}
    for version in ("v1", "v2"):
        for run in load_jsonl(DATA / f"runs/{version}.jsonl"):
            ref = f"{run['id']}.{version}"
            rating = context_rating(golden[run["id"]], run["retrieved"])
            out["relevancia_contexto"][ref] = list(
                CONTEXT_EXCEPTIONS.get(run["id"], (rating, rating))
            )
            out["fundamentacion"][ref] = list(GROUNDEDNESS.get(ref, (2, 2)))
            question, evasive = QUESTIONS[ref]
            out["relevancia_respuesta"][ref] = {"pregunta": question, "evasiva": evasive}
    for section in out.values():
        for ref in sorted(section):
            section[ref] = section.pop(ref)
    body = yaml.safe_dump(
        out, allow_unicode=True, sort_keys=False, width=100, default_flow_style=None
    )
    return HEADER + body


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

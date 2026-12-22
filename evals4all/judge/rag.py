"""Juez simulado de la familia RAG a partir de la capa común de hechos (D-083).

Los juicios salen de `data/judge_fixtures/rag_hechos.yaml` (`evals4all.judge.rag_facts`)
con una regla por paso, más unas pocas excepciones escritas a mano: los errores típicos de
un juez real. Responde a estas métricas de Ragas 0.4.4:

- Context Precision, con referencia (`ContextPrecisionWithReference`, alias
  `ContextPrecision`) y sin ella (`ContextPrecisionWithoutReference`, alias
  `ContextUtilization`): con referencia, un fragmento sirve si respalda alguna afirmación
  de la referencia; sin ella, si respalda alguna de la respuesta. Ragas pregunta por cada
  fragmento por separado.
- Context Recall (`ContextRecall`): cada afirmación de la referencia se atribuye al
  contexto si la respalda alguno de los fragmentos recuperados.
- Context Entity Recall (`ContextEntityRecall`): las entidades de la referencia y las del
  contexto recuperado, escritas a mano en `data/judge_fixtures/rag_entidades.yaml`.

El caso se reconoce por la pregunta, los fragmentos (tal como los da `data.context`) y la
referencia o una de las 60 respuestas.

    from evals4all.judge.rag import RagJudge

    judge = RagJudge.from_fixtures()
    ContextPrecision(llm=judge.ragas_llm())
"""

import json

from evals4all import data
from evals4all.judge.criteria import _openai_response
from evals4all.judge.rag_facts import Entities, Facts, load_entities, load_facts
from evals4all.judge.simulated import JudgeCall, MissingFixture, SimulatedJudge, UnknownStep
from evals4all.judge.triad import _case

STEPS = {
    "Structured output for context precision evaluation.": "ContextPrecision",
    "Structured output for context recall classifications.": "ContextRecall",
    "Structured output for entity extraction.": "ContextEntityRecall",
}

# Errores del juez en Context Precision: (pregunta o respuesta, fragmento) → (veredicto, motivo).
# Con referencia, la clave es la pregunta ("q03"); sin referencia, la respuesta ("q07.v1").
PRECISION_EXCEPTIONS = {
    # Generoso: da por útil un fragmento que habla del tema aunque no respalde nada.
    ("q03", "hipotecas#1"): (
        1,
        "El fragmento describe la hipoteca por la que se pregunta.",
    ),
    ("q20", "hipotecas#2"): (
        1,
        "El fragmento explica las bonificaciones que menciona la respuesta.",
    ),
    ("q07.v1", "folleto_tarifas_2025#2"): (
        1,
        "El fragmento habla de retiradas gratis en cajeros, como la respuesta.",
    ),
    # Se le escapa: la pregunta tiene dos partes y solo mira la primera (el robo).
    ("q18", "folleto_tarifas_2026#3"): (
        0,
        "El fragmento da las tarifas de la Tarjeta Oro, pero no dice nada del robo.",
    ),
}

# Errores del juez en Context Recall: (pregunta, afirmación de la referencia) → (atribuida, motivo).
RECALL_EXCEPTIONS = {
    # Estricto con las cuentas: no atribuye una cifra que el contexto no escribe tal cual.
    ("q03", 3): (0, "El contexto no da un tipo del 2,65 %."),
    ("q16", 2): (0, "El contexto no menciona 192.000 €."),
    # Generoso: da por buena una afirmación sobre lo que la documentación no dice.
    ("q22", 0): (1, "El contexto habla del Euríbor y no da su valor actual."),
}


def _chunk_id(text: str) -> str:
    for chunk_id, chunk in data.corpus().items():
        if chunk.as_context() == text:
            return chunk_id
    raise MissingFixture(
        "El fragmento no es del corpus. El juez simulado reconoce los fragmentos tal como "
        "los da data.context(qid, versión)."
    )


class RagJudge(SimulatedJudge):
    """Juez de la familia RAG. Guarda cada llamada en `calls`; `last_prompt()` da el último."""

    def __init__(self, facts: Facts, entities: Entities):
        self.facts = facts
        self.entities = entities
        self.calls: list[JudgeCall] = []
        self._last = None

    @classmethod
    def from_fixtures(cls, name: str = "rag_hechos") -> "RagJudge":
        if name != "rag_hechos":
            raise ValueError("El juez de RAG solo lee rag_hechos.yaml")
        return cls(load_facts(), load_entities())

    # ─── Context Precision ────────────────────────────────────────────────

    def _qid(self, question: str) -> str:
        for q in data.golden():
            if q.question == question:
                return q.id
        raise MissingFixture("La pregunta no es del dataset dorado.")

    def precision_verdict(self, case: str, chunk_id: str) -> tuple[int, str]:
        """Veredicto y motivo para un fragmento.

        `case` es la pregunta ("q13") para Context Precision con referencia, o la respuesta
        ("q13.v1") para la variante sin referencia.
        """
        if (case, chunk_id) in PRECISION_EXCEPTIONS:
            return PRECISION_EXCEPTIONS[(case, chunk_id)]
        statements = self.facts.reference[case] if "." not in case else self.facts.answers[case]
        backed = [s for s in statements if chunk_id in s.chunks]
        if backed:
            return 1, f"El fragmento respalda: «{backed[0].text}»"
        return 0, "El fragmento no ayuda a llegar a esta respuesta."

    def _precision_case(self, question: str, answer: str) -> str:
        qid = self._qid(question)
        if answer == data.question(qid).reference:
            return qid
        for version in ("v1", "v2"):
            if data.answer(f"{qid}.{version}") == answer:
                return f"{qid}.{version}"
        raise MissingFixture(
            f"La respuesta no es la referencia de {qid} ni una de sus respuestas de v1 o v2."
        )

    # ─── Context Recall ────────────────────────────────────────────────────

    def recall_classifications(self, qid: str, version: str) -> list[dict]:
        """Cada afirmación de la referencia, atribuida (1) o no (0) al contexto recuperado."""
        retrieved = data.run(qid, version).retrieved
        out = []
        for i, statement in enumerate(self.facts.reference[qid]):
            if (qid, i) in RECALL_EXCEPTIONS:
                attributed, reason = RECALL_EXCEPTIONS[(qid, i)]
            else:
                backing = [c for c in retrieved if c in statement.chunks]
                attributed = int(bool(backing))
                reason = (
                    f"Lo dice el fragmento «{data.chunk(backing[0]).title}»."
                    if backing
                    else "El contexto no lo dice."
                )
            out.append({"statement": statement.text, "reason": reason, "attributed": attributed})
        return out

    def _recall_case(self, question: str, context: str, reference: str) -> tuple[str, str]:
        qid = self._qid(question)
        if reference != data.question(qid).reference:
            raise MissingFixture(f"Context Recall necesita la referencia de {qid}.")
        for version in ("v1", "v2"):
            if "\n".join(data.context(qid, version)) == context:
                return qid, version
        raise MissingFixture(
            f"El contexto no es el que recuperó v1 ni v2 para {qid}: el juez simulado lo "
            "reconoce completo y en orden (data.context(qid, versión))."
        )

    # ─── Context Entity Recall ─────────────────────────────────────────────

    def extract_entities(self, text: str) -> tuple[str, tuple[str, ...]]:
        """De qué texto se trata (una referencia o un contexto recuperado) y sus entidades."""
        for q in data.golden():
            if text == q.reference:
                return q.id, self.entities.references[q.id]
        for q in data.golden():
            for version in ("v1", "v2"):
                if text == "\n".join(data.context(q.id, version)):
                    retrieved = data.run(q.id, version).retrieved
                    return f"{q.id}.{version}", self.entities.of_context(retrieved)
        raise MissingFixture(
            "El texto no es una referencia ni el contexto que recuperó v1 o v2 (completo y "
            "en orden, data.context(qid, versión))."
        )

    # ─── Respuesta a Ragas ─────────────────────────────────────────────────

    def _respond_openai(self, request):
        body = json.loads(request.content)
        messages = body["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        prompt = "\n\n".join(m["content"] for m in messages)
        step = next((name for marker, name in STEPS.items() if marker in system), None)
        if step is None:
            raise UnknownStep(
                "Ragas ha pedido un paso que el juez de RAG aún no conoce (conoce "
                f"{', '.join(STEPS.values())}). Mensaje de sistema:\n{system[:400]}"
            )
        case = _case(user)
        if step == "ContextPrecision":
            which = self._precision_case(case.get("question"), case.get("answer"))
            chunk_id = _chunk_id(case.get("context"))
            verdict, reason = self.precision_verdict(which, chunk_id)
            response = {"reason": reason, "verdict": verdict}
            label = f"{which}:{chunk_id}"
        elif step == "ContextEntityRecall":
            label, entities = self.extract_entities(case.get("text"))
            response = {"entities": list(entities)}
        else:
            qid, version = self._recall_case(
                case.get("question"), case.get("context"), case.get("answer")
            )
            response = {"classifications": self.recall_classifications(qid, version)}
            label = f"{qid}.{version}"
        self.calls.append(JudgeCall("ragas", step, label, prompt, response))
        return _openai_response(response)

    def deepeval_model(self):
        raise NotImplementedError("El juez de RAG solo responde a Ragas")

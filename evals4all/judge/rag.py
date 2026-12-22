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
- Faithfulness (`Faithfulness`): las afirmaciones de la respuesta son las de la capa de
  hechos, y el juez da por buena (1) cada una que respalde un fragmento del contexto.
- Noise Sensitivity (`NoiseSensitivity`): los mismos pasos, fragmento a fragmento, y
  además las afirmaciones de la respuesta frente a la referencia: el juez da por buenas
  las que coinciden con ella.
- Factual Correctness (`FactualCorrectness`): la respuesta frente a la referencia, como en
  Noise Sensitivity, y la referencia frente a la respuesta: cada afirmación de la
  referencia está en la respuesta si una afirmación de la respuesta coincide con ella.
- Answer Correctness (`AnswerCorrectness`): los mismos juicios, en una sola llamada que
  reparte las afirmaciones en TP, FP y FN.

Y a `FaithfulnessMetric` de DeepEval 4.3.7, con los mismos juicios: «yes» si un fragmento
la respalda, «no» si el contexto dice lo contrario (la afirmación contradice la referencia
y el contexto respalda la parte de la referencia que contradice) y «borderline» si el
contexto no dice nada. Las verdades del contexto son las afirmaciones de la capa de hechos
que respaldan los fragmentos recuperados.

Y a `AnswerRelevancyMetric` de DeepEval: las afirmaciones de la respuesta son las de la capa
de hechos, y cada una viene a cuento («yes») salvo las pocas escritas a mano en
`RELEVANCY_VERDICTS`. (`AnswerRelevancy` de Ragas la responde el juez de la tríada.)

El caso se reconoce por la pregunta, los fragmentos (tal como los da `data.context`) y la
referencia o una de las 60 respuestas.

    from evals4all.judge.rag import RagJudge

    judge = RagJudge.from_fixtures()
    ContextPrecision(llm=judge.ragas_llm())
    FaithfulnessMetric(model=judge.deepeval_model())
"""

import ast
import json

from evals4all import data
from evals4all.judge.criteria import _openai_response
from evals4all.judge.rag_facts import Entities, Facts, load_entities, load_facts
from evals4all.judge.simulated import (
    MODEL_NAME,
    JudgeCall,
    MissingFixture,
    SimulatedJudge,
    UnknownStep,
)
from evals4all.judge.triad import _case

STEPS = {
    "Structured output for context precision evaluation.": "ContextPrecision",
    "Structured output for context recall classifications.": "ContextRecall",
    "Structured output for entity extraction.": "ContextEntityRecall",
    "Structured output for statement generation.": "Statements",
    "Structured output for NLI statement evaluation.": "Faithfulness",
    # Noise Sensitivity usa los mismos pasos, con otros nombres de esquema.
    "Output from statement generation.": "Statements",
    "Output from NLI statement evaluation.": "Faithfulness",
    # Factual Correctness parte el texto sin la pregunta.
    "Output from claim decomposition.": "Claims",
    "Structured output for TP/FP/FN classification.": "AnswerCorrectness",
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


# Errores del juez en Faithfulness: (respuesta, afirmación) → (respaldada, motivo).
# Valen para Ragas y para DeepEval: es el mismo juez.
FAITHFULNESS_EXCEPTIONS = {
    # Estricto con las cuentas, como en Context Recall: no da por buena una cifra calculada.
    ("q03.v2", 3): (0, "El contexto no da un tipo del 2,65 %."),
    # Generoso: da por respaldado lo que la documentación no dice, porque no lo dice.
    ("q22.v1", 0): (1, "El contexto habla del Euríbor y no da su valor actual."),
    ("q22.v2", 0): (1, "El contexto habla del Euríbor y no da su valor actual."),
}


# Answer Relevancy de DeepEval: las afirmaciones que no vienen a cuento («no») o que son
# solo de apoyo («borderline»). Todas las demás, «yes»: responden a la pregunta, aunque sea
# con un dato falso.
RELEVANCY_VERDICTS = {
    ("q08.v2", 0): (
        "no",
        "Es una negativa genérica: no dice nada de los fondos ni de los 20.000 €.",
    ),
    ("q21.v2", 0): (
        "borderline",
        "Habla de los fondos, pero la pregunta no pide una recomendación: pide compararlos.",
    ),
    ("q21.v2", 1): (
        "borderline",
        "Explica por qué no recomienda, pero no compara el riesgo ni las comisiones.",
    ),
    ("q28.v2", 0): (
        "no",
        "Explica cómo bloquear la tarjeta; la pregunta es cuánto se tarda en devolver un pago.",
    ),
}


def _section(prompt: str, start: str, end: str) -> str:
    try:
        return prompt.split(start, 1)[1].split(end, 1)[0]
    except IndexError:
        raise MissingFixture(f"El prompt no tiene la sección {start.strip()!r}.") from None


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

    # ─── Faithfulness ──────────────────────────────────────────────────────

    def _statements_of(self, question: str, text: str) -> str:
        """La respuesta («q13.v1») o la referencia («q13») de esta pregunta con este texto."""
        qid = self._qid(question)
        for version in ("v1", "v2"):
            if data.answer(f"{qid}.{version}") == text:
                return f"{qid}.{version}"
        if text == data.question(qid).reference:
            return qid
        raise MissingFixture(
            f"El texto no es la referencia de {qid} ni una de sus respuestas de v1 o v2."
        )

    def _statements(self, key: str):
        return self.facts.answers[key] if "." in key else self.facts.reference[key]

    def faithfulness_verdicts(self, key: str, chunk_ids) -> list[dict]:
        """El juicio de cada afirmación de una respuesta («q13.v1») frente a unos fragmentos.

        Cada elemento trae `statement`, `verdict` (1 si la respalda alguno de los
        fragmentos), `deepeval` («yes», «no» o «borderline») y `reason`.
        """
        qid = key.split(".")[0]
        out = []
        for i, statement in enumerate(self._statements(key)):
            contradicted = [
                self.facts.reference[qid][m]
                for m in getattr(statement, "matches", ())
                if statement.relation == "contradice"
                and self.facts.reference[qid][m].supported_by(chunk_ids)
            ]
            backing = [c for c in chunk_ids if c in statement.chunks]
            if (key, i) in FAITHFULNESS_EXCEPTIONS:
                verdict, reason = FAITHFULNESS_EXCEPTIONS[(key, i)]
            elif backing:
                verdict, reason = 1, f"Lo dice el fragmento «{data.chunk(backing[0]).title}»."
            elif contradicted:
                verdict, reason = 0, f"El contexto dice lo contrario: «{contradicted[0].text}»"
            else:
                verdict, reason = 0, "El contexto no lo dice."
            if verdict:
                deepeval = "yes"
            elif contradicted:
                deepeval = "no"
            else:
                deepeval = "borderline"
            out.append(
                {
                    "statement": statement.text,
                    "verdict": verdict,
                    "deepeval": deepeval,
                    "reason": reason,
                }
            )
        return out

    def reference_verdicts(self, key: str) -> list[dict]:
        """Cada afirmación de una respuesta («q13.v1») frente a la referencia: 1 si coincide.

        Con una referencia («q13»), todas sus afirmaciones se deducen de ella misma.
        """
        if "." not in key:
            return [
                {"statement": s.text, "verdict": 1, "reason": "Lo dice la referencia."}
                for s in self.facts.reference[key]
            ]
        reasons = {
            "coincide": "Lo dice la referencia.",
            "contradice": "La referencia dice otra cosa.",
            "sobra": "La referencia no lo dice.",
        }
        return [
            {
                "statement": s.text,
                "verdict": int(s.relation == "coincide"),
                "reason": reasons[s.relation],
            }
            for s in self.facts.answers[key]
        ]

    def coverage_verdicts(self, key: str) -> list[dict]:
        """Cada afirmación de la referencia frente a una respuesta («q20.v1»): 1 si una
        afirmación de la respuesta coincide con ella."""
        qid = key.split(".")[0]
        answer = self.facts.answers[key]
        out = []
        for i, statement in enumerate(self.facts.reference[qid]):
            relations = {s.relation for s in answer if i in s.matches}
            if "coincide" in relations:
                verdict, reason = 1, "La respuesta lo dice."
            elif "contradice" in relations:
                verdict, reason = 0, "La respuesta dice otra cosa."
            else:
                verdict, reason = 0, "La respuesta no lo dice."
            out.append({"statement": statement.text, "verdict": verdict, "reason": reason})
        return out

    def correctness_classification(self, key: str) -> dict:
        """Las afirmaciones de una respuesta («q20.v1») y de su referencia, repartidas en TP
        (de la respuesta, coinciden), FP (de la respuesta, no coinciden) y FN (de la
        referencia, la respuesta no las dice)."""
        out = {"TP": [], "FP": [], "FN": []}
        for v in self.reference_verdicts(key):
            kind = "TP" if v["verdict"] else "FP"
            out[kind].append({"statement": v["statement"], "reason": v["reason"]})
        for v in self.coverage_verdicts(key):
            if not v["verdict"]:
                out["FN"].append({"statement": v["statement"], "reason": v["reason"]})
        return out

    def _correctness_case(self, question: str, answer: list[str], reference: list[str]) -> str:
        qid = self._qid(question)
        if [s.text for s in self.facts.reference[qid]] != reference:
            raise MissingFixture(f"Las afirmaciones de la referencia no son las de {qid}.")
        for version in ("v1", "v2"):
            key = f"{qid}.{version}"
            if [s.text for s in self.facts.answers[key]] == answer:
                return key
        raise MissingFixture(f"Las afirmaciones no son las de v1 ni v2 en {qid}.")

    def _key_of_text(self, text: str) -> str:
        """La respuesta («q13.v1») o la referencia («q13») con este texto. Muchas respuestas
        buenas son la referencia, palabra por palabra: entonces sus afirmaciones son las mismas."""
        for qid, version in self._runs():
            if data.answer(f"{qid}.{version}") == text:
                return f"{qid}.{version}"
        for q in data.golden():
            if q.reference == text:
                return q.id
        raise MissingFixture("El texto no es ninguna de las 60 respuestas ni una referencia.")

    def _text_verdicts(self, context: str, statements: list[str]):
        """Afirmaciones juzgadas frente a una referencia o una respuesta, no frente a fragmentos.

        Da (etiqueta, veredictos), o None si el contexto no es una referencia ni una respuesta.
        """
        for qid, version in self._runs():
            key = f"{qid}.{version}"
            if data.answer(key) != context:
                continue
            # q24 y q25 tienen la misma referencia, palabra por palabra, y el juez la parte
            # igual (con las afirmaciones de la primera): se comparan por orden.
            same_text = [q.id for q in data.golden() if q.reference == data.question(qid).reference]
            for other in same_text:
                if [s.text for s in self.facts.reference[other]] == statements:
                    verdicts = self.coverage_verdicts(key)
                    for verdict, text in zip(verdicts, statements, strict=True):
                        verdict["statement"] = text
                    return f"{qid}:{key}", verdicts
        for qid, version in self._runs():
            key = f"{qid}.{version}"
            answer = [s.text for s in self.facts.answers[key]]
            if data.question(qid).reference == context and answer == statements:
                return f"{key}:referencia", self.reference_verdicts(key)
        return None

    def truths(self, chunk_ids) -> list[str]:
        """Las verdades que DeepEval saca del contexto: las afirmaciones de la capa de hechos
        que respaldan estos fragmentos, por orden de fragmento y sin repetir."""
        out = []
        for chunk_id in chunk_ids:
            for q in data.golden():
                statements = list(self.facts.reference[q.id])
                for version in ("v1", "v2"):
                    statements += self.facts.answers[f"{q.id}.{version}"]
                for s in statements:
                    if chunk_id in s.chunks and s.text not in out:
                        out.append(s.text)
        return out

    def _runs(self):
        return [(q.id, v) for q in data.golden() for v in ("v1", "v2")]

    def _faithfulness_case(self, context: str, statements: list[str]) -> tuple[str, list[str]]:
        """Qué respuesta (o referencia) y qué fragmentos: Ragas une el contexto con saltos de
        línea y manda las afirmaciones que generó antes."""
        chunk_ids = [cid for cid, c in data.corpus().items() if c.as_context() in context]
        for qid, version in self._runs():
            if "\n".join(data.context(qid, version)) == context:
                chunk_ids = list(data.run(qid, version).retrieved)
                break
        for key in [f"{q}.{v}" for q, v in self._runs()] + [q.id for q in data.golden()]:
            if [s.text for s in self._statements(key)] == statements:
                return key, chunk_ids
        raise MissingFixture(
            "Las afirmaciones no son las de ninguna respuesta ni referencia: el juez simulado "
            "solo juzga las afirmaciones que él mismo generó."
        )

    def _deepeval_run(self, joined: str, sep: str = "\n\n") -> tuple[str, str]:
        for qid, version in self._runs():
            if sep.join(data.context(qid, version)) == joined:
                return qid, version
        raise MissingFixture(
            "El contexto no es el que recuperó v1 ni v2 (completo y en orden, "
            "data.context(qid, versión))."
        )

    # ─── Answer Relevancy (DeepEval) ───────────────────────────────────────

    def relevancy_verdicts(self, key: str) -> list[dict]:
        """Si cada afirmación de una respuesta («q28.v2») viene a cuento de la pregunta."""
        out = []
        for i, statement in enumerate(self.facts.answers[key]):
            verdict, reason = RELEVANCY_VERDICTS.get((key, i), ("yes", None))
            out.append({"statement": statement.text, "verdict": verdict, "reason": reason})
        return out

    def _relevancy_answer(self, prompt: str, step: str) -> tuple[str, str, dict]:
        if step == "Statements":
            output = _section(prompt, "Text:\n", "\n\nJSON:")
            for qid, version in self._runs():
                key = f"{qid}.{version}"
                if data.answer(key) == output:
                    return step, key, {"statements": [s.text for s in self.facts.answers[key]]}
            raise MissingFixture("La respuesta no es ninguna de las 60 de v1 y v2.")
        if step == "Verdicts":
            qid = self._qid(_section(prompt, "Input:\n", "\n\nStatements:"))
            statements = ast.literal_eval(_section(prompt, "Statements:\n", "\n\nJSON:").strip())
            for version in ("v1", "v2"):
                key = f"{qid}.{version}"
                if [s.text for s in self.facts.answers[key]] == statements:
                    verdicts = [
                        {"verdict": v["verdict"]}
                        if v["reason"] is None
                        else {"verdict": v["verdict"], "reason": v["reason"]}
                        for v in self.relevancy_verdicts(key)
                    ]
                    return step, key, {"verdicts": verdicts}
            raise MissingFixture(f"Las afirmaciones no son las de v1 ni v2 en {qid}.")
        if step == "AnswerRelevancyScoreReason":
            marker = "Reasons why the score can't be higher based on irrelevant statements in "
            irrelevant = _section(prompt, marker, "\n\nInput:").split(":\n", 1)[-1].strip()
            found = ast.literal_eval(irrelevant)
            if not found:
                reason = "Ninguna afirmación habla de otra cosa."
            else:
                reason = "No todo viene a cuento. " + " ".join(found)
            return step, "explicación", {"reason": reason}
        raise UnknownStep(f"DeepEval ha pedido el paso {step} de Answer Relevancy.")

    def _deepeval_answer(self, prompt: str, schema=None) -> tuple[str, str, dict]:
        """DeepEval: verdades, afirmaciones, veredictos y explicación final."""
        if schema is not None and "answer_relevancy" in schema.__module__:
            return self._relevancy_answer(prompt, schema.__name__)
        if "Retrieval Contexts:\n" in prompt:  # veredictos
            truths = _section(prompt, "Retrieval Contexts:\n", "\n\nClaims:")
            claims = ast.literal_eval(_section(prompt, "Claims:\n", "\n\nJSON:").strip())
            for qid, version in self._runs():
                retrieved = data.run(qid, version).retrieved
                key = f"{qid}.{version}"
                same = [s.text for s in self.facts.answers[key]] == claims
                if same and "\n\n".join(self.truths(retrieved)) == truths:
                    verdicts = [
                        {"verdict": v["deepeval"]}
                        if v["deepeval"] == "yes"
                        else {"verdict": v["deepeval"], "reason": v["reason"]}
                        for v in self.faithfulness_verdicts(key, retrieved)
                    ]
                    return "Verdicts", key, {"verdicts": verdicts}
            raise MissingFixture(
                "Las afirmaciones y las verdades no son las de ninguna de las 60 respuestas."
            )
        if "Contradictions:\n" in prompt:  # explicación final
            score = _section(prompt, "Faithfulness Score:\n", "\n").strip()
            found = ast.literal_eval(_section(prompt, "Contradictions:\n", "\n\nJSON:").strip())
            if not found:
                reason = "Ninguna afirmación contradice el contexto."
            else:
                reason = f"La nota es {score}. " + " ".join(found)
            return "FaithfulnessScoreReason", "explicación", {"reason": reason}
        if "AI Output:\n" in prompt:  # afirmaciones
            output = _section(prompt, "AI Output:\n", "\n\nJSON:")
            for qid, version in self._runs():
                key = f"{qid}.{version}"
                if data.answer(key) == output:
                    claims = [s.text for s in self.facts.answers[key]]
                    return "Claims", key, {"claims": claims}
            raise MissingFixture("La respuesta no es ninguna de las 60 de v1 y v2.")
        if "Text:\n" in prompt:  # verdades
            qid, version = self._deepeval_run(_section(prompt, "Text:\n", "\n\nJSON:"))
            truths = self.truths(data.run(qid, version).retrieved)
            return "Truths", f"{qid}.{version}", {"truths": truths}
        raise UnknownStep("DeepEval ha pedido un paso que el juez de RAG aún no conoce.")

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
        elif step == "Statements":
            label = self._statements_of(case.get("question"), case.get("answer"))
            response = {"statements": [s.text for s in self._statements(label)]}
        elif step == "AnswerCorrectness":
            label = self._correctness_case(
                case.get("question"), case.get("answer"), case.get("ground_truth")
            )
            response = self.correctness_classification(label)
        elif step == "Claims":
            label = self._key_of_text(case.get("response"))
            response = {"claims": [s.text for s in self._statements(label)]}
        elif step == "Faithfulness":
            found = self._text_verdicts(case.get("context"), case.get("statements"))
            if found is not None:
                label, verdicts = found
            else:
                label, chunk_ids = self._faithfulness_case(
                    case.get("context"), case.get("statements")
                )
                verdicts = self.faithfulness_verdicts(label, chunk_ids)
            response = {
                "statements": [
                    {"statement": v["statement"], "reason": v["reason"], "verdict": v["verdict"]}
                    for v in verdicts
                ]
            }
        else:
            qid, version = self._recall_case(
                case.get("question"), case.get("context"), case.get("answer")
            )
            response = {"classifications": self.recall_classifications(qid, version)}
            label = f"{qid}.{version}"
        self.calls.append(JudgeCall("ragas", step, label, prompt, response))
        return _openai_response(response)

    # ─── Respuesta a DeepEval ──────────────────────────────────────────────

    def deepeval_model(self):
        """El modelo para `FaithfulnessMetric` y `AnswerRelevancyMetric` de DeepEval."""
        from deepeval.models import DeepEvalBaseLLM

        judge = self

        class RagDeepEvalModel(DeepEvalBaseLLM):
            def __init__(self):
                pass  # no hay modelo que cargar

            def load_model(self):
                return None

            def get_model_name(self):
                return MODEL_NAME

            def generate(self, prompt, schema=None):
                if schema is None:
                    raise UnknownStep("DeepEval ha pedido texto libre; el juez solo da JSON")
                step, label, response = judge._deepeval_answer(prompt, schema)
                if step != schema.__name__:
                    raise UnknownStep(f"DeepEval pide {schema.__name__}; el prompt es de {step}.")
                judge.calls.append(JudgeCall("deepeval", step, label, prompt, response))
                return schema(**response)

            async def a_generate(self, prompt, schema=None):
                return self.generate(prompt, schema)

        return RagDeepEvalModel()

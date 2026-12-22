"""Juez simulado de la tríada RAG, para la ficha «La tríada RAG» (D-083).

Responde a las tres métricas de Ragas 0.4.4 de la tríada con los juicios escritos a mano
en `data/judge_fixtures/triada.yaml` (los genera `scripts/build_judge_triad.py`):

- `ContextRelevance`: dos jueces puntúan de 0 a 2 los fragmentos frente a la pregunta;
- `ResponseGroundedness`: dos jueces puntúan de 0 a 2 la respuesta frente a los fragmentos;
- `AnswerRelevancy`: el juez escribe la pregunta que respondería la respuesta y dice si es
  evasiva; Ragas la compara con la pregunta original con embeddings.

Ragas pone el esquema de salida en el mensaje de sistema, con una descripción propia de
cada métrica: así se reconoce el paso. El caso se reconoce por la pregunta, la respuesta
y el contexto de una de las 60 ejecuciones de v1 y v2 (el contexto, completo y en orden).

    from evals4all.judge.triad import TriadJudge

    judge = TriadJudge.from_fixtures()
    ContextRelevance(llm=judge.ragas_llm())
"""

import json
from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.criteria import _openai_response
from evals4all.judge.fixtures import FixtureError, fixtures_dir
from evals4all.judge.simulated import JudgeCall, MissingFixture, SimulatedJudge, UnknownStep

# La descripción del esquema de salida de cada métrica, tal y como la envía Ragas.
STEPS = {
    "Structured output for context relevance evaluation.": "ContextRelevance",
    "Structured output for response groundedness evaluation.": "ResponseGroundedness",
    "Structured output for answer relevance question generation.": "AnswerRelevancy",
}
# El segundo juez de ContextRelevance y de ResponseGroundedness empieza así.
SECOND_JUDGE = ("As a specially designed expert", "As a specialist in assessing")
SECTIONS = ("relevancia_contexto", "fundamentacion", "relevancia_respuesta")


@dataclass(frozen=True)
class GeneratedQuestion:
    """La pregunta que, según el juez, respondería la respuesta, y si esta es evasiva."""

    question: str
    evasive: int  # 1 si es evasiva («no lo sé», «no puedo ayudarte»), 0 si no


def _check_ref(ref: str) -> str | None:
    try:
        qid, version = ref.split(".")
        data.run(qid, version)
    except (KeyError, ValueError) as e:
        return f"{ref}: no es una ejecución del dataset ({e})"
    return None


def _check_ratings(where: str, value) -> str | None:
    if not isinstance(value, list) or len(value) != 2 or any(r not in (0, 1, 2) for r in value):
        return f"{where}: necesita las notas de los dos jueces, de 0 a 2"
    return None


def parse_triad(raw: dict, *, source: str = "triada") -> dict:
    """Valida el YAML ya leído y devuelve las tres secciones."""
    if not isinstance(raw, dict) or set(raw) != set(SECTIONS):
        raise FixtureError(f"{source}: necesita exactamente {', '.join(SECTIONS)}")
    errors = []
    out = {section: {} for section in SECTIONS}
    for section in SECTIONS:
        for ref, value in raw[section].items():
            if (error := _check_ref(ref)) is not None:
                errors.append(f"{section}, {error}")
                continue
            where = f"{section}, {ref}"
            if section != "relevancia_respuesta":
                if (error := _check_ratings(where, value)) is not None:
                    errors.append(error)
                else:
                    out[section][ref] = tuple(value)
            elif not isinstance(value, dict) or set(value) != {"pregunta", "evasiva"}:
                errors.append(f"{where}: necesita exactamente pregunta y evasiva")
            elif value["evasiva"] not in (0, 1) or not value["pregunta"]:
                errors.append(f"{where}: evasiva es 0 o 1, y la pregunta no puede faltar")
            else:
                out[section][ref] = GeneratedQuestion(value["pregunta"], value["evasiva"])
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    return out


def load_triad() -> dict:
    """Carga `data/judge_fixtures/triada.yaml`."""
    path = fixtures_dir() / "triada.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_triad(yaml.safe_load(f), source=path.name)


def _case(user: str) -> dict:
    """El caso evaluado: el JSON tras «with the following input», sin los ejemplos."""
    tail = user.rsplit("with the following input", 1)[-1]
    try:
        return json.loads(tail[tail.index("{") : tail.rindex("}") + 1])
    except ValueError as e:
        raise MissingFixture(f"No se entiende el caso del prompt ({e})") from e


def _joined_context(ref: str) -> str:
    return "\n".join(data.context(*ref.split(".")))


class TriadJudge(SimulatedJudge):
    """Juez de la tríada. Guarda cada llamada en `calls`; `last_prompt()` da el último."""

    def __init__(self, context, grounded, questions):
        self.context: dict[str, tuple[int, int]] = context
        self.grounded: dict[str, tuple[int, int]] = grounded
        self.questions: dict[str, GeneratedQuestion] = questions
        self.calls: list[JudgeCall] = []
        self._last = None

    @classmethod
    def from_fixtures(cls, name: str = "triada") -> "TriadJudge":
        if name != "triada":
            raise ValueError("El juez de la tríada solo lee triada.yaml")
        triad = load_triad()
        return cls(*(triad[section] for section in SECTIONS))

    def _find(self, *, question=None, answer=None, context=None) -> str:
        """La ejecución cuya pregunta, respuesta y contexto (los que se den) coinciden."""
        found = [
            ref
            for ref in self.questions
            if (question is None or data.question(ref.split(".")[0]).question == question)
            and (answer is None or data.answer(ref) == answer)
            and (context is None or _joined_context(ref) == context)
        ]
        if not found:
            raise MissingFixture(
                "Ninguna ejecución de v1 o v2 coincide con este caso. El juez simulado solo "
                "conoce sus 60 respuestas, con su pregunta y sus fragmentos completos y en "
                "orden (data.context(qid, versión))."
            )
        return found[0]

    def _respond_openai(self, request):
        body = json.loads(request.content)
        messages = body["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        prompt = "\n\n".join(m["content"] for m in messages)
        step = next((name for marker, name in STEPS.items() if marker in system), None)
        if step is None:
            raise UnknownStep(
                "Ragas ha pedido un paso que el juez de la tríada no conoce (conoce "
                f"{', '.join(STEPS.values())}). Mensaje de sistema:\n{system[:400]}"
            )
        case = _case(user)
        judge = 1 if any(m in user for m in SECOND_JUDGE) else 0
        if step == "ContextRelevance":
            ref = self._find(question=case.get("user_input"), context=case.get("context"))
            response = {"rating": self.context[ref][judge]}
        elif step == "ResponseGroundedness":
            ref = self._find(answer=case.get("response"), context=case.get("context"))
            response = {"rating": self.grounded[ref][judge]}
        else:
            ref = self._find(answer=case.get("response"))
            generated = self.questions[ref]
            response = {"question": generated.question, "noncommittal": generated.evasive}
        label = f"{ref}:juez{judge + 1}" if step != "AnswerRelevancy" else ref
        self.calls.append(JudgeCall("ragas", step, label, prompt, response))
        return _openai_response(response)

    def deepeval_model(self):
        raise NotImplementedError("El juez de la tríada solo responde a Ragas")

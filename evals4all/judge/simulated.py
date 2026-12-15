"""El juez simulado: hace de LLM juez para Ragas y DeepEval sin red, sin clave y sin coste.

Los frameworks reales construyen sus prompts y procesan las respuestas como
siempre; solo la llamada al LLM se sustituye por un fixture escrito a mano (D-039).
Así el laboratorio enseña el mecanismo de verdad y el resultado es reproducible.

    judge = SimulatedJudge.from_fixtures("faithfulness")
    metric = Faithfulness(llm=judge.ragas_llm())            # Ragas
    metric = FaithfulnessMetric(model=judge.deepeval_model())  # DeepEval
    print(judge.last_prompt())                             # «Bajo el capó»
"""

import json
from dataclasses import dataclass

from evals4all.judge.adapters import ADAPTERS
from evals4all.judge.fixtures import Fixture, load_fixtures

MODEL_NAME = "juez-simulado"
FAKE_BASE_URL = "http://juez.simulado/v1"  # nunca se resuelve: el transporte no sale del proceso
# Ragas pone ejemplos antes del caso real; lo que va después de esta frase es el caso.
RAGAS_INPUT_MARKER = "Now perform the same with the following input"


class MissingFixture(LookupError):
    """El juez no tiene respuesta preparada para este prompt."""


class UnknownStep(LookupError):
    """El framework ha pedido un paso que el juez simulado aún no sabe responder."""


@dataclass(frozen=True)
class JudgeCall:
    """Una llamada al juez: qué pidió el framework y qué se le respondió."""

    framework: str  # "ragas" o "deepeval"
    step: str  # nombre del esquema de salida, p. ej. "NLIStatementOutput"
    ref: str  # fixture usado, p. ej. "q12.hallucinated"
    prompt: str  # el prompt exacto que habría recibido un LLM real
    response: dict  # lo que devolvió el juez


def _forms(text: str) -> set[str]:
    """El texto tal cual y como aparece escapado dentro de un JSON."""
    return {
        text,
        json.dumps(text, ensure_ascii=False)[1:-1],
        json.dumps(text, ensure_ascii=True)[1:-1],
    }


def _appears(text: str, prompt: str) -> bool:
    return bool(text) and any(form in prompt for form in _forms(text))


def _best(fixtures: list[Fixture], score) -> list[Fixture]:
    """Los casos con la puntuación más alta (si es mayor que cero)."""
    scores = [(score(fx), fx) for fx in fixtures]
    top = max(s for s, _ in scores)
    return [fx for s, fx in scores if s == top] if top > 0 else []


class SimulatedJudge:
    """Juez que responde con fixtures. Guarda cada llamada en `calls`."""

    def __init__(self, fixtures: dict[str, Fixture]):
        if not fixtures:
            raise ValueError("El juez necesita al menos un fixture")
        self.fixtures = fixtures
        self.calls: list[JudgeCall] = []
        self._last: Fixture | None = None

    @classmethod
    def from_fixtures(cls, name: str) -> "SimulatedJudge":
        """Crea el juez con `data/judge_fixtures/<name>.yaml`."""
        return cls(load_fixtures(name))

    # ─── Qué fixture corresponde a un prompt ───────────────────────────────

    def find(self, prompt: str) -> Fixture:
        """Busca el fixture del caso que se está evaluando.

        Por orden:

        1. la respuesta aparece en el prompt (si una contiene a otra, gana la más larga);
        2. si no, sus afirmaciones: gana el caso con más afirmaciones presentes
           (pasos que ya no llevan la respuesta, como los veredictos);
        3. si no, su contexto: gana el caso con más fragmentos presentes (paso
           «Truths» de DeepEval, que solo lleva el contexto);
        4. si no, el último caso usado (pasos como la explicación final, que solo
           llevan la puntuación).
        """
        fixtures = list(self.fixtures.values())
        by_answer = [fx for fx in fixtures if _appears(fx.answer, prompt)]
        if by_answer:
            return self._remember(max(by_answer, key=lambda fx: len(fx.answer)))

        by_claims = _best(fixtures, lambda fx: sum(_appears(c.text, prompt) for c in fx.claims))
        if by_claims:
            return self._remember(self._pick(by_claims, "sus afirmaciones"))

        by_context = _best(fixtures, lambda fx: sum(_appears(c, prompt) for c in fx.context))
        if by_context:
            if len({tuple(fx.truths) for fx in by_context}) == 1 and self._last not in by_context:
                return self._remember(by_context[0])  # cualquiera vale: dan lo mismo
            return self._remember(self._pick(by_context, "su contexto"))

        if self._last is not None:
            return self._last
        raise MissingFixture(
            "Ningún fixture coincide con este prompt. ¿Está la respuesta evaluada en el fichero "
            f"de fixtures? Final del prompt:\n…{prompt[-400:]}"
        )

    def _remember(self, fixture: Fixture) -> Fixture:
        self._last = fixture
        return fixture

    def _pick(self, tied: list[Fixture], what: str) -> Fixture:
        """Desempata entre casos que coinciden igual de bien."""
        if len(tied) == 1:
            return tied[0]
        if self._last in tied:
            return self._last  # otro paso del caso que se está evaluando
        refs = ", ".join(fx.ref for fx in tied)
        raise MissingFixture(
            f"El prompt encaja igual de bien con varios casos por {what} ({refs}). "
            "Evalúa los casos de uno en uno, o haz que sus fixtures se distingan."
        )

    def _answer(self, framework: str, step: str, prompt: str, search_in: str) -> dict:
        adapters = ADAPTERS[framework]
        if step not in adapters:
            known = ", ".join(adapters)
            raise UnknownStep(
                f"{framework} ha pedido el paso {step!r}, que el juez simulado no conoce. "
                f"Conoce: {known}. Se añade en evals4all/judge/adapters.py."
            )
        fixture = self.find(search_in)
        response = adapters[step](fixture)
        self.calls.append(JudgeCall(framework, step, fixture.ref, prompt, response))
        return response

    # ─── Lo que se enseña en «Bajo el capó» ────────────────────────────────

    def last_prompt(self, step: str | None = None) -> str:
        """El último prompt recibido (o el último de un paso concreto)."""
        for call in reversed(self.calls):
            if step is None or call.step == step:
                return call.prompt
        raise LookupError("El juez aún no ha recibido ese paso" if step else "Sin llamadas aún")

    def reset(self) -> None:
        """Olvida las llamadas anteriores."""
        self.calls.clear()
        self._last = None

    # ─── Ragas (y cualquier librería que use el cliente de OpenAI) ─────────

    def _respond_openai(self, request):
        import httpx

        body = json.loads(request.content)
        messages = body["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = messages[-1]["content"]
        prompt = "\n\n".join(m["content"] for m in messages)
        step = next((s for s in ADAPTERS["ragas"] if s in system), None)
        if step is None:
            raise UnknownStep(
                "Ragas ha pedido un paso que el juez simulado no conoce. Mensaje de sistema:\n"
                f"{system[:400]}"
            )
        case = user.split(RAGAS_INPUT_MARKER)[-1]  # sin los ejemplos del prompt
        response = self._answer("ragas", step, prompt, search_in=case)
        return httpx.Response(
            200,
            json={
                "id": "juez-simulado",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(response, ensure_ascii=False),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )

    def openai_client(self, asynchronous: bool = True):
        """Un cliente de OpenAI cuyas peticiones contesta el juez, dentro del proceso."""
        import httpx
        from openai import AsyncOpenAI, OpenAI

        transport = httpx.MockTransport(self._respond_openai)
        options = {"api_key": "sin-clave", "base_url": FAKE_BASE_URL, "max_retries": 0}
        if asynchronous:
            return AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **options)
        return OpenAI(http_client=httpx.Client(transport=transport), **options)

    def ragas_llm(self):
        """El LLM para las métricas de Ragas: `Faithfulness(llm=judge.ragas_llm())`."""
        from ragas.llms import llm_factory

        return llm_factory(MODEL_NAME, client=self.openai_client())

    # ─── DeepEval ──────────────────────────────────────────────────────────

    def deepeval_model(self):
        """El modelo para las métricas de DeepEval: `FaithfulnessMetric(model=...)`."""
        from deepeval.models import DeepEvalBaseLLM

        judge = self

        class SimulatedDeepEvalModel(DeepEvalBaseLLM):
            def __init__(self):
                pass  # no hay modelo que cargar

            def load_model(self):
                return None

            def get_model_name(self):
                return MODEL_NAME

            def generate(self, prompt, schema=None):
                if schema is None:
                    raise UnknownStep("DeepEval ha pedido texto libre; el juez solo da JSON")
                response = judge._answer("deepeval", schema.__name__, prompt, search_in=prompt)
                return schema(**response)

            async def a_generate(self, prompt, schema=None):
                return self.generate(prompt, schema)

        return SimulatedDeepEvalModel()

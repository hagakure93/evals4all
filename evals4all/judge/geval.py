"""Juez simulado para G-Eval de DeepEval, para la ficha «G-Eval» (D-080).

Responde a `GEval` de DeepEval 4.3.7 con los juicios escritos a mano en
`data/judge_fixtures/geval.yaml`, que genera `scripts/build_judge_geval.py`:

1. los pasos de evaluación que genera a partir del criterio (esquema `Steps`);
2. la nota y el motivo de cada respuesta, con la **probabilidad de cada nota posible**
   en el formato de la API de OpenAI (`logprobs`). Con ellas, DeepEval calcula la nota
   ponderada de G-Eval con su propio código, como con un modelo de OpenAI.

    from deepeval.metrics import GEval
    from evals4all.judge.geval import GEvalJudge

    judge = GEvalJudge.from_fixtures()
    metric = GEval(name="Correcta", criteria=judge.criterion, rubric=judge.deepeval_rubric(),
                   evaluation_params=[...], model=judge.deepeval_model())
"""

import json
import math
from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.criteria import find_run
from evals4all.judge.fixtures import FixtureError, fixtures_dir
from evals4all.judge.simulated import MODEL_NAME, JudgeCall, MissingFixture, UnknownStep


@dataclass(frozen=True)
class GEvalJudgment:
    """Lo que dice el juez de una respuesta: la nota que escribe, el motivo y la
    probabilidad de cada nota posible."""

    score: int
    reason: str
    probabilities: dict[int, float]

    @property
    def weighted(self) -> float:
        """La nota de G-Eval: la media de las notas ponderada por su probabilidad."""
        total = sum(self.probabilities.values())
        return sum(s * p for s, p in self.probabilities.items()) / total


def _check(ref: str, entry) -> list[str]:
    try:
        qid, version = ref.split(".")
        data.run(qid, version)
    except (KeyError, ValueError) as e:
        return [f"{ref}: no es una ejecución del dataset ({e})"]
    if not isinstance(entry, dict) or set(entry) != {"nota", "motivo", "probabilidades"}:
        return [f"{ref}: necesita exactamente nota, motivo y probabilidades"]
    errors = []
    probabilities = entry["probabilidades"]
    if not isinstance(probabilities, dict) or not probabilities:
        return [f"{ref}: 'probabilidades' debe ser un diccionario nota → probabilidad"]
    if any(s not in range(1, 6) or not 0.01 <= p <= 1 for s, p in probabilities.items()):
        errors.append(f"{ref}: notas de 1 a 5, con probabilidades entre 0,01 y 1")
    elif abs(sum(probabilities.values()) - 1) > 1e-9:
        errors.append(f"{ref}: las probabilidades deben sumar 1")
    elif entry["nota"] != max(probabilities, key=probabilities.get):
        errors.append(f"{ref}: la nota tiene que ser la más probable")
    if not isinstance(entry["motivo"], str) or not entry["motivo"]:
        errors.append(f"{ref}: falta el motivo")
    return errors


def parse_geval(raw: dict, *, source: str = "geval") -> tuple[dict, dict[str, GEvalJudgment]]:
    """Valida y construye el criterio y los juicios a partir del YAML ya leído."""
    if not isinstance(raw, dict) or set(raw) != {"criterio", "juicios"}:
        raise FixtureError(f"{source}: necesita exactamente 'criterio' y 'juicios'")
    criterion = raw["criterio"]
    errors = []
    if not isinstance(criterion, dict) or set(criterion) != {"texto", "pasos", "rubrica"}:
        errors.append("criterio: necesita exactamente texto, pasos y rubrica")
    elif set(criterion["rubrica"]) != set(range(1, 6)):
        errors.append("criterio: la rúbrica necesita los niveles 1 a 5")
    errors += [e for ref, entry in raw["juicios"].items() for e in _check(ref, entry)]
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    judgments = {
        ref: GEvalJudgment(e["nota"], e["motivo"], dict(e["probabilidades"]))
        for ref, e in raw["juicios"].items()
    }
    return criterion, judgments


def load_geval() -> tuple[dict, dict[str, GEvalJudgment]]:
    """Carga `data/judge_fixtures/geval.yaml`: el criterio y, por ejecución, el juicio."""
    path = fixtures_dir() / "geval.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_geval(yaml.safe_load(f), source=path.name)


def _chat_completion(judgment: GEvalJudgment):
    """La respuesta del juez con el formato de la API de OpenAI, `logprobs` incluidos.

    El JSON se parte en tres «tokens»: lo de antes de la nota, la nota y el resto. El
    token de la nota lleva como alternativas las otras notas, con su probabilidad.
    """
    from openai.types.chat import ChatCompletion

    content = json.dumps({"reason": judgment.reason, "score": judgment.score}, ensure_ascii=False)
    before, after = content.rsplit(str(judgment.score), 1)
    alternatives = [
        {"token": str(s), "logprob": math.log(p), "bytes": None}
        for s, p in sorted(judgment.probabilities.items(), key=lambda sp: -sp[1])
    ]

    def token(text, logprob=0.0, top=()):
        return {"token": text, "logprob": logprob, "bytes": None, "top_logprobs": list(top)}

    score_logprob = math.log(judgment.probabilities[judgment.score])
    tokens = [token(before), token(str(judgment.score), score_logprob, alternatives), token(after)]
    return ChatCompletion.model_validate(
        {
            "id": "juez-simulado",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                    "logprobs": {"content": tokens},
                }
            ],
        }
    )


class GEvalJudge:
    """Juez que responde a `GEval` de DeepEval. Guarda cada llamada en `calls`."""

    def __init__(self, criterion: dict, judgments: dict[str, GEvalJudgment]):
        self.criterion = criterion["texto"]
        self.steps: list[str] = list(criterion["pasos"])
        self.rubric: dict[int, str] = dict(criterion["rubrica"])
        self.judgments = judgments
        self.calls: list[JudgeCall] = []

    @classmethod
    def from_fixtures(cls) -> "GEvalJudge":
        return cls(*load_geval())

    def deepeval_rubric(self):
        """La rúbrica en el formato de DeepEval: un nivel por nota, de 1 a 5."""
        from deepeval.metrics.g_eval import Rubric

        return [Rubric(score_range=(s, s), expected_outcome=t) for s, t in self.rubric.items()]

    def last_prompt(self, step: str | None = None) -> str:
        """El último prompt recibido (o el último de un paso concreto)."""
        for call in reversed(self.calls):
            if step is None or call.step == step:
                return call.prompt
        raise LookupError("El juez aún no ha recibido ese paso" if step else "Sin llamadas aún")

    def reset(self) -> None:
        self.calls.clear()

    def _steps(self, prompt: str) -> dict:
        if self.criterion not in prompt:
            raise MissingFixture(
                "El juez simulado de G-Eval solo conoce el criterio de geval.yaml "
                "(GEvalJudge.criterion)."
            )
        response = {"steps": self.steps}
        self.calls.append(JudgeCall("deepeval", "Steps", "criterio", prompt, response))
        return response

    def _judgment(self, prompt: str, step: str) -> tuple[str, GEvalJudgment]:
        if not any(s in prompt for s in self.steps):
            raise MissingFixture(
                "El prompt no lleva los pasos del juez simulado. Usa el criterio de "
                "GEvalJudge.criterion o pasa evaluation_steps=judge.steps."
            )
        ref = find_run(prompt, self.judgments)
        judgment = self.judgments[ref]
        response = {"reason": judgment.reason, "score": judgment.score}
        self.calls.append(JudgeCall("deepeval", step, ref, prompt, response))
        return ref, judgment

    def deepeval_model(self):
        """El modelo para `GEval(model=...)`: da pasos, notas y probabilidades."""
        from deepeval.models import DeepEvalBaseLLM

        judge = self

        class SimulatedGEvalModel(DeepEvalBaseLLM):
            def __init__(self):
                pass  # no hay modelo que cargar

            def load_model(self):
                return None

            def get_model_name(self):
                return MODEL_NAME

            def supports_log_probs(self):
                return True

            def generate(self, prompt, schema=None):
                name = getattr(schema, "__name__", None)
                if name == "Steps":
                    return schema(**judge._steps(prompt))
                if name == "ReasonScore":
                    _, judgment = judge._judgment(prompt, "ReasonScore")
                    return schema(reason=judgment.reason, score=judgment.score)
                raise UnknownStep(f"G-Eval ha pedido el paso {name!r}, que el juez no conoce")

            async def a_generate(self, prompt, schema=None):
                return self.generate(prompt, schema)

            def generate_raw_response(self, prompt, top_logprobs=20, **kwargs):
                _, judgment = judge._judgment(prompt, "logprobs")
                return _chat_completion(judgment), 0.0

            async def a_generate_raw_response(self, prompt, top_logprobs=20, **kwargs):
                return self.generate_raw_response(prompt, top_logprobs, **kwargs)

        return SimulatedGEvalModel()

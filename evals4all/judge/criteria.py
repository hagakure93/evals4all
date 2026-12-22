"""Juez simulado con criterios a medida, para la ficha «Criterios y rúbricas» (D-079).

Responde a las métricas de criterio de Ragas 0.4.4 (`DiscreteMetric` y
`DomainSpecificRubrics`) con los juicios escritos a mano en
`data/judge_fixtures/criterios.yaml`, que genera `scripts/build_judge_criteria.py`.
Como el juez de Faithfulness (D-039), Ragas construye sus prompts y procesa las
respuestas como siempre; solo la llamada al LLM se sustituye.

    from ragas.metrics import DiscreteMetric
    from evals4all.judge.criteria import CriteriaJudge, load_criteria

    criteria, judgments = load_criteria()
    judge = CriteriaJudge(criteria, judgments)
    completa = criteria["completa"]
    metric = DiscreteMetric(name="completa", prompt=completa.prompt,
                            allowed_values=list(completa.values))
    await metric.ascore(llm=judge.ragas_llm(), user_input=..., reference=..., response=...)

El juez reconoce el criterio por su `marca` (una frase que solo está en su prompt) y
la respuesta evaluada por la pregunta y la respuesta, que aparecen en el prompt.
"""

import json
from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir
from evals4all.judge.simulated import (
    MODEL_NAME,
    JudgeCall,
    MissingFixture,
    SimulatedJudge,
    UnknownStep,
    _appears,
    _forms,
)

KINDS = ("discreto", "rubrica")
# El esquema de salida que pide Ragas en cada tipo de criterio (va en el mensaje de sistema).
STEPS = {"DiscreteResponseModel": "discreto", "RubricScoreOutput": "rubrica"}


@dataclass(frozen=True)
class Criterion:
    """Un criterio que conoce el juez simulado."""

    name: str
    kind: str  # "discreto" (DiscreteMetric) o "rubrica" (DomainSpecificRubrics)
    marker: str  # frase que solo aparece en el prompt de este criterio
    prompt: str | None = None  # plantilla del prompt (criterios discretos)
    values: tuple[str, ...] = ()  # valores posibles (criterios discretos)
    rubric: dict[str, str] | None = None  # niveles de la rúbrica; None = la de Ragas


@dataclass(frozen=True)
class Judgment:
    """Lo que dice el juez de una respuesta con un criterio."""

    value: str | int  # una categoría o una nota de 1 a 5
    reason: str


def _check_criterion(name: str, entry) -> list[str]:
    if not isinstance(entry, dict) or entry.get("tipo") not in KINDS:
        return [f"criterio {name}: 'tipo' debe ser uno de {KINDS}"]
    errors = []
    if not isinstance(entry.get("marca"), str) or not entry["marca"]:
        errors.append(f"criterio {name}: falta la marca")
    if entry["tipo"] == "discreto":
        values = entry.get("valores")
        if not isinstance(values, list) or len(values) < 2:
            errors.append(f"criterio {name}: necesita al menos dos valores")
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or entry.get("marca", "") not in prompt:
            errors.append(f"criterio {name}: la marca tiene que estar en el prompt")
    else:
        rubric = entry.get("rubrica")
        levels = {f"score{i}_description" for i in range(1, 6)}
        if rubric is not None and (not isinstance(rubric, dict) or set(rubric) != levels):
            errors.append(f"criterio {name}: la rúbrica necesita score1_description a score5")
        elif rubric is not None and entry.get("marca", "") not in "\n".join(rubric.values()):
            errors.append(f"criterio {name}: la marca tiene que estar en la rúbrica")
    return errors


def _check_judgment(ref: str, name: str, criterion: Criterion, entry) -> list[str]:
    where = f"{ref}, {name}"
    if not isinstance(entry, dict) or set(entry) != {"valor", "motivo"}:
        return [f"{where}: necesita exactamente valor y motivo"]
    errors = []
    if criterion.kind == "discreto" and entry["valor"] not in criterion.values:
        errors.append(f"{where}: el valor tiene que ser uno de {criterion.values}")
    if criterion.kind == "rubrica" and entry["valor"] not in range(1, 6):
        errors.append(f"{where}: la nota va de 1 a 5")
    if not isinstance(entry["motivo"], str) or not entry["motivo"]:
        errors.append(f"{where}: falta el motivo")
    return errors


def parse_criteria(
    raw: dict, *, source: str = "criterios"
) -> tuple[dict[str, Criterion], dict[str, dict[str, Judgment]]]:
    """Valida y construye los criterios y los juicios a partir del YAML ya leído."""
    if not isinstance(raw, dict) or set(raw) != {"criterios", "juicios"}:
        raise FixtureError(f"{source}: necesita exactamente 'criterios' y 'juicios'")
    errors = [e for name, c in raw["criterios"].items() for e in _check_criterion(name, c)]
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    criteria = {
        name: Criterion(
            name=name,
            kind=c["tipo"],
            marker=c["marca"],
            prompt=c.get("prompt"),
            values=tuple(c.get("valores") or ()),
            rubric=c.get("rubrica"),
        )
        for name, c in raw["criterios"].items()
    }
    for name, criterion in criteria.items():
        others = [c for c in criteria.values() if c is not criterion]
        texts = [c.prompt or "\n".join((c.rubric or {}).values()) for c in others]
        if any(criterion.marker in text for text in texts):
            errors.append(f"criterio {name}: su marca aparece también en otro criterio")
    for ref, entry in raw["juicios"].items():
        try:
            qid, version = ref.split(".")
            data.run(qid, version)
        except (KeyError, ValueError) as e:
            errors.append(f"{ref}: no es una ejecución del dataset ({e})")
            continue
        if not isinstance(entry, dict) or set(entry) != set(criteria):
            errors.append(f"{ref}: necesita exactamente los criterios {tuple(criteria)}")
            continue
        errors += [e for n, j in entry.items() for e in _check_judgment(ref, n, criteria[n], j)]
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    judgments = {
        ref: {name: Judgment(j["valor"], j["motivo"]) for name, j in entry.items()}
        for ref, entry in raw["juicios"].items()
    }
    return criteria, judgments


def load_criteria() -> tuple[dict[str, Criterion], dict[str, dict[str, Judgment]]]:
    """Carga `data/judge_fixtures/criterios.yaml`: los criterios y, por ejecución
    («q13.v1») y criterio, el juicio."""
    path = fixtures_dir() / "criterios.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_criteria(yaml.safe_load(f), source=path.name)


def find_run(prompt: str, refs) -> str:
    """La ejecución de v1 o v2 («q13.v1») que se evalúa en el prompt: su pregunta y su
    respuesta aparecen en él.

    La referencia también está en el prompt, y una respuesta buena puede ser idéntica
    a ella (o contener otra respuesta más corta). Por eso se busca primero la respuesta
    fuera de la referencia; si no aparece, es que la respuesta evaluada es la
    referencia misma, y gana la más larga.
    """
    outside, inside = [], []
    for ref in refs:
        qid, version = ref.split(".")
        question = data.question(qid)
        answer = data.run(qid, version).answer
        if not (_appears(question.question, prompt) and _appears(answer, prompt)):
            continue
        rest = prompt
        for form in _forms(question.reference):
            rest = rest.replace(form, "")
        (outside if _appears(answer, rest) else inside).append((len(answer), ref))
    found = outside or inside
    if not found:
        raise MissingFixture(
            "Ninguna respuesta de v1 o v2 coincide con este prompt. El juez simulado "
            f"solo conoce esas 60 respuestas. Final del prompt:\n…{prompt[-400:]}"
        )
    return max(found)[1]


def _openai_response(response: dict):
    """La respuesta HTTP de la API de OpenAI con `response` como contenido del mensaje."""
    import httpx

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


class CriteriaJudge(SimulatedJudge):
    """Juez que responde a las métricas de criterio de Ragas con los juicios del fichero.

    Guarda cada llamada en `calls`; `last_prompt()` da el último prompt recibido.
    """

    def __init__(self, criteria: dict[str, Criterion], judgments: dict[str, dict[str, Judgment]]):
        self.criteria = criteria
        self.judgments = judgments
        self.calls: list[JudgeCall] = []
        self._last = None

    @classmethod
    def from_fixtures(cls, name: str = "criterios") -> "CriteriaJudge":
        if name != "criterios":
            raise ValueError("El juez de criterios solo lee criterios.yaml")
        return cls(*load_criteria())

    def criterion(self, prompt: str) -> Criterion:
        """El criterio cuya marca aparece en el prompt."""
        found = [c for c in self.criteria.values() if c.marker in prompt]
        if len(found) != 1:
            known = ", ".join(self.criteria)
            raise MissingFixture(
                "El juez simulado no reconoce el criterio de este prompt. Conoce: "
                f"{known}. Usa el prompt o la rúbrica de load_criteria()."
            )
        return found[0]

    def run_ref(self, prompt: str) -> str:
        """La ejecución evaluada (ver `find_run`)."""
        return find_run(prompt, self.judgments)

    def _respond_openai(self, request):
        body = json.loads(request.content)
        messages = body["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n\n".join(m["content"] for m in messages)
        step = next((s for s in STEPS if s in system), None)
        if step is None:
            raise UnknownStep(
                "Ragas ha pedido un paso que el juez de criterios no conoce "
                f"(conoce {', '.join(STEPS)}). Mensaje de sistema:\n{system[:400]}"
            )
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        criterion = self.criterion(user)
        if criterion.kind != STEPS[step]:
            raise UnknownStep(f"El criterio {criterion.name} no se usa con {step}")
        ref = self.run_ref(user)
        judgment = self.judgments[ref][criterion.name]
        if criterion.kind == "discreto":
            response = {"reason": judgment.reason, "value": judgment.value}
        else:
            response = {"feedback": judgment.reason, "score": judgment.value}
        self.calls.append(JudgeCall("ragas", step, f"{ref}:{criterion.name}", prompt, response))
        return _openai_response(response)

    def deepeval_model(self):
        raise NotImplementedError("El juez de criterios solo responde a Ragas")

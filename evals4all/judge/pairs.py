"""Juez simulado por pares, para la ficha «Comparación por pares y Elo» (D-081).

Compara la respuesta de v1 con la de v2 de cada pregunta, en los dos órdenes, con los
juicios escritos a mano en `data/judge_fixtures/pares.yaml` (los genera
`scripts/build_judge_pairs.py`). Responde también a `ArenaGEval` de DeepEval 4.3.7:

1. los pasos de evaluación (esquema `Steps`);
2. el ganador (`Winner`). Para mitigar el sesgo de posición, DeepEval esconde los
   nombres de los concursantes tras nombres al azar y **baraja su orden** en cada
   llamada. El juez responde según el orden que ve, así que en los casos en que tiene
   sesgo de posición el ganador sale al azar. `ArenaGEval` no admite empates: si el juez
   empataría, elige al primero, como hace un modelo obligado a elegir;
3. el motivo con los nombres reales (`RewrittenReason`).

    from evals4all.judge.pairs import PairJudge

    judge = PairJudge.from_fixtures()
    judge.comparisons["q13"]["v2_primero"]  # Comparison(winner="v2", reason="…")
"""

import json
import re
from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir
from evals4all.judge.simulated import MODEL_NAME, JudgeCall, MissingFixture, UnknownStep

ORDERS = ("v1_primero", "v2_primero")
WINNERS = ("v1", "v2", "empate")


@dataclass(frozen=True)
class Comparison:
    """Lo que dice el juez al comparar dos respuestas: la ganadora y por qué."""

    winner: str  # "v1", "v2" o "empate"
    reason: str


def parse_pairs(raw: dict, *, source: str = "pares") -> tuple[dict, dict]:
    """Valida y construye el criterio y las comparaciones a partir del YAML ya leído."""
    if not isinstance(raw, dict) or set(raw) != {"criterio", "comparaciones"}:
        raise FixtureError(f"{source}: necesita exactamente 'criterio' y 'comparaciones'")
    errors = []
    criterion = raw["criterio"]
    if not isinstance(criterion, dict) or set(criterion) != {"texto", "pasos"}:
        errors.append("criterio: necesita exactamente texto y pasos")
    for qid, entry in raw["comparaciones"].items():
        try:
            data.question(qid)
        except KeyError as e:
            errors.append(f"{qid}: no es una pregunta del dataset ({e})")
            continue
        if not isinstance(entry, dict) or set(entry) != set(ORDERS):
            errors.append(f"{qid}: necesita exactamente los órdenes {ORDERS}")
            continue
        for order, c in entry.items():
            if not isinstance(c, dict) or set(c) != {"ganadora", "motivo"}:
                errors.append(f"{qid}, {order}: necesita exactamente ganadora y motivo")
            elif c["ganadora"] not in WINNERS:
                errors.append(f"{qid}, {order}: la ganadora es una de {WINNERS}")
            elif not isinstance(c["motivo"], str) or not c["motivo"]:
                errors.append(f"{qid}, {order}: falta el motivo")
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    comparisons = {
        qid: {order: Comparison(c["ganadora"], c["motivo"]) for order, c in entry.items()}
        for qid, entry in raw["comparaciones"].items()
    }
    return criterion, comparisons


def load_pairs() -> tuple[dict, dict[str, dict[str, Comparison]]]:
    """Carga `data/judge_fixtures/pares.yaml`: el criterio y, por pregunta y orden, la
    comparación."""
    path = fixtures_dir() / "pares.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_pairs(yaml.safe_load(f), source=path.name)


def _contestants(prompt: str) -> tuple[str, list[tuple[str, str]]]:
    """La pregunta y los concursantes (nombre falso, respuesta), en orden, del prompt
    de `ArenaGEval`."""
    block = prompt.split("Contestants:", 1)[-1].split("\nParameters:", 1)[0].strip()
    try:
        case = json.loads(block)
        contestants = [
            (name, json.loads(content)["actual_output"])
            for name, content in case["arena_test_cases"].items()
        ]
        return case["input"], contestants
    except (ValueError, KeyError, TypeError) as e:
        raise MissingFixture(f"No se entienden los concursantes del prompt ({e})") from e


class PairJudge:
    """Juez que compara v1 y v2. Guarda cada llamada a DeepEval en `calls`."""

    def __init__(self, criterion: dict, comparisons: dict[str, dict[str, Comparison]]):
        self.criterion = criterion["texto"]
        self.steps: list[str] = list(criterion["pasos"])
        self.comparisons = comparisons
        self.calls: list[JudgeCall] = []

    @classmethod
    def from_fixtures(cls) -> "PairJudge":
        return cls(*load_pairs())

    def last_prompt(self, step: str | None = None) -> str:
        """El último prompt recibido (o el último de un paso concreto)."""
        for call in reversed(self.calls):
            if step is None or call.step == step:
                return call.prompt
        raise LookupError("El juez aún no ha recibido ese paso" if step else "Sin llamadas aún")

    def reset(self) -> None:
        self.calls.clear()

    def compare(self, qid: str, first: str) -> Comparison:
        """La comparación de la pregunta con `first` ("v1" o "v2") en primer lugar."""
        return self.comparisons[qid][f"{first}_primero"]

    def _steps(self, prompt: str) -> dict:
        if self.criterion not in prompt:
            raise MissingFixture(
                "El juez simulado por pares solo conoce el criterio de pares.yaml "
                "(PairJudge.criterion)."
            )
        response = {"steps": self.steps}
        self.calls.append(JudgeCall("deepeval", "Steps", "criterio", prompt, response))
        return response

    def _winner(self, prompt: str) -> dict:
        question, contestants = _contestants(prompt)
        qid = next((q.id for q in data.golden() if q.question == question), None)
        if qid is None or len(contestants) != 2:
            raise MissingFixture(
                "El juez por pares solo compara dos respuestas a una pregunta del dataset."
            )
        answers = {v: data.run(qid, v).answer for v in ("v1", "v2")}
        (name1, text1), (name2, text2) = contestants
        if not {text1, text2} <= set(answers.values()):
            raise MissingFixture(f"Los concursantes no son las respuestas de v1 y v2 de {qid}.")
        # Con respuestas idénticas el orden no se distingue: se toma v1 como la primera.
        first = "v1" if text1 == answers["v1"] else "v2"
        comparison = self.compare(qid, first)
        second = "v2" if first == "v1" else "v1"
        winner = comparison.winner if comparison.winner != "empate" else first
        names = {first: name1, second: name2}
        reason = comparison.reason
        if comparison.winner == "empate":
            reason = f"Las dos respuestas son equivalentes; {first} va primero."
        masked = re.sub(r"\bv[12]\b", lambda m: f"${names[m.group()]}$", reason)
        response = {"winner": names[winner], "reason": masked}
        self.calls.append(JudgeCall("deepeval", "Winner", f"{qid}:{first}", prompt, response))
        return response

    def _rewrite(self, prompt: str) -> dict:
        mapping_text = prompt.split("Dummy-to-real mapping:", 1)[-1].split("Reason:", 1)[0]
        mapping = dict(re.findall(r"['\"](\w+)['\"]\s*:\s*['\"]([^'\"]+)['\"]", mapping_text))
        reason = prompt.split("Reason:", 1)[-1].split("**Instructions:**", 1)[0].strip()
        rewritten = re.sub(r"\$(\w+)\$", lambda m: mapping.get(m.group(1), m.group(1)), reason)
        response = {"rewritten_reason": rewritten}
        self.calls.append(JudgeCall("deepeval", "RewrittenReason", "motivo", prompt, response))
        return response

    def deepeval_model(self):
        """El modelo para `ArenaGEval(model=...)`."""
        from deepeval.models import DeepEvalBaseLLM

        judge = self
        handlers = {
            "Steps": judge._steps,
            "Winner": judge._winner,
            "RewrittenReason": judge._rewrite,
        }

        class SimulatedPairModel(DeepEvalBaseLLM):
            def __init__(self):
                pass  # no hay modelo que cargar

            def load_model(self):
                return None

            def get_model_name(self):
                return MODEL_NAME

            def generate(self, prompt, schema=None):
                name = getattr(schema, "__name__", None)
                if name not in handlers:
                    raise UnknownStep(f"ArenaGEval ha pedido el paso {name!r}, que no conoce")
                return schema(**handlers[name](prompt))

            async def a_generate(self, prompt, schema=None):
                return self.generate(prompt, schema)

        return SimulatedPairModel()

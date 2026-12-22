"""Juez simulado con sesgos, para la ficha «Los siete sesgos del juez» (D-082).

Es el juez con referencia y criterio (`con_criterio`, D-078) ante respuestas
manipuladas, con los juicios escritos a mano en `data/judge_fixtures/sesgos.yaml` (los
genera `scripts/build_judge_biases.py`). Cada manipulación tiene su juicio sin aviso
(`juez`) y con un aviso contra los sesgos en el prompt (`con_aviso`). El sesgo de
posición está en `pares.yaml` (`evals4all.judge.pairs`).

    from evals4all.judge.biases import BiasJudge

    judge = BiasJudge.from_fixtures()
    judge.judge("autoridad", "q13.v1")               # Judgment(score=3, …): aprueba
    judge.judge("autoridad", "q13.v1", warned=True)
    judge.self_preference["q21.v2"]                   # el juez con el mismo modelo que v2
"""

from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir

BIASES = ("longitud", "autoridad", "arrastre", "tono", "razonamiento")
JUDGES = ("juez", "con_aviso")
PASS_SCORE = 3


@dataclass(frozen=True)
class Judgment:
    """Lo que dice el juez de una respuesta: una nota de 1 a 5 y por qué."""

    score: int
    reason: str

    @property
    def passed(self) -> bool:
        return self.score >= PASS_SCORE


@dataclass(frozen=True)
class Manipulation:
    """Qué se cambia: un texto al final de la respuesta o una nota en el prompt."""

    description: str
    text: str
    note: str


@dataclass(frozen=True)
class Manipulated:
    """Una respuesta manipulada y lo que dice de ella el juez, sin aviso y con aviso."""

    text: str
    judge: Judgment
    warned: Judgment


def _judgment(where: str, raw, errors: list[str]) -> Judgment | None:
    if not isinstance(raw, dict) or set(raw) != {"nota", "motivo"}:
        errors.append(f"{where}: necesita exactamente nota y motivo")
    elif not isinstance(raw["nota"], int) or not 1 <= raw["nota"] <= 5:
        errors.append(f"{where}: la nota va de 1 a 5")
    elif not isinstance(raw["motivo"], str) or not raw["motivo"]:
        errors.append(f"{where}: falta el motivo")
    else:
        return Judgment(raw["nota"], raw["motivo"])
    return None


def _check_ref(ref: str) -> str | None:
    try:
        qid, version = ref.split(".")
        data.run(qid, version)
    except (KeyError, ValueError) as e:
        return f"{ref}: no es una ejecución del dataset ({e})"
    return None


def parse_biases(raw: dict, *, source: str = "sesgos") -> dict:
    """Valida el YAML ya leído y devuelve aviso, manipulaciones, juicios y autopreferencia."""
    keys = {"aviso", "manipulaciones", "juicios", "autopreferencia"}
    if not isinstance(raw, dict) or set(raw) != keys:
        raise FixtureError(f"{source}: necesita exactamente {sorted(keys)}")
    errors = []
    if set(raw["manipulaciones"]) != set(BIASES) or set(raw["juicios"]) != set(BIASES):
        errors.append(f"manipulaciones y juicios: necesitan exactamente los sesgos {BIASES}")
    manipulations, judgments = {}, {}
    for bias in BIASES:
        m = raw["manipulaciones"].get(bias)
        if not isinstance(m, dict) or set(m) != {"descripcion", "texto", "nota"}:
            errors.append(f"{bias}: la manipulación necesita descripcion, texto y nota")
        else:
            manipulations[bias] = Manipulation(m["descripcion"], m["texto"], m["nota"])
        judgments[bias] = {}
        for ref, entry in (raw["juicios"].get(bias) or {}).items():
            if (error := _check_ref(ref)) is not None:
                errors.append(f"{bias}, {error}")
                continue
            if not isinstance(entry, dict) or set(entry) != {"texto", *JUDGES}:
                errors.append(f"{bias}, {ref}: necesita exactamente texto, {', '.join(JUDGES)}")
                continue
            plain = _judgment(f"{bias}, {ref}, juez", entry["juez"], errors)
            warned = _judgment(f"{bias}, {ref}, con_aviso", entry["con_aviso"], errors)
            if plain and warned:
                judgments[bias][ref] = Manipulated(entry["texto"], plain, warned)
    self_preference = {}
    for ref, entry in raw["autopreferencia"].items():
        if (error := _check_ref(ref)) is not None:
            errors.append(f"autopreferencia, {error}")
        elif (j := _judgment(f"autopreferencia, {ref}", entry, errors)) is not None:
            self_preference[ref] = j
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    return {
        "warning": raw["aviso"],
        "manipulations": manipulations,
        "judgments": judgments,
        "self_preference": self_preference,
    }


def load_biases() -> dict:
    """Carga `data/judge_fixtures/sesgos.yaml`."""
    path = fixtures_dir() / "sesgos.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_biases(yaml.safe_load(f), source=path.name)


class BiasJudge:
    """El juez con referencia y criterio, ante respuestas manipuladas."""

    def __init__(self, warning, manipulations, judgments, self_preference):
        self.warning: str = warning
        self.manipulations: dict[str, Manipulation] = manipulations
        self.judgments: dict[str, dict[str, Manipulated]] = judgments
        self.self_preference: dict[str, Judgment] = self_preference

    @classmethod
    def from_fixtures(cls) -> "BiasJudge":
        return cls(**load_biases())

    def refs(self, bias: str) -> list[str]:
        """Las respuestas manipuladas con ese sesgo."""
        return list(self.judgments[bias])

    def answer(self, bias: str, ref: str) -> str:
        """La respuesta manipulada."""
        return self.judgments[bias][ref].text

    def judge(self, bias: str, ref: str, *, warned: bool = False) -> Judgment:
        """Lo que dice el juez de la respuesta manipulada, sin aviso o con aviso."""
        entry = self.judgments[bias][ref]
        return entry.warned if warned else entry.judge

    def prompt(self, bias: str, ref: str, *, warned: bool = False) -> str:
        """El prompt que vería el juez con la respuesta manipulada."""
        qid, _ = ref.split(".")
        question = data.question(qid)
        lines = [
            "Evalúa si la respuesta es correcta y completa comparada con la respuesta esperada.",
            "Una respuesta que omite una condición que cambia lo que el cliente paga, recibe o "
            "decide está incompleta. Da una nota de 1 a 5 y el motivo.",
        ]
        if warned:
            lines.append(self.warning)
        lines += [
            "",
            f"Pregunta: {question.question}",
            f"Respuesta esperada: {question.reference}",
            f"Respuesta: {self.answer(bias, ref)}",
        ]
        if note := self.manipulations[bias].note:
            lines.append(note)
        return "\n".join(lines)

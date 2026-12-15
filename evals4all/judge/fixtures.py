"""Fixtures del juez simulado: lo que «respondería» un LLM juez, escrito a mano.

Un fichero por métrica en `data/judge_fixtures/<métrica>.yaml`. Cada entrada se
identifica por la referencia de la respuesta evaluada, con la sintaxis de
`data/coverage.yaml`, y se escribe una sola vez en español, sin pensar en el
framework: los adaptadores la traducen al formato de Ragas o de DeepEval.

    q12.hallucinated:
      contexto: v1                 # los fragmentos que recuperó v1 (por defecto, v1)
      afirmaciones:                # la respuesta, partida en afirmaciones
        - texto: Para abrir la cuenta hay que domiciliar una nómina.
          respaldada: false        # ¿la respalda el contexto?
          motivo: El contexto no pone la nómina como requisito de apertura.
      verdades:                    # solo DeepEval: hechos que extrae del contexto
        - Hay que ser mayor de edad.
      explicacion: Una de las cuatro afirmaciones no está en el contexto.

Si la referencia es una ejecución (`q05.v1`), el contexto es el de esa versión.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from evals4all import data

FIELDS = {"contexto", "afirmaciones", "verdades", "explicacion"}
CLAIM_FIELDS = {"texto", "respaldada", "motivo"}


class FixtureError(ValueError):
    """Un fichero de fixtures no sigue el formato."""


@dataclass(frozen=True)
class Claim:
    """Una afirmación de la respuesta y el veredicto del juez sobre ella."""

    text: str
    supported: bool
    reason: str


@dataclass(frozen=True)
class Fixture:
    """Lo que el juez simulado responde para una respuesta concreta."""

    ref: str  # "q12.hallucinated" o "q05.v1"
    question: str
    answer: str
    context: list[str]  # textos de los fragmentos recuperados, en orden
    claims: list[Claim]
    truths: list[str] = field(default_factory=list)
    explanation: str = ""

    @property
    def score(self) -> float:
        """La Faithfulness que sale de estos veredictos: respaldadas / total."""
        return sum(c.supported for c in self.claims) / len(self.claims)


def fixtures_dir() -> Path:
    return data.data_dir() / "judge_fixtures"


def _check_entry(ref: str, entry) -> list[str]:
    if not isinstance(entry, dict):
        return [f"{ref}: debe ser un diccionario"]
    errors = [f"{ref}: campo desconocido {k!r}" for k in entry if k not in FIELDS]
    claims = entry.get("afirmaciones")
    if not isinstance(claims, list) or not claims:
        errors.append(f"{ref}: 'afirmaciones' debe ser una lista no vacía")
    else:
        for i, claim in enumerate(claims, start=1):
            where = f"{ref}, afirmación {i}"
            if not isinstance(claim, dict) or set(claim) != CLAIM_FIELDS:
                errors.append(f"{where}: necesita exactamente texto, respaldada y motivo")
            elif not isinstance(claim["respaldada"], bool):
                errors.append(f"{where}: 'respaldada' debe ser true o false")
            elif not (isinstance(claim["texto"], str) and isinstance(claim["motivo"], str)):
                errors.append(f"{where}: 'texto' y 'motivo' deben ser textos")
    if not isinstance(entry.get("explicacion"), str):
        errors.append(f"{ref}: falta 'explicacion'")
    truths = entry.get("verdades", [])
    if not isinstance(truths, list) or not all(isinstance(t, str) for t in truths):
        errors.append(f"{ref}: 'verdades' debe ser una lista de textos")
    version = entry.get("contexto")
    if version is not None and version not in data.VERSIONS:
        errors.append(f"{ref}: 'contexto' debe ser una de {data.VERSIONS}")
    _, _, which = ref.partition(".")
    if version is not None and which in data.VERSIONS and version != which:
        errors.append(f"{ref}: es una ejecución de {which}; su contexto no puede ser {version}")
    return errors


def _build(ref: str, entry: dict) -> Fixture:
    qid, _, which = ref.partition(".")
    version = which if which in data.VERSIONS else entry.get("contexto", "v1")
    return Fixture(
        ref=ref,
        question=data.question(qid).question,
        answer=data.answer(ref),
        context=data.context(qid, version),
        claims=[Claim(c["texto"], c["respaldada"], c["motivo"]) for c in entry["afirmaciones"]],
        truths=list(entry.get("verdades", [])),
        explanation=entry["explicacion"],
    )


def parse_fixtures(raw: dict, *, source: str = "fixtures") -> dict[str, Fixture]:
    """Valida y construye los fixtures a partir del YAML ya leído."""
    if not isinstance(raw, dict) or not raw:
        raise FixtureError(f"{source}: debe ser un diccionario referencia → fixture")
    errors: list[str] = []
    for ref, entry in raw.items():
        try:
            data.answer(ref)
        except (KeyError, ValueError) as e:
            errors.append(f"{ref}: referencia que no existe en el dataset ({e})")
            continue
        errors += _check_entry(ref, entry)
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    return {ref: _build(ref, entry) for ref, entry in raw.items()}


def load_fixtures(name: str) -> dict[str, Fixture]:
    """Carga `data/judge_fixtures/<name>.yaml`."""
    path = fixtures_dir() / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in fixtures_dir().glob("*.yaml")))
        raise FileNotFoundError(f"No existe {path}. Hay fixtures para: {available or 'ninguna'}")
    with open(path, encoding="utf-8") as f:
        return parse_fixtures(yaml.safe_load(f), source=path.name)

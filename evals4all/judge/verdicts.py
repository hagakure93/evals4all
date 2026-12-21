"""Veredictos del juez simulado de la familia 06 (D-078).

Lo que respondería un LLM juez al evaluar cada respuesta de v1 y v2, en tres
modalidades. Los genera `scripts/build_judge_verdicts.py` en
`data/judge_fixtures/veredictos.yaml`.

    from evals4all.judge.verdicts import load_verdicts

    verdicts = load_verdicts()
    verdicts["q13.v1"]["con_contexto"]  # Verdict(passed=True, score=4, reason="…")
"""

from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir

MODALITIES = ("sin_referencia", "con_referencia", "con_contexto")
FIELDS = {"aprueba", "nota", "motivo"}


@dataclass(frozen=True)
class Verdict:
    """Lo que dice el juez de una respuesta: si aprueba, una nota de 1 a 5 y por qué."""

    passed: bool
    score: int
    reason: str


def _check(ref: str, entry) -> list[str]:
    try:
        qid, version = ref.split(".")
        data.run(qid, version)
    except (KeyError, ValueError) as e:
        return [f"{ref}: no es una ejecución del dataset ({e})"]
    if not isinstance(entry, dict) or set(entry) != set(MODALITIES):
        return [f"{ref}: necesita exactamente las modalidades {MODALITIES}"]
    errors = []
    for modality, verdict in entry.items():
        where = f"{ref}, {modality}"
        if not isinstance(verdict, dict) or set(verdict) != FIELDS:
            errors.append(f"{where}: necesita exactamente aprueba, nota y motivo")
            continue
        if not isinstance(verdict["aprueba"], bool):
            errors.append(f"{where}: 'aprueba' debe ser true o false")
        if verdict["nota"] not in range(1, 6):
            errors.append(f"{where}: 'nota' va de 1 a 5")
        elif verdict["aprueba"] != (verdict["nota"] >= 3):
            errors.append(f"{where}: aprueba con nota 3 o más, y suspende con menos")
        if not isinstance(verdict["motivo"], str) or not verdict["motivo"]:
            errors.append(f"{where}: falta el motivo")
    return errors


def parse_verdicts(raw: dict, *, source: str = "veredictos") -> dict[str, dict[str, Verdict]]:
    """Valida y construye los veredictos a partir del YAML ya leído."""
    if not isinstance(raw, dict) or not raw:
        raise FixtureError(f"{source}: debe ser un diccionario ejecución → modalidades")
    errors = [e for ref, entry in raw.items() for e in _check(ref, entry)]
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    return {
        ref: {m: Verdict(v["aprueba"], v["nota"], v["motivo"]) for m, v in entry.items()}
        for ref, entry in raw.items()
    }


def load_verdicts() -> dict[str, dict[str, Verdict]]:
    """Carga `data/judge_fixtures/veredictos.yaml`: ejecución («q13.v1») → modalidad → veredicto."""
    path = fixtures_dir() / "veredictos.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_verdicts(yaml.safe_load(f), source=path.name)

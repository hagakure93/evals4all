"""Juez simulado para enseñar LLM-as-a-judge sin pagar un LLM (D-039).

Necesita el extra `llm`: `pip install "./evals4all[llm]"`.
"""

from evals4all.judge.fixtures import Claim, Fixture, FixtureError, load_fixtures, parse_fixtures
from evals4all.judge.simulated import JudgeCall, MissingFixture, SimulatedJudge, UnknownStep

__all__ = [
    "Claim",
    "Fixture",
    "FixtureError",
    "JudgeCall",
    "MissingFixture",
    "SimulatedJudge",
    "UnknownStep",
    "load_fixtures",
    "parse_fixtures",
]

"""Traducen un fixture neutro a la salida que espera cada framework en cada paso.

Los frameworks parten una métrica en varios pasos, cada uno con su prompt y su
esquema de salida. El juez reconoce el paso por el nombre del esquema:

- Ragas lo incluye en el mensaje de sistema (p. ej. «StatementGeneratorOutput»).
- DeepEval lo pasa como clase pydantic a `generate(prompt, schema)`.

Para enseñar una métrica nueva con el juez simulado, se añaden aquí sus pasos.
"""

from collections.abc import Callable

from evals4all.judge.fixtures import Fixture

Adapter = Callable[[Fixture], dict]

# ─── Ragas 0.4.4 ───────────────────────────────────────────────────────────

RAGAS: dict[str, Adapter] = {
    # Faithfulness · 1: partir la respuesta en afirmaciones
    "StatementGeneratorOutput": lambda fx: {"statements": [c.text for c in fx.claims]},
    # Faithfulness · 2: ¿respalda el contexto cada afirmación? (1 = sí, 0 = no)
    "NLIStatementOutput": lambda fx: {
        "statements": [
            {"statement": c.text, "reason": c.reason, "verdict": int(c.supported)}
            for c in fx.claims
        ]
    },
}

# ─── DeepEval 4.3.7 ────────────────────────────────────────────────────────

DEEPEVAL: dict[str, Adapter] = {
    # Faithfulness · 1: hechos que contiene el contexto
    "Truths": lambda fx: {"truths": fx.truths},
    # Faithfulness · 2: afirmaciones de la respuesta
    "Claims": lambda fx: {"claims": [c.text for c in fx.claims]},
    # Faithfulness · 3: ¿contradice la afirmación algún hecho del contexto?
    # DeepEval admite "yes", "no" y "borderline" (dudosa), y "borderline" cuenta como fiel
    # salvo con penalize_ambiguous_claims=True. El fixture tiene dos valores: «no
    # respaldada» se traduce a "no", de modo que DeepEval y Ragas dan la misma nota.
    "Verdicts": lambda fx: {
        "verdicts": [
            {"verdict": "yes" if c.supported else "no", "reason": c.reason} for c in fx.claims
        ]
    },
    # Faithfulness · 4: explicación de la puntuación
    "FaithfulnessScoreReason": lambda fx: {"reason": fx.explanation},
}

ADAPTERS: dict[str, dict[str, Adapter]] = {"ragas": RAGAS, "deepeval": DEEPEVAL}

"""Perplexity desde cero, con un modelo de lenguaje pequeño (extra «semantic»).

Un modelo de lenguaje causal lee un texto de izquierda a derecha y, en cada
posición, da una probabilidad a cada token posible como siguiente. La
**sorpresa** de un token es −log p(token | lo anterior). La perplexity es la
exponencial de la sorpresa media:

    perplexity = exp( −(1/N) · Σ log p(tokenᵢ | token₁ … tokenᵢ₋₁) )

Se lee como «entre cuántos tokens dudaba el modelo, de media, en cada paso».
Mide lo **previsible** que es el texto para ese modelo, no si es correcto.

El modelo se carga en float32 para que las cifras sean reproducibles (D-076).
"""

import math
from collections.abc import Sequence
from functools import cache

from evals4all.metrics.semantic import _quiet


@cache
def _causal_model(model: str):
    """Tokenizador y modelo causal, cargados una sola vez, en CPU y en float32."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evals4all.models import get_model

    _quiet()
    hf_id = get_model(model).hf_id
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    encoder = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).eval()
    return tokenizer, encoder


def perplexity_from_log_probs(log_probs: Sequence[float]) -> float:
    """exp de la sorpresa media: exp(−media de los log p), con logaritmos naturales."""
    if not log_probs:
        raise ValueError("Hace falta al menos un token con probabilidad")
    return math.exp(-sum(log_probs) / len(log_probs))


def token_log_probs(
    text: str, *, context: str | None = None, model: str = "qwen_small"
) -> list[tuple[str, float]]:
    """Cada token de `text` con su log p (natural), según el modelo.

    Sin `context`, el primer token no tiene nada delante que lo prediga y no se
    puntúa (como hace transformers con `labels`). Con `context`, se antepone y
    se puntúan todos los tokens de `text`, pero no los del contexto.
    """
    import torch

    tokenizer, encoder = _causal_model(model)
    text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    context_ids = tokenizer(context, add_special_tokens=False)["input_ids"] if context else []
    ids = torch.tensor([context_ids + text_ids])
    with torch.no_grad():
        logits = encoder(ids).logits[0]
    log_probs = torch.log_softmax(logits[:-1], dim=-1)  # la posición i predice el token i + 1
    targets = ids[0, 1:]
    scored = log_probs[torch.arange(len(targets)), targets]
    first = max(len(context_ids), 1)  # el primer token puntuado de `text`
    return [
        (tokenizer.decode([int(targets[i - 1])]), float(scored[i - 1]))
        for i in range(first, ids.shape[1])
    ]


def perplexity(text: str, *, context: str | None = None, model: str = "qwen_small") -> float:
    """Perplexity de `text` según el modelo; con `context`, condicionada a él."""
    return perplexity_from_log_probs(
        [lp for _, lp in token_log_probs(text, context=context, model=model)]
    )

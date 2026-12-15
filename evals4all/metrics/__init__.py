"""Implementaciones desde cero de las métricas: cortas y legibles, no optimizadas.

Cada laboratorio importa de aquí su métrica (sección «Desde cero») y la
compara con la de los frameworks. Llegan a partir del piloto de BLEU (0f).
"""

from evals4all.metrics.tokenize import Tokenizer, tokenize

__all__ = ["Tokenizer", "tokenize"]

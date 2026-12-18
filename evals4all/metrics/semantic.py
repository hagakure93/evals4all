"""Métricas semánticas (familia 03), desde cero cuando se puede.

- `cosine`: el coseno entre dos vectores, con numpy (1 = misma dirección, 0 = nada que ver).
- `embed`: los embeddings de unos textos con un modelo de `evals4all.models` (por defecto,
  MiniLM-L12 multilingüe). Necesita el extra «semantic».
- `similarity`: el coseno entre los embeddings de dos textos.

El modelo se carga una sola vez por sesión y siempre en CPU (D-069), sin barras de progreso
ni avisos de Hugging Face (descargas sin token, pesos sin usar), que no aportan nada al lector.
"""

from collections.abc import Sequence
from functools import cache

import numpy as np

from evals4all.models import get_model


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Producto escalar dividido por el producto de las normas. 0 si algún vector es nulo."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norms) if norms else 0.0


@cache
def _encoder(model: str):
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import SentenceTransformer  # extra «semantic»
    from transformers.utils import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    return SentenceTransformer(get_model(model).hf_id, device="cpu")


def embed(texts: Sequence[str], *, model: str = "minilm") -> np.ndarray:
    """Una fila por texto, sin normalizar (el coseno ya divide por las normas)."""
    return _encoder(model).encode(list(texts), convert_to_numpy=True)


def similarity(a: str, b: str, *, model: str = "minilm") -> float:
    """El coseno entre los embeddings de `a` y `b`."""
    first, second = embed([a, b], model=model)
    return cosine(first, second)

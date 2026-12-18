"""Métricas semánticas (familia 03), desde cero cuando se puede.

- `cosine`: el coseno entre dos vectores, con numpy (1 = misma dirección, 0 = nada que ver).
- `embed`: los embeddings de unos textos con un modelo de `evals4all.models` (por defecto,
  MiniLM-L12 multilingüe). Necesita el extra «semantic».
- `similarity`: el coseno entre los embeddings de dos textos.
- `token_embeddings`, `greedy_match` y `bertscore`: BERTScore desde cero, con un vector por
  token (capa 9 de XLM-RoBERTa base) y el reescalado de la librería `bert-score`.

El modelo se carga una sola vez por sesión y siempre en CPU (D-069), sin barras de progreso
ni avisos de Hugging Face (descargas sin token, pesos sin usar), que no aportan nada al lector.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

from evals4all.models import get_model


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Producto escalar dividido por el producto de las normas. 0 si algún vector es nulo."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norms) if norms else 0.0


def _quiet() -> None:
    from huggingface_hub.utils import logging as hub_logging
    from transformers.utils import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


@cache
def _encoder(model: str):
    from sentence_transformers import SentenceTransformer  # extra «semantic»

    _quiet()
    return SentenceTransformer(get_model(model).hf_id, device="cpu")


def embed(texts: Sequence[str], *, model: str = "minilm") -> np.ndarray:
    """Una fila por texto, sin normalizar (el coseno ya divide por las normas)."""
    return _encoder(model).encode(list(texts), convert_to_numpy=True)


def similarity(a: str, b: str, *, model: str = "minilm") -> float:
    """El coseno entre los embeddings de `a` y `b`."""
    first, second = embed([a, b], model=model)
    return cosine(first, second)


# ─── BERTScore ──────────────────────────────────────────────────────────────

# La capa de XLM-RoBERTa base que usa `bert-score` para el español (de 12).
BERTSCORE_LAYER = 9

# Línea base de `bert-score` 0.3.12 para xlm-roberta-base en español, capa 9 (fichero
# rescale_baseline/es/xlm-roberta-base.tsv): la nota media de dos frases cualesquiera.
BERTSCORE_BASELINE = {"precision": 0.8234212, "recall": 0.823385, "f1": 0.8232284}


@dataclass(frozen=True)
class BERTScore:
    precision: float  # cada token de la respuesta, ¿se parece a alguno de la referencia?
    recall: float  # cada token de la referencia, ¿se parece a alguno de la respuesta?
    f1: float


@cache
def _token_model(model: str):
    from transformers import AutoModel, AutoTokenizer  # extra «semantic»

    _quiet()
    hf_id = get_model(model).hf_id
    return AutoTokenizer.from_pretrained(hf_id), AutoModel.from_pretrained(hf_id).eval()


def token_embeddings(text: str, *, model: str = "xlm_roberta") -> tuple[list[str], np.ndarray]:
    """Los tokens de `text` (con los especiales `<s>` y `</s>` en los extremos) y un vector
    normalizado por token, de la capa `BERTSCORE_LAYER`."""
    import torch

    tokenizer, encoder = _token_model(model)
    ids = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=510)
    with torch.no_grad():
        hidden = encoder(**ids, output_hidden_states=True).hidden_states[BERTSCORE_LAYER][0]
    vectors = hidden.numpy()
    tokens = tokenizer.convert_ids_to_tokens(ids["input_ids"][0])
    return tokens, vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def greedy_match(sim: np.ndarray) -> tuple[float, float, float]:
    """Precision, recall y F1 a partir de la matriz de cosenos (filas: tokens de la respuesta;
    columnas: de la referencia). Cada token se empareja con el más parecido del otro texto.
    Como en `bert-score`, el primer y el último token (los especiales) pueden ser pareja,
    pero no cuentan en la media."""
    precision = float(sim.max(axis=1)[1:-1].mean())
    recall = float(sim.max(axis=0)[1:-1].mean())
    return precision, recall, 2 * precision * recall / (precision + recall)


def bertscore(candidate: str, reference: str, *, rescale: bool = True) -> BERTScore:
    """BERTScore de `candidate` frente a `reference`. Con `rescale`, se resta la línea base:
    (nota − base) / (1 − base), de modo que dos frases cualesquiera den cerca de 0."""
    _, cand = token_embeddings(candidate)
    _, ref = token_embeddings(reference)
    scores = dict(zip(("precision", "recall", "f1"), greedy_match(cand @ ref.T), strict=True))
    if rescale:
        scores = {
            k: (v - BERTSCORE_BASELINE[k]) / (1 - BERTSCORE_BASELINE[k]) for k, v in scores.items()
        }
    return BERTScore(**scores)

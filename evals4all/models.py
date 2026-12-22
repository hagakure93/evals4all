"""Registro de los modelos locales que usan los laboratorios.

Es la fuente única de sus datos (licencia, descarga, memoria). El aviso
«⚙️ Antes de empezar» de cada laboratorio se genera a partir de aquí y del
campo `models` del YAML de la métrica (D-064).

Cifras medidas el 2026-12-14 con Python 3.13, en CPU, cargando cada modelo
en un proceso limpio.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LocalModel:
    """Un modelo que se descarga de Hugging Face y se ejecuta en local, en CPU."""

    key: str  # nombre corto con el que lo citan los YAML de las métricas
    hf_id: str  # repositorio en Hugging Face
    name: str  # nombre legible para el aviso
    kind: str  # qué tipo de modelo es
    license: str
    download_mb: int  # descarga, solo la primera vez
    peak_ram_gb: float  # pico de RAM medido al usarlo
    used_for: str


MODELS: dict[str, LocalModel] = {
    m.key: m
    for m in (
        LocalModel(
            key="minilm",
            hf_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            name="MiniLM-L12 multilingüe",
            kind="embeddings de frases",
            license="Apache 2.0",
            download_mb=471,
            peak_ram_gb=1.3,
            used_for="similitud semántica y métricas RAG con embeddings",
        ),
        LocalModel(
            key="xlm_roberta",
            hf_id="FacebookAI/xlm-roberta-base",
            name="XLM-RoBERTa base",
            kind="embeddings por token",
            license="MIT",
            download_mb=1100,
            peak_ram_gb=1.3,
            used_for="BERTScore en español",
        ),
        LocalModel(
            key="mdeberta_nli",
            hf_id="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
            name="mDeBERTa-v3 NLI multilingüe",
            kind="clasificador NLI",
            license="MIT",
            download_mb=558,
            peak_ram_gb=1.1,
            used_for="detectar afirmaciones no respaldadas (familia 07)",
        ),
        LocalModel(
            key="qwen_small",
            hf_id="Qwen/Qwen2.5-0.5B",
            name="Qwen2.5 0.5B",
            kind="modelo de lenguaje (predice la siguiente palabra)",
            license="Apache 2.0",
            download_mb=988,
            peak_ram_gb=3.3,  # en float32 (D-076), medido el 2026-12-18
            used_for="Perplexity",
        ),
    )
}

# Requisitos mínimos para ejecutar los laboratorios en el ordenador del lector (D-064).
MINIMUM_HARDWARE: dict[str, str] = {
    "RAM": "8 GB en total (4 GB libres)",
    "Disco libre": "5 GB (librerías, modelos y caché)",
    "Python": "3.12 o 3.13",
    "GPU": "no hace falta",
    "Internet": "para instalar y para la primera descarga de cada modelo",
}


def get_model(key: str) -> LocalModel:
    """Devuelve el modelo registrado con ese nombre corto."""
    try:
        return MODELS[key]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise KeyError(f"Modelo desconocido: {key!r}. Registrados: {known}") from None

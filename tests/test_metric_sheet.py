"""Esquema de las fichas de metadatos (`metrics/<id>.yaml`) y registro de modelos."""

import pytest
import yaml

from evals4all import metric_sheet
from evals4all.metric_sheet import MetricSheetError, load_metric, validate
from evals4all.models import MODELS, get_model

VALID = {
    "id": "bertscore",
    "family": "03_semanticas",
    "name": {"es": "BERTScore", "en": "BERTScore"},
    "tagline": {"es": "¿Dicen lo mismo, aunque usen otras palabras?"},
    "summary": {"es": "Empareja cada palabra con la más parecida de la referencia."},
    "formula": {"es": "media de la similitud de cada palabra con su mejor pareja"},
    "inputs": ["answer", "reference"],
    "needs": ["embeddings"],
    "models": ["xlm_roberta"],
    "range": [-1, 1],
    "higher_is_better": True,
    "reference_free": False,
    "underlying": None,
    "relations": {"confused_with": ["rouge"], "complements": ["bleu"]},
    "references": ["https://arxiv.org/abs/1904.09675"],
}


def with_changes(**changes) -> dict:
    sheet = {**VALID, **changes}
    return {k: v for k, v in sheet.items() if v is not ...}


def test_valid_sheet():
    assert validate(VALID) == []


def test_every_metric_sheet_is_valid():
    """Todas las fichas del repositorio siguen el esquema (se añaden a partir de la 0f)."""
    for metric_id in metric_sheet.all_metric_ids():
        load_metric(metric_id)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tagline": ...}, "falta el campo obligatorio 'tagline'"),
        ({"formual": {"es": "x"}}, "campo desconocido 'formual'"),
        ({"family": "rag"}, "no es una familia"),
        ({"name": {"en": "BERTScore"}}, "falta el texto en español"),
        ({"summary": {"es": "x", "fr": "y"}}, "idioma desconocido 'fr'"),
        ({"summary": "texto suelto"}, "diccionario por idioma"),
        ({"inputs": ["answer", "respuesta"]}, "valor desconocido 'respuesta'"),
        ({"range": [1, 0]}, "el mínimo debe ser menor"),
        ({"range": [0]}, "[mínimo, máximo]"),
        ({"higher_is_better": "sí"}, "true o false"),
        ({"id": "BERT-Score"}, "solo minúsculas"),
        ({"models": ["minilm-v2"]}, "valor desconocido 'minilm-v2'"),
        ({"models": ...}, "no declara modelos"),
        ({"needs": ["none"]}, "declara modelos pero"),
        ({"needs": ["none", "llm"], "models": []}, "'none' no se combina"),
        ({"relations": {"parecida_a": ["rouge"]}}, "clave desconocida 'parecida_a'"),
        ({"references": ["arxiv.org/abs/1904.09675"]}, "no es una URL"),
        ({"kind": "concepto"}, "kind: 'concepto' no es válido"),
    ],
)
def test_invalid_sheets(changes, message):
    errors = validate(with_changes(**changes))
    assert any(message in e for e in errors), errors


def test_concept_sheets_only_need_what_they_are():
    """Una ficha conceptual (guía §3.4) no tiene rango ni dirección, pero sí qué es."""
    concept = {k: VALID[k] for k in ("id", "family", "name", "tagline", "summary")}
    assert validate({**concept, "kind": "concept"}) == []
    assert any("'range'" in e for e in validate(concept)), "sin kind, es una métrica"
    errors = validate({"kind": "concept", "id": "x", "family": "00_fundamentos"})
    assert any("'tagline'" in e for e in errors)


def test_unbounded_range_is_allowed():
    assert validate(with_changes(range=[0, None])) == []


def test_load_metric_from_disk(tmp_path, monkeypatch):
    folder = tmp_path / "metrics"
    folder.mkdir()
    (folder / "bertscore.yaml").write_text(yaml.safe_dump(VALID, allow_unicode=True))
    (folder / "otra.yaml").write_text(yaml.safe_dump(VALID, allow_unicode=True))
    monkeypatch.setattr(metric_sheet, "metrics_dir", lambda: folder)

    assert metric_sheet.all_metric_ids() == ["bertscore", "otra"]
    assert load_metric("bertscore")["family"] == "03_semanticas"
    assert metric_sheet.models_for("bertscore") == [MODELS["xlm_roberta"]]
    with pytest.raises(MetricSheetError, match="el fichero se llama otra.yaml"):
        load_metric("otra")
    with pytest.raises(FileNotFoundError):
        load_metric("no_existe")


def test_model_registry():
    for key, model in MODELS.items():
        assert model.key == key
        assert "/" in model.hf_id, "id completo de Hugging Face (organización/modelo)"
        assert model.download_mb > 0 and model.peak_ram_gb > 0
    with pytest.raises(KeyError, match="Registrados"):
        get_model("gpt")

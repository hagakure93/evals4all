"""Recuadros de los notebooks (evals4all.ui)."""

import pytest
import yaml

from evals4all import metric_sheet, ui
from evals4all.models import MINIMUM_HARDWARE, MODELS


def test_inputs_in_summary_card_order():
    block = ui.inputs(answer="Gratis.", question="¿Cuánto cuesta?", context=["Uno", "Dos"])
    assert block.text.splitlines() == [
        "❓ Pregunta: ¿Cuánto cuesta?",
        "💬 Respuesta: Gratis.",
        "📄 Contexto:",
        "  [1] Uno",
        "  [2] Dos",
    ]
    assert "<ol" in block._repr_html_()


def test_inputs_escape_html():
    html = ui.inputs(answer="<script>alert(1)</script>").html
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_unknown_input():
    with pytest.raises(ValueError, match="respuesta"):
        ui.inputs(respuesta="x")


def test_simulated_label():
    block = ui.simulated(0.75)
    assert block.text.startswith("🧪 Resultado simulado: 0.75")
    assert "juez simulado" in block.text
    assert ui.simulated().text.startswith("🧪 Resultado simulado\n")


@pytest.mark.parametrize("kind", ui.BOX_KINDS)
def test_boxes(kind):
    icon, title, _ = ui.BOX_KINDS[kind]
    assert ui.box("Texto.", kind).text == f"{icon} {title}. Texto."


def test_unknown_box():
    with pytest.raises(ValueError, match="nota"):
        ui.box("x", "peligro")


def test_before_you_start_from_models():
    text = ui.before_you_start(models=["minilm"]).text
    assert text.startswith("⚙️ Antes de empezar. Este laboratorio descarga y ejecuta en local un")
    assert "MiniLM-L12 multilingüe" in text
    assert "471 MB" in text and "1,3 GB de RAM" in text
    assert "Google Colab" in text
    for requirement in MINIMUM_HARDWARE.values():
        assert requirement in text


def test_before_you_start_several_models_without_repeats():
    text = ui.before_you_start(models=["xlm_roberta", "minilm", "xlm_roberta"]).text
    assert "2 modelos pequeños" in text
    assert text.count("XLM-RoBERTa") == 1
    assert "1,1 GB solo la primera vez" in text


def test_before_you_start_from_metric_yaml(tmp_path, monkeypatch):
    sheet = {
        "id": "bertscore",
        "family": "03_semanticas",
        "name": {"es": "BERTScore"},
        "tagline": {"es": "¿Dicen lo mismo?"},
        "summary": {"es": "Compara palabras por significado."},
        "formula": {"es": "similitud media de cada palabra con su mejor pareja"},
        "inputs": ["answer", "reference"],
        "needs": ["embeddings"],
        "models": ["xlm_roberta"],
        "range": [-1, 1],
        "higher_is_better": True,
        "reference_free": False,
    }
    (tmp_path / "bertscore.yaml").write_text(yaml.safe_dump(sheet, allow_unicode=True))
    monkeypatch.setattr(metric_sheet, "metrics_dir", lambda: tmp_path)
    assert MODELS["xlm_roberta"].name in ui.before_you_start("bertscore").text


def test_before_you_start_without_models():
    with pytest.raises(ValueError, match="no necesita el aviso"):
        ui.before_you_start(models=[])


def test_show_prints_outside_jupyter(capsys, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_ipython(name, *args, **kwargs):
        if name.startswith("IPython"):
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ipython)
    ui.box("Hola.").show()
    assert capsys.readouterr().out == "📝 Nota. Hola.\n"

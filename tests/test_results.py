"""Resultados de los laboratorios para la web (D-048)."""

import json

import pytest

from evals4all import results


@pytest.fixture
def tmp_results(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "results_dir", lambda: tmp_path)
    return tmp_path


def test_save_is_deterministic_and_rounded(tmp_results):
    values = {"q02.good": 1, "q01.paraphrase": 0.183219, "nota": "texto"}
    path = results.save_results("bleu", values, notebook="notebooks/02_lexicas/bleu.ipynb")
    assert path == tmp_results / "bleu.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert list(saved["values"]) == ["nota", "q01.paraphrase", "q02.good"]
    assert saved["values"]["q01.paraphrase"] == 0.1832
    first = path.read_text(encoding="utf-8")
    results.save_results("bleu", dict(reversed(values.items())), notebook=saved["notebook"])
    assert path.read_text(encoding="utf-8") == first, "mismo contenido, mismo fichero"


@pytest.mark.parametrize(
    ("metric", "values", "error"),
    [
        ("BLEU", {"a": 1}, "id de métrica"),
        ("bleu", {}, "No hay resultados"),
        ("bleu", {"con espacio": 1}, "Claves no válidas"),
        ("bleu", {"a": float("nan")}, "finito"),
        ("bleu", {"a": True}, "números o textos"),
        ("bleu", {"a": [1, 2]}, "números o textos"),
    ],
)
def test_invalid_results(metric, values, error):
    with pytest.raises((ValueError, TypeError), match=error):
        results.render_results(metric, values, notebook="x")


def test_committed_results_are_well_formed():
    """Los JSON de la web tienen el formato que escribe save_results (no se editan a mano)."""
    for path in sorted(results.results_dir().glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["metric"] == path.stem
        rendered = results.render_results(path.stem, saved["values"], notebook=saved["notebook"])
        assert path.read_text(encoding="utf-8") == rendered, f"{path.name} se ha editado a mano"

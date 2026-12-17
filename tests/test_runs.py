"""Ejecuciones simuladas, etiquetas de los anotadores y tabla de cobertura.

Si cambias data/golden.jsonl o la tabla de scripts/build_runs.py, regenera:

    uv run python scripts/build_runs.py
"""

import importlib.util
import json

import pytest
import yaml
from conftest import DATA, ROOT

CORE_FAMILIES = {
    "00_fundamentos",
    "01_clasificacion",
    "02_lexicas",
    "03_semanticas",
    "04_recuperacion",
    "05_deterministas",
    "06_llm_as_a_judge",
    "08_rag",
    "12_estadistica",
}
WHOLE_DATASET_REFS = {"runs", "human_labels"}


def load_jsonl(name: str) -> list[dict]:
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


GOLDEN = {q["id"]: q for q in load_jsonl("golden.jsonl")}
RUNS = {v: load_jsonl(f"runs/{v}.jsonl") for v in ("v1", "v2")}
LABELS = load_jsonl("human_labels.jsonl")


def test_generated_files_are_up_to_date():
    spec = importlib.util.spec_from_file_location("build_runs", ROOT / "scripts/build_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, text in module.build().items():
        on_disk = (DATA / name).read_text(encoding="utf-8")
        assert on_disk == text, f"data/{name} está desactualizado: ejecuta scripts/build_runs.py"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_runs_match_golden(version):
    runs = RUNS[version]
    assert [r["id"] for r in runs] == list(GOLDEN), "una ejecución por pregunta, en orden"
    for r in runs:
        q = GOLDEN[r["id"]]
        assert r["version"] == version
        assert r["answer"] == q["answers"][r["answer_variant"]]
        assert r["retrieved"] == q["retrieved"][version]
        assert 0 < r["ttft_ms"] <= r["latency_ms"]
        assert r["tokens"]["prompt"] > 0 and r["tokens"]["completion"] > 0
        assert r["cost_eur"] > 0
        assert r["feedback"] in {"up", "down", None}


def test_actions():
    """La acción de cada respuesta, con la que la abstención se evalúa como un clasificador."""
    from evals4all.data import ACTIONS

    for version, runs in RUNS.items():
        for r in runs:
            assert r["action"] in ACTIONS
            if r["answer_variant"] != "abstention":
                assert r["action"] in {"answer", "refuse"}, (r["id"], version)
    refusals = {(r["id"], v) for v, runs in RUNS.items() for r in runs if r["action"] == "refuse"}
    assert refusals == {("q08", "v2"), ("q21", "v2")}, "v2 rechaza de más en q08 y q21"


def test_two_annotators_per_run():
    seen: dict[tuple[str, str], set[str]] = {}
    for label in LABELS:
        assert isinstance(label["pass"], bool)
        seen.setdefault((label["id"], label["version"]), set()).add(label["annotator"])
    expected = {(qid, v) for qid in GOLDEN for v in ("v1", "v2")}
    assert set(seen) == expected
    assert all(annotators == {"A", "B"} for annotators in seen.values())


def test_coverage_has_no_gaps():
    with open(DATA / "coverage.yaml", encoding="utf-8") as f:
        coverage = yaml.safe_load(f)
    assert set(coverage) == CORE_FAMILIES, "cada familia del núcleo necesita su entrada"
    for family, lessons in coverage.items():
        assert lessons, f"{family}: sin fallos que enseñar"
        for lesson in lessons:
            assert lesson["fallo"] and lesson["casos"], f"{family}: fallo sin casos"
            for ref in lesson["casos"]:
                check_ref(ref)


def check_ref(ref: str) -> None:
    if ref in WHOLE_DATASET_REFS:
        return
    qid, _, detail = ref.partition(".")
    assert qid in GOLDEN, f"pregunta desconocida: {ref}"
    if detail in {"v1", "v2"} or not detail:
        return
    assert detail in GOLDEN[qid]["answers"], f"variante inexistente: {ref}"

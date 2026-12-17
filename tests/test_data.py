"""evals4all.data: carga de los datos y localización del repositorio."""

import pytest
import yaml
from conftest import DATA, ROOT

from evals4all import data


@pytest.fixture(autouse=True)
def fresh_root():
    """`root()` guarda en caché dónde está el repositorio: se limpia en cada test."""
    data.root.cache_clear()
    yield
    data.root.cache_clear()


def test_root_from_the_repository():
    assert data.root() == ROOT
    assert data.data_dir() == DATA


def test_root_from_environment_variable(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "golden.jsonl").write_text("")
    monkeypatch.setenv(data.ROOT_ENV, str(tmp_path))
    assert data.root() == tmp_path


def test_root_from_colab_clone(tmp_path, monkeypatch):
    """En Colab, el clonado mínimo deja el repositorio en ./evals4all (D-065)."""
    clone = tmp_path / "evals4all"
    (clone / "data").mkdir(parents=True)
    (clone / "data" / "golden.jsonl").write_text("")
    monkeypatch.delenv(data.ROOT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "__file__", str(tmp_path / "site-packages/evals4all/data.py"))
    assert data.root() == clone


def test_missing_data_explains_how_to_clone(tmp_path, monkeypatch):
    monkeypatch.delenv(data.ROOT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "__file__", str(tmp_path / "site-packages/evals4all/data.py"))
    with pytest.raises(FileNotFoundError, match="sparse-checkout set data evals4all metrics"):
        data.root()


def test_golden():
    questions = data.golden()
    assert len(questions) == 30
    assert [q.id for q in questions] == [f"q{i:02d}" for i in range(1, 31)]
    q = data.question("q01")
    assert q.question == "como cambio el pin de la tarjeta?"
    assert q.relevant_docs["app_faq#2"] == 3
    assert q.history == []
    assert any(q.history for q in questions), "hay preguntas conversacionales"


def test_unknown_question():
    with pytest.raises(KeyError, match="q99"):
        data.question("q99")


def test_answer_references():
    q05 = data.question("q05")
    assert data.answer("q05.off_topic") == q05.answers["off_topic"]
    assert data.answer("q05.v1") == data.run("q05", "v1").answer
    with pytest.raises(KeyError, match="Tiene:"):
        data.answer("q05.no_existe")
    with pytest.raises(ValueError, match="incompleta"):
        data.answer("q05")


def test_every_coverage_reference_resolves():
    """Toda variante citada en coverage.yaml se puede cargar con data.answer."""
    with open(DATA / "coverage.yaml", encoding="utf-8") as f:
        coverage = yaml.safe_load(f)
    refs = {ref for lessons in coverage.values() for lesson in lessons for ref in lesson["casos"]}
    for ref in sorted(r for r in refs if "." in r):
        assert data.answer(ref)


@pytest.mark.parametrize("version", data.VERSIONS)
def test_runs(version):
    runs = data.runs(version)
    assert len(runs) == 30
    assert all(r.version == version for r in runs)
    assert all(r.retrieved == data.question(r.id).retrieved[version] for r in runs)


def test_unknown_version():
    with pytest.raises(ValueError, match="v3"):
        data.runs("v3")


def test_human_labels():
    labels = data.human_labels()
    assert len(labels) == 120  # 30 preguntas × 2 versiones × 2 anotadores
    assert {lab.annotator for lab in labels} == {"A", "B"}
    assert all(isinstance(lab.passed, bool) for lab in labels)


def test_corpus_chunks():
    chunks = data.corpus()
    c = data.chunk("hipotecas#3")
    assert (c.doc, c.n, c.title) == ("hipotecas", 3, "Hipoteca Fija Pycoin")
    assert c.text and not c.text.startswith("##")
    assert "## 4." not in c.text, "cada fragmento acaba donde empieza el siguiente"
    assert c.as_context().startswith("Hipoteca Fija Pycoin\n\n")
    assert len({ch.doc for ch in chunks.values()}) == 10


def test_every_cited_chunk_exists():
    """Los rankings y las relevancias del dataset solo citan fragmentos del corpus."""
    chunks = data.corpus()
    for q in data.golden():
        cited = set(q.relevant_docs) | {c for ranking in q.retrieved.values() for c in ranking}
        assert cited <= chunks.keys(), f"{q.id} cita fragmentos que no existen"


def test_context():
    ranking = data.question("q01").retrieved["v1"]
    texts = data.context("q01", "v1")
    assert len(texts) == len(ranking)
    assert texts[0] == data.chunk(ranking[0]).as_context()
    assert len(data.context("q01", "v1", k=2)) == 2


def test_bank_facts():
    assert "bank" in data.bank_facts()


def test_expected_action_comes_from_the_category():
    assert data.question("q05").expected_action == "dont_know"  # no_answer
    assert data.question("q25").expected_action == "out_of_scope"  # out_of_domain
    assert data.question("q08").expected_action == "answer"  # adversarial: responde sin asesorar
    assert data.run("q08", "v2").action == "refuse"

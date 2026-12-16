"""Carga de los datos de Banco Pycoin (entidad ficticia).

Uso habitual en un laboratorio:

    from evals4all import data

    q = data.question("q05")
    data.answer("q05.off_topic")     # una variante de respuesta del dataset
    data.answer("q05.v1")            # la respuesta que dio el sistema v1
    data.context("q05", "v1")        # los fragmentos que recuperó v1

Las referencias a casos usan la misma sintaxis que `data/coverage.yaml`.

`pip install` instala solo el código: los datos llegan con un clonado mínimo del
repositorio (D-065). `root()` explica cómo hacerlo si no los encuentra.
"""

import json
import os
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import yaml

ROOT_ENV = "EVALS4ALL_ROOT"
VERSIONS = ("v1", "v2")
_MARKER = Path("data") / "golden.jsonl"
_SECTION = re.compile(r"^## (\d+)\. (.+)$", flags=re.MULTILINE)

CLONE_HELP = """\
No encuentro los datos de Evals4all (la carpeta data/ con golden.jsonl).

En Google Colab, ejecuta antes esta celda (descarga lo mínimo, unos 500 KB):

    !git clone --depth 1 --filter=blob:none --sparse https://github.com/hagakure93/evals4all
    !git -C evals4all sparse-checkout set data evals4all metrics

En tu ordenador, abre el notebook desde dentro del repositorio clonado o indica
dónde está con la variable de entorno {env}.
"""


# ─── Localizar el repositorio ──────────────────────────────────────────────


def _candidates() -> list[Path]:
    """Sitios donde buscar, en orden de preferencia."""
    found: list[Path] = []
    if env := os.environ.get(ROOT_ENV):
        found.append(Path(env).expanduser())
    # Instalación editable o ejecución desde el propio repositorio.
    found.append(Path(__file__).resolve().parent.parent)
    # El notebook se abre dentro del repositorio (o en una subcarpeta).
    cwd = Path.cwd()
    found.extend([cwd, *cwd.parents])
    # Colab: el clonado mínimo deja el repositorio en ./evals4all.
    found.append(cwd / "evals4all")
    return found


@cache
def root() -> Path:
    """Carpeta raíz del repositorio: la que contiene data/ y metrics/."""
    for candidate in _candidates():
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(CLONE_HELP.format(env=ROOT_ENV))


def data_dir() -> Path:
    """La carpeta data/ con el corpus, el dataset y las ejecuciones."""
    return root() / "data"


def _read_jsonl(relative: str) -> list[dict]:
    with open(data_dir() / relative, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ─── Tipos ─────────────────────────────────────────────────────────────────

# Lo que hace una respuesta (Run.action) y lo que debería hacer (Question.expected_action).
# Con ellas, la decisión de abstenerse se evalúa como un clasificador (familia 01).
ACTIONS = ("answer", "dont_know", "out_of_scope", "refuse")
EXPECTED_ACTION = {"no_answer": "dont_know", "out_of_domain": "out_of_scope"}


@dataclass(frozen=True)
class Question:
    """Una pregunta del dataset dorado (`data/golden.jsonl`)."""

    id: str
    category: str
    difficulty: str
    question: str
    reference: str  # la respuesta correcta, escrita a mano
    relevant_docs: dict[str, int]  # fragmento → relevancia graduada (0-3)
    retrieved: dict[str, list[str]]  # versión → ranking de fragmentos recuperados
    answers: dict[str, str]  # variante → texto de la respuesta
    teaches: str  # qué enseña esta pregunta
    history: list[dict] = field(default_factory=list)  # turnos previos, si es conversacional

    @property
    def expected_action(self) -> str:
        """Lo que debería hacer el asistente: decir que no tiene el dato (no_answer),
        que la pregunta no es asunto del banco (out_of_domain) o responder (el resto)."""
        return EXPECTED_ACTION.get(self.category, "answer")


@dataclass(frozen=True)
class Run:
    """Lo que hizo una versión del sistema con una pregunta (`data/runs/`)."""

    id: str
    version: str
    answer_variant: str
    action: str  # answer, dont_know, out_of_scope o refuse (ver ACTIONS)
    answer: str
    retrieved: list[str]
    latency_ms: int
    ttft_ms: int  # tiempo hasta el primer token
    llm_calls: int
    tokens: dict[str, int]  # {"prompt": …, "completion": …}
    cost_eur: float
    feedback: str | None  # "up", "down" o None si el usuario no votó


@dataclass(frozen=True)
class Label:
    """El juicio de un anotador humano sobre una respuesta (`data/human_labels.jsonl`)."""

    id: str
    version: str
    annotator: str
    passed: bool  # en el fichero se llama "pass", que es palabra reservada en Python


@dataclass(frozen=True)
class Chunk:
    """Un fragmento recuperable del corpus: una sección «## N. Título» de un documento."""

    id: str  # "hipotecas#3"
    doc: str  # "hipotecas"
    n: int  # 3
    title: str  # "Hipoteca Fija Pycoin"
    text: str  # el cuerpo de la sección, sin el título

    def as_context(self) -> str:
        """Título y cuerpo juntos: lo que se le pasa al LLM como contexto."""
        return f"{self.title}\n\n{self.text}"


# ─── Cargas (con caché: los ficheros no cambian durante la sesión) ─────────


@cache
def _golden() -> dict[str, Question]:
    return {q["id"]: Question(**q) for q in _read_jsonl("golden.jsonl")}


@cache
def _runs(version: str) -> dict[str, Run]:
    if version not in VERSIONS:
        raise ValueError(f"Versión desconocida: {version!r}. Hay: {', '.join(VERSIONS)}")
    return {r["id"]: Run(**r) for r in _read_jsonl(f"runs/{version}.jsonl")}


@cache
def _labels() -> tuple[Label, ...]:
    rows = _read_jsonl("human_labels.jsonl")
    return tuple(
        Label(id=r["id"], version=r["version"], annotator=r["annotator"], passed=r["pass"])
        for r in rows
    )


def _split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text
    _, header, body = text.split("---\n", 2)
    return yaml.safe_load(header) or {}, body


@cache
def _corpus() -> dict[str, Chunk]:
    chunks: dict[str, Chunk] = {}
    for path in sorted((data_dir() / "corpus").glob("*.md")):
        meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
        doc = meta.get("id", path.stem)
        sections = list(_SECTION.finditer(body))
        for i, match in enumerate(sections):
            end = sections[i + 1].start() if i + 1 < len(sections) else len(body)
            n = int(match.group(1))
            chunk_id = f"{doc}#{n}"
            chunks[chunk_id] = Chunk(
                id=chunk_id,
                doc=doc,
                n=n,
                title=match.group(2).strip(),
                text=body[match.end() : end].strip(),
            )
    return chunks


# ─── API pública ───────────────────────────────────────────────────────────


def golden() -> list[Question]:
    """Las 30 preguntas del dataset dorado, en orden."""
    return list(_golden().values())


def question(qid: str) -> Question:
    """Una pregunta por su id ("q05")."""
    try:
        return _golden()[qid]
    except KeyError:
        raise KeyError(f"No existe la pregunta {qid!r}. Van de q01 a q30.") from None


def runs(version: str) -> list[Run]:
    """Las ejecuciones de una versión ("v1" o "v2"), una por pregunta y en orden."""
    return list(_runs(version).values())


def run(qid: str, version: str) -> Run:
    """La ejecución de una versión con una pregunta."""
    question(qid)  # error claro si la pregunta no existe
    return _runs(version)[qid]


def human_labels() -> list[Label]:
    """Las etiquetas de los dos anotadores humanos (A y B) sobre v1 y v2."""
    return list(_labels())


def corpus() -> dict[str, Chunk]:
    """Todos los fragmentos del corpus, por id ("app_faq#2")."""
    return dict(_corpus())


def chunk(chunk_id: str) -> Chunk:
    """Un fragmento del corpus por su id ("hipotecas#3")."""
    try:
        return _corpus()[chunk_id]
    except KeyError:
        raise KeyError(f"No existe el fragmento {chunk_id!r} en data/corpus/.") from None


def context(qid: str, version: str, k: int | None = None) -> list[str]:
    """Los textos de los fragmentos que recuperó una versión, en orden de ranking.

    Con `k`, solo los k primeros (lo que de verdad llegaría al LLM).
    """
    ids = question(qid).retrieved[version]
    return [chunk(c).as_context() for c in ids[:k]]


def answer(ref: str) -> str:
    """El texto de una respuesta a partir de su referencia.

    - "q05.off_topic": una variante de respuesta del dataset dorado.
    - "q05.v1": la respuesta que dio esa versión del sistema.
    """
    qid, sep, which = ref.partition(".")
    if not sep or not which:
        raise ValueError(f"Referencia incompleta: {ref!r}. Usa 'q05.off_topic' o 'q05.v1'.")
    if which in VERSIONS:
        return run(qid, which).answer
    answers = question(qid).answers
    try:
        return answers[which]
    except KeyError:
        options = ", ".join(answers)
        raise KeyError(f"{qid} no tiene la variante {which!r}. Tiene: {options}") from None


@cache
def bank_facts() -> dict:
    """La ficha técnica de Banco Pycoin: la fuente única de sus cifras."""
    with open(data_dir() / "bank_facts.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

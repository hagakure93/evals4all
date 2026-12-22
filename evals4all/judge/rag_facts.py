"""Capa común de hechos de la familia RAG (D-083).

Lee `data/judge_fixtures/rag_hechos.yaml`, escrita a mano: la referencia de cada pregunta
y las respuestas de v1 y v2 partidas en afirmaciones, con los fragmentos del corpus que
respaldan cada una y, para las de las respuestas, si coinciden con la referencia, la
contradicen o sobran. De aquí salen los juicios simulados de Context Precision, Context
Recall, Faithfulness y las métricas que comparan con la referencia.

    from evals4all.judge.rag_facts import load_facts

    facts = load_facts()
    facts.reference["q13"]          # afirmaciones de la referencia
    facts.answers["q13.v1"]         # afirmaciones de la respuesta de v1
    facts.useful_chunks("q13")      # fragmentos que respaldan la referencia
"""

from dataclasses import dataclass

import yaml

from evals4all import data
from evals4all.judge.fixtures import FixtureError, fixtures_dir

RELATIONS = ("coincide", "contradice", "sobra")
VERSIONS = ("v1", "v2")


@dataclass(frozen=True)
class Statement:
    """Una afirmación y los fragmentos del corpus que la respaldan."""

    text: str
    chunks: tuple[str, ...]

    def supported_by(self, chunks) -> bool:
        """Si alguno de estos fragmentos la respalda."""
        return any(c in chunks for c in self.chunks)


@dataclass(frozen=True)
class AnswerStatement(Statement):
    """Una afirmación de una respuesta, comparada con la referencia."""

    relation: str  # coincide, contradice o sobra
    matches: tuple[int, ...]  # con qué afirmaciones de la referencia (vacío si sobra)


@dataclass(frozen=True)
class Facts:
    reference: dict[str, tuple[Statement, ...]]  # q01 → afirmaciones de la referencia
    answers: dict[str, tuple[AnswerStatement, ...]]  # q01.v1 → afirmaciones de la respuesta

    def useful_chunks(self, qid: str) -> set[str]:
        """Los fragmentos que respaldan alguna afirmación de la referencia."""
        return {c for s in self.reference[qid] for c in s.chunks}


def _chunks(where: str, value, corpus, errors) -> tuple[str, ...]:
    if not isinstance(value, list):
        errors.append(f"{where}: fragmentos debe ser una lista")
        return ()
    unknown = [c for c in value if c not in corpus]
    if unknown:
        errors.append(f"{where}: fragmentos que no están en el corpus: {unknown}")
    if len(set(value)) != len(value):
        errors.append(f"{where}: fragmentos repetidos")
    return tuple(value)


def _statement(where: str, raw, corpus, errors) -> Statement | None:
    if not isinstance(raw, dict) or not raw.get("texto"):
        errors.append(f"{where}: cada afirmación necesita texto")
        return None
    return Statement(raw["texto"], _chunks(where, raw.get("fragmentos"), corpus, errors))


def _answer_statement(where: str, raw, corpus, n_reference: int, errors):
    base = _statement(where, raw, corpus, errors)
    if base is None:
        return None
    extra = set(raw) - {"texto", "fragmentos", "frente_a_referencia", "afirmaciones"}
    if extra:
        errors.append(f"{where}: campos desconocidos {sorted(extra)}")
    relation = raw.get("frente_a_referencia")
    matches = raw.get("afirmaciones", [])
    if relation not in RELATIONS:
        errors.append(f"{where}: frente_a_referencia es {', '.join(RELATIONS)}")
    elif relation == "sobra" and matches:
        errors.append(f"{where}: una afirmación que sobra no apunta a la referencia")
    elif relation != "sobra" and (
        not isinstance(matches, list)
        or not matches
        or any(not isinstance(i, int) or not 0 <= i < n_reference for i in matches)
    ):
        errors.append(
            f"{where}: afirmaciones debe dar posiciones de la referencia (0 a {n_reference - 1})"
        )
    return AnswerStatement(base.text, base.chunks, relation, tuple(matches or ()))


def parse_facts(raw: dict, *, source: str = "rag_hechos") -> Facts:
    """Valida el YAML ya leído y devuelve los hechos, con los atajos resueltos."""
    corpus = data.corpus()
    questions = {q.id: q for q in data.golden()}
    errors = []
    if not isinstance(raw, dict) or set(raw) != set(questions):
        missing = sorted(set(questions) - set(raw or {}))
        extra = sorted(set(raw or {}) - set(questions))
        raise FixtureError(
            f"{source}: necesita las 30 preguntas (faltan {missing}, sobran {extra})"
        )
    reference, answers = {}, {}
    for qid, entry in raw.items():
        if not isinstance(entry, dict) or set(entry) != {"referencia", *VERSIONS}:
            errors.append(f"{qid}: necesita exactamente referencia, v1 y v2")
            continue
        statements = [
            _statement(f"{qid}.referencia[{i}]", s, corpus, errors)
            for i, s in enumerate(entry["referencia"] or [])
        ]
        if not statements:
            errors.append(f"{qid}.referencia: no tiene afirmaciones")
        reference[qid] = tuple(s for s in statements if s is not None)
        n = len(reference[qid])
        for version in VERSIONS:  # primero, las respuestas escritas afirmación por afirmación
            ref, value = f"{qid}.{version}", entry[version]
            if isinstance(value, list) and value:
                parsed = [
                    _answer_statement(f"{ref}[{i}]", s, corpus, n, errors)
                    for i, s in enumerate(value)
                ]
                answers[ref] = tuple(s for s in parsed if s is not None)
        for version in VERSIONS:  # después, los atajos
            ref, value = f"{qid}.{version}", entry[version]
            if isinstance(value, list) and value:
                continue
            if value == "referencia":
                if data.answer(ref) != questions[qid].reference:
                    errors.append(f"{ref}: no es la referencia palabra por palabra")
                answers[ref] = tuple(
                    AnswerStatement(s.text, s.chunks, "coincide", (i,))
                    for i, s in enumerate(reference[qid])
                )
            elif value in VERSIONS and isinstance(entry[value], list):
                other = f"{qid}.{value}"
                if data.answer(ref) != data.answer(other):
                    errors.append(f"{ref}: no responde igual que {other}")
                answers[ref] = answers.get(other, ())
            else:
                errors.append(f"{ref}: necesita afirmaciones, «referencia» o la otra versión")
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    in_order = {f"{qid}.{v}": answers[f"{qid}.{v}"] for qid in questions for v in VERSIONS}
    return Facts(reference, in_order)


def load_facts() -> Facts:
    """Carga `data/judge_fixtures/rag_hechos.yaml`."""
    path = fixtures_dir() / "rag_hechos.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_facts(yaml.safe_load(f), source=path.name)


# ─── Entidades, para Context Entity Recall ────────────────────────────────


@dataclass(frozen=True)
class Entities:
    """Las entidades de cada fragmento y de cada referencia, con la forma exacta del texto."""

    chunks: dict[str, tuple[str, ...]]  # app_faq#1 → entidades del fragmento (con su título)
    references: dict[str, tuple[str, ...]]  # q01 → entidades de la referencia

    def of_context(self, chunk_ids) -> tuple[str, ...]:
        """Las entidades de unos fragmentos, en orden y sin repetir."""
        return tuple(dict.fromkeys(e for c in chunk_ids for e in self.chunks[c]))


def parse_entities(raw: dict, *, source: str = "rag_entidades") -> Entities:
    """Valida el YAML ya leído: cada entidad aparece tal cual en su texto."""
    corpus = data.corpus()
    questions = {q.id: q for q in data.golden()}
    if not isinstance(raw, dict) or set(raw) != {"fragmentos", "referencias"}:
        raise FixtureError(f"{source}: necesita exactamente fragmentos y referencias")
    errors = []
    if set(raw["fragmentos"]) != set(corpus):
        errors.append("fragmentos: necesita los 36 fragmentos del corpus, ni más ni menos")
    if set(raw["referencias"]) != set(questions):
        errors.append("referencias: necesita las 30 preguntas, ni más ni menos")
    texts = {c: corpus[c].as_context() for c in raw["fragmentos"] if c in corpus}
    texts |= {q: questions[q].reference for q in raw["referencias"] if q in questions}
    for section in ("fragmentos", "referencias"):
        for key, entities in raw[section].items():
            if not isinstance(entities, list) or not all(isinstance(e, str) for e in entities):
                errors.append(f"{section}.{key}: debe ser una lista de textos")
            elif key in texts:
                missing = [e for e in entities if e not in texts[key]]
                if missing:
                    errors.append(f"{section}.{key}: no aparecen tal cual en el texto: {missing}")
    if errors:
        raise FixtureError(f"{source}:\n  - " + "\n  - ".join(errors))
    return Entities(
        {c: tuple(v) for c, v in raw["fragmentos"].items()},
        {q: tuple(v) for q, v in raw["referencias"].items()},
    )


def load_entities() -> Entities:
    """Carga `data/judge_fixtures/rag_entidades.yaml`."""
    path = fixtures_dir() / "rag_entidades.yaml"
    with open(path, encoding="utf-8") as f:
        return parse_entities(yaml.safe_load(f), source=path.name)

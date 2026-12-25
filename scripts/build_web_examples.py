"""Genera los ejemplos de las piezas interactivas de la web (web/src/data/examples/).

Las calculadoras de la web arrancan con casos reales del curso: los textos del
dataset dorado, los rankings de las dos versiones del buscador y los veredictos
del juez simulado de Faithfulness. Este script los copia de su fuente para que
nadie los escriba a mano:

    uv run python scripts/build_web_examples.py

`tests/test_web_examples.py` comprueba que los ficheros de la web coinciden con
lo que genera este script. Las cifras que salen de estos casos las vuelve a
calcular la web al compilar y las compara con las de los laboratorios (D-048).
"""

import json
import re
from pathlib import Path

from evals4all import data

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web/src/data/examples"

# Calculadora léxica: referencia y respuestas de q01, q12 y q13 (las de las fichas).
LEXICAL = {
    "q01": ["good", "paraphrase", "incomplete", "off_topic", "hallucinated"],
    "q12": ["paraphrase", "hallucinated"],
    "q13": ["wrong_number", "incomplete"],
}

# Ranking: las preguntas que usan las fichas de la familia 04.
RETRIEVAL = ["q03", "q19", "q10", "q11", "q28", "q01"]

# Faithfulness: inventa un requisito, copia el folleto caducado, inventa un precio
# y se abstiene (bien) del mismo precio.
FAITHFULNESS = ["q12.v1", "q13.v1", "q05.v1", "q05.v2"]

# Diagnóstico de un RAG: las preguntas de los casos (las métricas salen del laboratorio).
DIAGNOSIS = ["q13", "q03", "q14", "q12", "q17", "q20"]


def _doc_titles() -> dict[str, str]:
    titles = {}
    for path in sorted((ROOT / "data/corpus").glob("*.md")):
        match = re.search(r"^title: (.+)$", path.read_text(encoding="utf-8"), re.M)
        titles[path.stem] = match.group(1).strip()
    return titles


def lexical() -> list[dict]:
    out = []
    for qid, variants in LEXICAL.items():
        q = data.question(qid)
        out.append(
            {
                "id": qid,
                "question": q.question,
                "reference": q.reference,
                "answers": {v: q.answers[v] for v in variants},
            }
        )
    return out


def retrieval() -> list[dict]:
    titles = _doc_titles()
    out = []
    for qid in RETRIEVAL:
        q = data.question(qid)
        ids = sorted({*q.relevant_docs, *q.retrieved["v1"], *q.retrieved["v2"]})
        chunks = {}
        for cid in ids:
            chunk = data.chunk(cid)
            chunks[cid] = {"doc": titles[chunk.doc], "title": chunk.title}
        out.append(
            {
                "id": qid,
                "question": q.question,
                "history": bool(q.history),
                "grades": q.relevant_docs,
                "rankings": {v: q.retrieved[v] for v in ("v1", "v2")},
                "chunks": chunks,
            }
        )
    return out


def faithfulness() -> list[dict]:
    from evals4all.judge.rag import RagJudge

    judge = RagJudge.from_fixtures()
    out = []
    for key in FAITHFULNESS:
        qid, version = key.split(".")
        run = data.run(qid, version)
        statements = judge.facts.answers[key]
        verdicts = judge.faithfulness_verdicts(key, run.retrieved)
        out.append(
            {
                "id": key,
                "question": data.question(qid).question,
                "answer": run.answer,
                "claims": [
                    {
                        "text": v["statement"],
                        "ragas": v["verdict"],
                        "deepeval": v["deepeval"],
                        "reason": v["reason"],
                        "vs_reference": s.relation,
                    }
                    for v, s in zip(verdicts, statements, strict=True)
                ],
            }
        )
    return out


def build() -> dict[str, str]:
    """Nombre de fichero → contenido, tal como debe estar en web/src/data/examples/."""
    files = {
        "lexical.json": lexical(),
        "retrieval.json": retrieval(),
        "faithfulness.json": faithfulness(),
        "diagnosis.json": {qid: data.question(qid).question for qid in DIAGNOSIS},
    }
    return {
        name: json.dumps(value, ensure_ascii=False, indent="\t") + "\n"
        for name, value in files.items()
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in build().items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"web/src/data/examples/{name}")

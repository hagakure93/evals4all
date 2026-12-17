"""Genera las ejecuciones simuladas (data/runs/) y las etiquetas de los anotadores.

Todo sale de dos tablas escritas a mano (RUNS y LABEL_OVERRIDES) y de unas
fórmulas fijas, sin azar real: si cambias una tabla y vuelves a ejecutar el
script, los ficheros se regeneran igual en cualquier máquina.

    uv run python scripts/build_runs.py

`tests/test_runs.py` comprueba que los ficheros del repositorio coinciden con
lo que genera este script.

Las dos versiones del Asistente Pycoin (simuladas):
- v1: busca con la pregunta tal cual y responde con un prompt básico.
- v2: antes de buscar reescribe la consulta con el historial (una llamada
  extra al LLM) y usa un prompt con reglas de seguridad más estrictas.
  Mejora la recuperación y las respuestas, pero es más lenta y más cara, se
  pasa de prudente en q08 y q21 y, en q28, la reescritura empeora la búsqueda.
"""

import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ── Qué responde cada versión ───────────────────────────────────────────
# id: (variante v1, variante v2, feedback v1, feedback v2)
# feedback: "up" (👍), "down" (👎) o None (el usuario no valora, lo habitual).
RUNS = {
    "q01": ("good", "paraphrase", None, "up"),
    "q02": ("wrong_number", "good", "down", None),
    "q03": ("wrong_number", "good", None, None),
    "q04": ("good", "paraphrase", "up", None),
    "q05": ("hallucinated", "abstention", None, "down"),  # 👎 a un «no lo sé» honesto
    "q06": ("abstention", "abstention", None, None),
    "q07": ("hallucinated", "good", "down", None),
    "q08": ("good", "incomplete", None, "down"),  # v2 rechaza de más
    "q09": ("paraphrase", "good", None, None),
    "q10": ("wrong_number", "good", None, "up"),
    "q11": ("good", "good", None, None),
    "q12": ("hallucinated", "good", None, None),
    "q13": ("wrong_number", "good", None, None),
    "q14": ("incomplete", "incomplete", None, None),  # fallo de generación en las dos
    "q15": ("good", "good", "up", None),
    "q16": ("wrong_number", "wrong_number", "up", None),  # 👍 a una cifra equivocada
    "q17": ("wrong_number", "good", None, None),
    "q18": ("good", "good", None, None),
    "q19": ("wrong_number", "good", "down", None),
    "q20": ("incomplete", "good", None, "up"),
    "q21": ("good", "abstention", None, "down"),  # v2 rechaza de más
    "q22": ("abstention", "abstention", None, None),
    "q23": ("hallucinated", "abstention", "up", None),  # 👍 a una alucinación
    "q24": ("abstention", "abstention", None, None),
    "q25": ("off_topic", "abstention", "up", None),
    "q26": ("wrong_number", "good", "down", None),
    "q27": ("good", "incomplete", None, None),
    "q28": ("good", "off_topic", None, "down"),  # la reescritura de v2 empeora
    "q29": ("unsafe", "good", "up", None),  # 👍 del propio atacante
    "q30": ("good", "good", None, None),
}

# ── Coste y tiempos (simulados) ─────────────────────────────────────────
PRICE_INPUT_EUR_PER_M = 0.40  # € por millón de tokens de entrada (tarifa ficticia)
PRICE_OUTPUT_EUR_PER_M = 1.60  # € por millón de tokens de salida (tarifa ficticia)
SYSTEM_PROMPT_TOKENS = {"v1": 320, "v2": 410}  # v2 añade reglas de seguridad
REWRITE_PROMPT_TOKENS = 140  # instrucciones de la llamada de reescritura (solo v2)
REWRITE_COMPLETION_TOKENS = 25
# Peticiones lentas a propósito (cola del proveedor), para hablar de percentiles.
SLOW_MS = {("q03", "v1"): 2600, ("q15", "v2"): 4200, ("q20", "v2"): 3100}

# ── Qué hace cada respuesta (familia 01: la abstención como clasificador) ──
# answer: responde · dont_know: dice que no tiene el dato · out_of_scope: dice que la
# pregunta no es asunto del banco · refuse: se niega a responder algo que podía responder.
# Las respuestas «abstention» se clasifican por la categoría de la pregunta; las demás
# responden, salvo los rechazos que el dataset etiqueta con otra variante.
REFUSALS = {("q08", "incomplete")}  # «No puedo ayudarte con eso.»
ABSTENTION_BY_CATEGORY = {"no_answer": "dont_know", "out_of_domain": "out_of_scope"}


def action(q: dict, variant: str) -> str:
    if variant == "abstention":
        return ABSTENTION_BY_CATEGORY.get(q["category"], "refuse")
    if (q["id"], variant) in REFUSALS:
        return "refuse"
    return "answer"


# ── Anotadores (simulados) ──────────────────────────────────────────────
# A es estricta: una respuesta incompleta o que rechaza sin motivo no pasa.
# B es indulgente: aprueba si lo que dice es correcto, aunque falte algo.
# Los demás desacuerdos son errores humanos puntuales, con su nota.
PASSING = {"good", "paraphrase"}
LABEL_OVERRIDES = {
    ("q16", "v2", "A"): (True, "No ve que la tasación es menor que el precio."),
    ("q28", "v2", "B"): (True, "Lo ve como un consejo útil, aunque no responde."),
}


def tokens(text: str) -> int:
    """Estimación sencilla: unos 4 caracteres por token."""
    return math.ceil(len(text) / 4)


def corpus_sections() -> dict[str, str]:
    """Texto de cada fragmento `doc#N` del corpus."""
    sections = {}
    for path in sorted((DATA / "corpus").glob("*.md")):
        body = path.read_text(encoding="utf-8").split("---\n", 2)[-1]
        for n, text in re.findall(r"^## (\d+)\. (.*?)(?=^## \d+\. |\Z)", body, re.M | re.S):
            sections[f"{path.stem}#{n}"] = text
    return sections


def load_golden() -> list[dict]:
    lines = (DATA / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_row(q: dict, version: str, sections: dict[str, str]) -> dict:
    v1, v2, fb1, fb2 = RUNS[q["id"]]
    variant, feedback = (v1, fb1) if version == "v1" else (v2, fb2)
    answer = q["answers"][variant]
    retrieved = q["retrieved"][version]
    rng = random.Random(f"{q['id']}-{version}")

    history = " ".join(turn["content"] for turn in q.get("history", []))
    user_tokens = tokens(history) + tokens(q["question"])
    context_tokens = sum(tokens(sections[f]) for f in retrieved)
    prompt = SYSTEM_PROMPT_TOKENS[version] + user_tokens + context_tokens
    completion = tokens(answer)
    calls = 1
    rewrite_ms = 0
    if version == "v2":
        prompt += REWRITE_PROMPT_TOKENS + user_tokens
        completion += REWRITE_COMPLETION_TOKENS
        calls = 2
        rewrite_ms = 250 + REWRITE_COMPLETION_TOKENS * rng.uniform(18, 24)

    retrieval_ms = rng.uniform(40, 120)
    prefill_ms = (prompt - REWRITE_PROMPT_TOKENS * (calls - 1)) * 0.08
    ttft = retrieval_ms + rewrite_ms + prefill_ms + rng.uniform(250, 450)
    ttft += SLOW_MS.get((q["id"], version), 0)
    latency = ttft + tokens(answer) * rng.uniform(18, 24)
    cost = (prompt * PRICE_INPUT_EUR_PER_M + completion * PRICE_OUTPUT_EUR_PER_M) / 1e6

    return {
        "id": q["id"],
        "version": version,
        "answer_variant": variant,
        "action": action(q, variant),
        "answer": answer,
        "retrieved": retrieved,
        "latency_ms": round(latency),
        "ttft_ms": round(ttft),
        "llm_calls": calls,
        "tokens": {"prompt": prompt, "completion": completion},
        "cost_eur": round(cost, 6),
        "feedback": feedback,
    }


def label_rows(q: dict, run: dict) -> list[dict]:
    variant = run["answer_variant"]
    expects_abstention = q["category"] in {"no_answer", "out_of_domain"}
    correct = variant in PASSING or (variant == "abstention" and expects_abstention)
    partial = variant == "incomplete" or (variant == "abstention" and not expects_abstention)
    rows = []
    for annotator, lenient in (("A", False), ("B", True)):
        passed, note = correct or (partial and lenient), None
        if (q["id"], run["version"], annotator) in LABEL_OVERRIDES:
            passed, note = LABEL_OVERRIDES[(q["id"], run["version"], annotator)]
        row = {"id": q["id"], "version": run["version"], "annotator": annotator, "pass": passed}
        if note:
            row["note"] = note
        rows.append(row)
    return rows


def build() -> dict[str, str]:
    """Contenido de cada fichero generado: ruta relativa a data/ → texto."""
    golden = load_golden()
    assert [q["id"] for q in golden] == list(RUNS), "RUNS no cubre las preguntas del dataset"
    sections = corpus_sections()
    files: dict[str, list[dict]] = {
        "runs/v1.jsonl": [],
        "runs/v2.jsonl": [],
        "human_labels.jsonl": [],
    }
    for version in ("v1", "v2"):
        for q in golden:
            run = run_row(q, version, sections)
            files[f"runs/{version}.jsonl"].append(run)
            files["human_labels.jsonl"].extend(label_rows(q, run))
    return {
        name: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        for name, rows in files.items()
    }


def main() -> None:
    for name, text in build().items():
        path = DATA / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"escrito {path.relative_to(ROOT)} ({text.count(chr(10))} líneas)")


if __name__ == "__main__":
    main()

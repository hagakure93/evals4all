"""Recuadros para los notebooks: entradas, avisos y resultados simulados.

Cada función devuelve un `Block`. En Jupyter y Colab se ve como HTML (que
funciona en modo claro y oscuro); fuera, como texto. Basta con dejarlo como
última línea de la celda, o llamar a `.show()`:

    from evals4all import ui

    ui.before_you_start("bertscore")          # «⚙️ Antes de empezar» (D-064)
    ui.inputs(question=q.question, answer=data.answer("q05.v1"))
    ui.simulated(0.75)                        # «🧪 Resultado simulado» (D-004)
    ui.box("La media esconde las categorías que fallan.", kind="aviso")
"""

from dataclasses import dataclass
from html import escape

from evals4all.models import MINIMUM_HARDWARE, LocalModel, get_model

# Iconos de las entradas (guía de estilo §3.1). El orden es el de la tarjeta resumen.
INPUT_ICONS: dict[str, tuple[str, str]] = {
    "question": ("❓", "Pregunta"),
    "answer": ("💬", "Respuesta"),
    "context": ("📄", "Contexto"),
    "reference": ("✅", "Referencia"),
    "history": ("🧵", "Historial"),
    "tool_calls": ("🛠️", "Herramientas"),
    "latency": ("⏱️", "Latencia"),
    "feedback": ("👍", "Feedback"),
}
BOX_KINDS: dict[str, tuple[str, str, str]] = {
    # tipo: (icono, título, color del borde)
    "nota": ("📝", "Nota", "#4c78a8"),
    "aviso": ("⚠️", "Ojo", "#e45756"),
    "truco": ("💡", "Truco", "#54a24b"),
}
SIMULATED_LABEL = "🧪 Resultado simulado"
_SIMULATED_NOTE = "Lo ha calculado el juez simulado con respuestas escritas a mano, no un LLM real."
# Fondo translúcido y color de texto heredado: se lee igual en modo claro y oscuro.
_BOX_STYLE = (
    "border-left:4px solid {color};background:rgba(127,127,127,0.08);"
    "padding:0.6em 0.9em;margin:0.5em 0;border-radius:4px;color:inherit"
)


@dataclass(frozen=True)
class Block:
    """Un recuadro con su versión en texto y en HTML."""

    text: str
    html: str

    def __str__(self) -> str:
        return self.text

    def _repr_html_(self) -> str:  # Jupyter lo usa para mostrarlo
        return self.html

    def __repr__(self) -> str:
        return self.text

    def show(self) -> None:
        """Lo muestra aunque no sea la última línea de la celda."""
        try:
            from IPython.display import HTML, display
        except ImportError:
            print(self.text)
        else:
            display(HTML(self.html))


def _html_text(value: str) -> str:
    return escape(value).replace("\n", "<br>")


def _wrap(color: str, inner: str) -> str:
    return f'<div style="{_BOX_STYLE.format(color=color)}">{inner}</div>'


def _number(value: float) -> str:
    """Formato español: 1.3 → '1,3'; 471.0 → '471'."""
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _size(mb: int) -> str:
    return f"{_number(mb / 1000)} GB" if mb >= 1000 else f"{mb} MB"


# ─── Entradas de una evaluación ────────────────────────────────────────────


def inputs(**fields) -> Block:
    """Las entradas de una evaluación, cada una con su icono.

    Las claves son las de INPUT_ICONS (question, answer, context, reference…).
    Si un valor es una lista (p. ej. el contexto), se numeran sus elementos.
    """
    unknown = [k for k in fields if k not in INPUT_ICONS]
    if unknown:
        raise ValueError(f"Entradas desconocidas: {unknown}. Hay: {', '.join(INPUT_ICONS)}")
    text_parts, html_parts = [], []
    for key in INPUT_ICONS:  # siempre en el mismo orden, el de la tarjeta resumen
        if key not in fields:
            continue
        icon, label = INPUT_ICONS[key]
        value = fields[key]
        if isinstance(value, list | tuple):
            items = [str(v) for v in value]
            text_body = "\n".join(f"  [{i}] {v}" for i, v in enumerate(items, start=1))
            text_parts.append(f"{icon} {label}:\n{text_body}")
            lis = "".join(f"<li>{_html_text(v)}</li>" for v in items)
            html_parts.append(f"<b>{icon} {label}</b><ol style='margin:0.2em 0'>{lis}</ol>")
        else:
            text_parts.append(f"{icon} {label}: {value}")
            html_parts.append(f"<div><b>{icon} {label}:</b> {_html_text(str(value))}</div>")
    return Block("\n".join(text_parts), _wrap("#888888", "".join(html_parts)))


# ─── Resultados del juez simulado ──────────────────────────────────────────


def simulated(result=None) -> Block:
    """La etiqueta «🧪 Resultado simulado», con el resultado si se pasa (número o texto)."""
    if result is None:
        shown = ""
    elif isinstance(result, float):
        shown = f"{result:.3f}".rstrip("0").rstrip(".")
    else:
        shown = str(result)
    text = f"{SIMULATED_LABEL}: {shown}" if shown else SIMULATED_LABEL
    html = f"<b>{SIMULATED_LABEL}</b>"
    if shown:
        html += f": <code>{escape(shown)}</code>"
    html += f"<br><small>{escape(_SIMULATED_NOTE)}</small>"
    return Block(f"{text}\n{_SIMULATED_NOTE}", _wrap("#b279a2", html))


# ─── Recuadros de texto ────────────────────────────────────────────────────


def box(text: str, kind: str = "nota") -> Block:
    """Un recuadro de nota, aviso o truco."""
    if kind not in BOX_KINDS:
        raise ValueError(f"Tipo de recuadro desconocido: {kind!r}. Hay: {', '.join(BOX_KINDS)}")
    icon, title, color = BOX_KINDS[kind]
    return Block(
        f"{icon} {title}. {text}",
        _wrap(color, f"<b>{icon} {title}.</b> {_html_text(text)}"),
    )


# ─── Aviso «⚙️ Antes de empezar» (D-064) ───────────────────────────────────


def _models_warning(models: list[LocalModel]) -> Block:
    one = len(models) == 1
    intro = "Este laboratorio descarga y ejecuta en local " + (
        "un modelo pequeño:" if one else f"{len(models)} modelos pequeños:"
    )
    model_lines = [
        f"{m.name} ({m.kind}, licencia {m.license}): descarga de {_size(m.download_mb)} "
        f"solo la primera vez y unos {_number(m.peak_ram_gb)} GB de RAM."
        for m in models
    ]
    colab = "En Google Colab (recomendado) no se descarga nada en tu ordenador."
    local_intro = "En tu ordenador necesitas:"
    hardware = [f"{k}: {v}" for k, v in MINIMUM_HARDWARE.items()]
    closing = "No hace falta ninguna clave de API."

    text = "\n".join(
        [
            f"⚙️ Antes de empezar. {intro}",
            *(f"  - {line}" for line in model_lines),
            colab,
            local_intro,
            *(f"  - {line}" for line in hardware),
            closing,
        ]
    )

    def ul(lines: list[str]) -> str:
        return (
            "<ul style='margin:0.2em 0'>"
            + "".join(f"<li>{escape(x)}</li>" for x in lines)
            + "</ul>"
        )

    html = (
        f"<b>⚙️ Antes de empezar.</b> {escape(intro)}{ul(model_lines)}"
        f"<b>En Google Colab</b> (recomendado) no se descarga nada en tu ordenador.<br>"
        f"<b>{escape(local_intro)}</b>{ul(hardware)}{escape(closing)}"
    )
    return Block(text, _wrap("#f58518", html))


def before_you_start(metric_id: str | None = None, *, models: list[str] | None = None) -> Block:
    """El aviso de modelos locales y requisitos, a partir del YAML de la métrica.

    Para un laboratorio de varias métricas, o sin YAML, se pueden dar los
    modelos directamente: `before_you_start(models=["minilm"])`.
    """
    keys: list[str] = []
    if metric_id is not None:
        from evals4all.metric_sheet import load_metric

        keys += load_metric(metric_id)["models"]
    keys += models or []
    keys = list(dict.fromkeys(keys))  # sin repetidos, en orden
    if not keys:
        raise ValueError(
            "Esta métrica no ejecuta modelos locales: el laboratorio no necesita el aviso (D-064)."
        )
    return _models_warning([get_model(k) for k in keys])

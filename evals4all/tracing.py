"""Trazas con Phoenix (Arize, licencia Elastic 2.0): ver qué le pide cada métrica al LLM.

Necesita el extra `tracing`: `pip install "./evals4all[llm,tracing]"`.

    from evals4all import tracing

    session = tracing.launch_phoenix()   # arranca Phoenix y registra las llamadas
    ...                                  # evaluar con el juez simulado
    tracing.spans()                      # las llamadas, en un DataFrame
    print(session.url)                   # la interfaz web

Phoenix guarda las trazas en una carpeta temporal: se borran al cerrar la sesión.
"""

import time

DEFAULT_PROJECT = "banco-pycoin"


def launch_phoenix(project: str = DEFAULT_PROJECT, *, attempts: int = 3):
    """Arranca Phoenix y hace que registre todas las llamadas del cliente de OpenAI.

    Phoenix da 5 segundos al servidor para arrancar; la primera vez (en frío)
    a veces no le bastan (PT-5). Por eso se reintenta hasta `attempts` veces.
    Ejecutar la celda otra vez reinicia Phoenix sin duplicar el registro.
    """
    import phoenix as px
    from openinference.instrumentation.openai import OpenAIInstrumentor
    from phoenix.otel import register

    session = None
    for attempt in range(1, attempts + 1):
        try:
            session = px.launch_app()
        except RuntimeError:  # «server took too long to start»
            session = None
        if session is not None:
            break
        if attempt < attempts:
            print(f"Phoenix tarda en arrancar; reintento ({attempt + 1}/{attempts})…")
    if session is None:
        raise RuntimeError(
            f"Phoenix no ha arrancado tras {attempts} intentos. Comprueba que el puerto 6006 "
            "está libre o reinicia el entorno de ejecución."
        )

    provider = register(
        project_name=project, batch=False, verbose=False, set_global_tracer_provider=False
    )
    instrumentor = OpenAIInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()  # al repetir la celda, se registra con el proyecto nuevo
    instrumentor.instrument(tracer_provider=provider)
    return session


def spans(project: str = DEFAULT_PROJECT, *, wait_seconds: float = 5.0):
    """Las llamadas registradas en Phoenix, como DataFrame de pandas.

    Phoenix guarda las trazas en segundo plano: se espera hasta `wait_seconds`
    a que aparezcan.
    """
    import phoenix as px
    from phoenix.client import Client

    session = px.active_session()
    if session is None:
        raise RuntimeError("Phoenix no está en marcha: ejecuta antes tracing.launch_phoenix()")
    client = Client(base_url=session.url)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            df = client.spans.get_spans_dataframe(project_identifier=project)
        except Exception:  # el proyecto aún no existe: no ha llegado ninguna traza
            df = None
        if (df is not None and len(df)) or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    if df is None:
        raise LookupError(f"Phoenix no tiene trazas del proyecto {project!r}")
    return df

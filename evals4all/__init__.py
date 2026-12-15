"""Evals4all: librería de apoyo de los laboratorios.

Contiene las implementaciones desde cero de las métricas, la carga de los datos
de Banco Pycoin (entidad ficticia), el juez simulado y las utilidades de
visualización. Los notebooks importan desde aquí; la lógica no vive en ellos.
"""

__version__ = "0.1.0"

import os as _os

# Ragas y DeepEval envían estadísticas de uso por defecto. Los laboratorios no las
# envían: se desactivan al importar evals4all, salvo que el lector decida otra cosa.
_os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
_os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

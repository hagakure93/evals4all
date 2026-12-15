"""Estadística para no fiarse de una sola cifra (familia 12).

De momento, el bootstrap básico que usa la sección «Fiabilidad» de cada
laboratorio. Los tests pareados y el acuerdo entre anotadores llegan con la
familia 12.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    """Una estimación con su intervalo de confianza."""

    estimate: float  # el estadístico sobre los datos originales
    low: float
    high: float
    level: float  # p. ej. 0.95

    def __str__(self) -> str:
        pct = f"{self.level:.0%}"
        return f"{self.estimate:.3f} (IC {pct}: {self.low:.3f} – {self.high:.3f})"


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapResult:
    """Intervalo de confianza por bootstrap de percentiles.

    La idea: si el dataset fuera otro parecido, ¿cuánto cambiaría la cifra?
    Se simula sacando muchas muestras con reemplazo de los mismos datos y
    calculando el estadístico en cada una. El intervalo son los percentiles
    centrales de esos resultados.
    """
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or len(data) < 2:
        raise ValueError("Hacen falta al menos 2 valores en una lista plana")
    if not 0 < level < 1:
        raise ValueError("El nivel de confianza va entre 0 y 1 (p. ej. 0.95)")

    rng = np.random.default_rng(seed)  # con semilla: el laboratorio da siempre lo mismo
    resamples = [stat(rng.choice(data, size=len(data), replace=True)) for _ in range(n_resamples)]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(resamples, [tail, 100 - tail])
    return BootstrapResult(float(stat(data)), float(low), float(high), level)

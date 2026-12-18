"""Estadística para no fiarse de una sola cifra (familia 12).

- Intervalos de confianza: bootstrap (el que usa la sección «Fiabilidad» de cada
  laboratorio), bootstrap por clústeres y, para proporciones, Wald, Wilson y el
  exacto de Clopper-Pearson.

Los tests pareados y el acuerdo entre anotadores llegan con el resto de la familia.
"""

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class ConfidenceInterval:
    """Una estimación con su intervalo de confianza."""

    estimate: float  # el estadístico sobre los datos originales
    low: float
    high: float
    level: float  # p. ej. 0.95

    def __str__(self) -> str:
        pct = f"{self.level:.0%}"
        return f"{self.estimate:.3f} (IC {pct}: {self.low:.3f} – {self.high:.3f})"

    @property
    def width(self) -> float:
        return self.high - self.low


BootstrapResult = ConfidenceInterval  # el nombre de antes de la familia 12


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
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
    return ConfidenceInterval(float(stat(data)), float(low), float(high), level)


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Bootstrap por clústeres: se remuestrean grupos enteros, no valores sueltos.

    Cuando varios valores salen de la misma pregunta (dos anotadores, varias
    ejecuciones, varios turnos), no son independientes: se parecen entre sí. El
    bootstrap normal los trata como si lo fueran y da un intervalo demasiado
    estrecho. Este saca preguntas con reemplazo y se lleva todos sus valores.
    """
    data = np.asarray(values, dtype=float)
    if len(data) != len(clusters):
        raise ValueError(f"Hay {len(data)} valores y {len(clusters)} etiquetas de clúster")
    groups: dict[Hashable, list[float]] = {}
    for value, cluster in zip(data, clusters, strict=True):
        groups.setdefault(cluster, []).append(value)
    if len(groups) < 2:
        raise ValueError("Hacen falta al menos 2 clústeres")
    if not 0 < level < 1:
        raise ValueError("El nivel de confianza va entre 0 y 1 (p. ej. 0.95)")
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    resamples = []
    for _ in range(n_resamples):
        picked = rng.integers(len(members), size=len(members))
        resamples.append(stat(np.concatenate([members[i] for i in picked])))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(resamples, [tail, 100 - tail])
    return ConfidenceInterval(float(stat(data)), float(low), float(high), level)


# ─── Proporciones: k aciertos de n ─────────────────────────────────────────


def _check_counts(successes: int, n: int, level: float) -> None:
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError(f"Hace falta 0 <= aciertos <= n y n > 0 (hay {successes} de {n})")
    if not 0 < level < 1:
        raise ValueError("El nivel de confianza va entre 0 y 1 (p. ej. 0.95)")


def _z(level: float) -> float:
    return NormalDist().inv_cdf(1 - (1 - level) / 2)  # 1,96 para el 95 %


def wald_ci(successes: int, n: int, *, level: float = 0.95) -> ConfidenceInterval:
    """El intervalo «de libro»: p ± z · √(p(1 − p) / n).

    Falla con pocos casos o con proporciones cerca de 0 o 1: con 6 aciertos de 6
    da [1, 1], como si no hubiera ninguna duda. Se recorta a [0, 1].
    """
    _check_counts(successes, n, level)
    p = successes / n
    margin = _z(level) * math.sqrt(p * (1 - p) / n)
    return ConfidenceInterval(p, max(0.0, p - margin), min(1.0, p + margin), level)


def wilson_ci(successes: int, n: int, *, level: float = 0.95) -> ConfidenceInterval:
    """El intervalo de Wilson: el que conviene usar para una proporción.

    Busca las proporciones p para las que lo observado no sería raro, y así nunca
    sale de [0, 1] ni se queda en un punto. Con pocos casos se acerca a 0,5.
    """
    _check_counts(successes, n, level)
    p, z = successes / n, _z(level)
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ConfidenceInterval(p, max(0.0, center - margin), min(1.0, center + margin), level)


def _binomial_tail(k: int, n: int, p: float, upper: bool) -> float:
    """P(X >= k) si upper, P(X <= k) si no, con X ~ Binomial(n, p)."""
    ks = range(k, n + 1) if upper else range(0, k + 1)
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in ks)


def _bisect(f: Callable[[float], float], target: float, increasing: bool) -> float:
    low, high = 0.0, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        if (f(mid) < target) == increasing:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def clopper_pearson_ci(successes: int, n: int, *, level: float = 0.95) -> ConfidenceInterval:
    """El intervalo exacto: sin aproximaciones, con la distribución binomial.

    El extremo inferior es la proporción más baja con la que sacar tantos aciertos
    o más no tiene una probabilidad menor que (1 − nivel) / 2; el superior, igual
    por el otro lado. Es conservador: suele ser algo más ancho de lo necesario.
    """
    _check_counts(successes, n, level)
    alpha = (1 - level) / 2
    k = successes
    low = 0.0 if k == 0 else _bisect(lambda p: _binomial_tail(k, n, p, True), alpha, True)
    high = 1.0 if k == n else _bisect(lambda p: _binomial_tail(k, n, p, False), alpha, False)
    return ConfidenceInterval(k / n, low, high, level)

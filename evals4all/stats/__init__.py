"""Estadística para no fiarse de una sola cifra (familia 12).

- Intervalos de confianza: bootstrap (el que usa la sección «Fiabilidad» de cada
  laboratorio), bootstrap por clústeres y, para proporciones, Wald, Wilson y el
  exacto de Clopper-Pearson.
- Tamaño de muestra: el margen de error con n preguntas, las preguntas que hacen
  falta para un margen, la regla del tres, la potencia y la diferencia mínima
  detectable al comparar dos proporciones.

- Comparar dos sistemas: los tests pareados (McNemar, signos, Wilcoxon y
  permutación) y, para contrastar, el de dos proporciones independientes.
- Comparaciones múltiples: ajustar los p-valores de muchos tests a la vez
  (Bonferroni, Holm y Benjamini-Hochberg).
- No determinismo: separar el ruido entre preguntas del ruido entre ejecuciones
  de la misma pregunta, y el error estándar con n preguntas y k ejecuciones.
- A/B testing online: asignar cada usuario a una versión, comprobar que el reparto
  es el previsto (SRM) y el intervalo de la diferencia remuestreando usuarios.
- Acuerdo entre anotadores: κ de Cohen (dos anotadores), κ de Fleiss (varios, todos
  etiquetan todo) y α de Krippendorff (varios, con etiquetas que faltan).

"""

import hashlib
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


# ─── Tamaño de muestra ─────────────────────────────────────────────────────


def _check_rate(p: float, name: str = "p") -> None:
    if not 0 <= p <= 1:
        raise ValueError(f"{name} es una proporción: va entre 0 y 1 (hay {p})")


def margin_of_error(p: float, n: int, *, level: float = 0.95) -> float:
    """Medio ancho aproximado del intervalo de una proporción: z · √(p(1 − p) / n).

    Sirve para planificar; para dar el intervalo de verdad, usa wilson_ci.
    """
    _check_rate(p)
    if n <= 0:
        raise ValueError("n debe ser positivo")
    return _z(level) * math.sqrt(p * (1 - p) / n)


def sample_size_for_margin(margin: float, p: float = 0.5, *, level: float = 0.95) -> int:
    """Preguntas necesarias para que el margen de error no pase de `margin`.

    n = z² · p(1 − p) / margen². Sin idea de la tasa, p = 0,5 es el peor caso.
    """
    _check_rate(p)
    if not 0 < margin < 1:
        raise ValueError("El margen va entre 0 y 1 (p. ej. 0.05 para ±5 puntos)")
    return math.ceil(_z(level) ** 2 * p * (1 - p) / margin**2)


def rule_of_three(n: int) -> float:
    """Con 0 fallos en n casos, la tasa real de fallos podría llegar a ~3/n (al 95 %).

    Es la aproximación de 1 − 0,05^(1/n), el límite superior unilateral exacto.
    """
    if n <= 0:
        raise ValueError("n debe ser positivo")
    return 3 / n


def _two_proportion_terms(p1: float, p2: float, alpha: float) -> tuple[float, float, float]:
    _check_rate(p1, "p1")
    _check_rate(p2, "p2")
    if not 0 < alpha < 1:
        raise ValueError("alpha va entre 0 y 1 (p. ej. 0.05)")
    pooled = (p1 + p2) / 2
    null_sd = math.sqrt(2 * pooled * (1 - pooled))  # la variación si no hubiera diferencia
    alt_sd = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))  # la variación con la diferencia real
    return NormalDist().inv_cdf(1 - alpha / 2), null_sd, alt_sd


def power_two_proportions(p1: float, p2: float, n: int, *, alpha: float = 0.05) -> float:
    """Probabilidad de detectar la diferencia entre dos tasas, con n casos en cada grupo.

    Para dos grupos independientes y un test bilateral (aproximación normal). Si los
    dos sistemas responden a las mismas preguntas, un test pareado necesita menos.
    """
    if n <= 0:
        raise ValueError("n debe ser positivo")
    z_alpha, null_sd, alt_sd = _two_proportion_terms(p1, p2, alpha)
    if alt_sd == 0:
        return 1.0 if p1 != p2 else alpha
    return NormalDist().cdf((abs(p1 - p2) * math.sqrt(n) - z_alpha * null_sd) / alt_sd)


def sample_size_two_proportions(
    p1: float, p2: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Casos por grupo para detectar la diferencia entre p1 y p2 con esa potencia.

    n = (z_α/2 · √(2 p̄ (1 − p̄)) + z_β · √(p1 (1 − p1) + p2 (1 − p2)))² / (p1 − p2)²
    """
    if p1 == p2:
        raise ValueError("Si las dos tasas son iguales, no hay diferencia que detectar")
    if not 0 < power < 1:
        raise ValueError("La potencia va entre 0 y 1 (p. ej. 0.8)")
    z_alpha, null_sd, alt_sd = _two_proportion_terms(p1, p2, alpha)
    z_beta = NormalDist().inv_cdf(power)
    return math.ceil(((z_alpha * null_sd + z_beta * alt_sd) / (p1 - p2)) ** 2)


def minimum_detectable_effect(
    p1: float, n: int, *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """La mejora más pequeña sobre p1 que se detecta con n casos por grupo y esa potencia."""
    _check_rate(p1, "p1")
    if power_two_proportions(p1, 1.0, n, alpha=alpha) < power:
        return math.nan  # ni subir hasta el 100 % se detectaría
    low, high = p1, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        if power_two_proportions(p1, mid, n, alpha=alpha) < power:
            low = mid
        else:
            high = mid
    return high - p1


# ─── Comparar dos sistemas ─────────────────────────────────────────────────


@dataclass(frozen=True)
class TestResult:
    """El resultado de un test: su estadístico y el p-valor (bilateral)."""

    statistic: float
    p_value: float


def _two_sided_normal(z: float) -> float:
    """P(|Z| ≥ |z|) con Z normal estándar. Con erfc no se pierde precisión en la cola."""
    return math.erfc(abs(z) / math.sqrt(2))


def _binomial_two_sided(k: int, n: int) -> float:
    """p-valor bilateral exacto de k éxitos en n con p = 0,5 (simétrico)."""
    if n == 0:
        return 1.0
    tail = _binomial_tail(min(k, n - k), n, 0.5, upper=False)
    return min(1.0, 2 * tail)


def mcnemar_test(b: int, c: int, *, exact: bool = True) -> TestResult:
    """McNemar: compara dos sistemas que aciertan o fallan las mismas preguntas.

    Solo cuentan las preguntas en las que **no coinciden**: b, las que acierta el
    primero y falla el segundo, y c, al revés. Si los dos fueran igual de buenos,
    esas discrepancias caerían mitad y mitad. Exacto: test binomial sobre b de
    b + c. Sin `exact`: χ² = (|b − c| − 1)² / (b + c), con corrección de continuidad.
    """
    if b < 0 or c < 0:
        raise ValueError("b y c son recuentos: no pueden ser negativos")
    if exact:
        return TestResult(float(min(b, c)), _binomial_two_sided(b, b + c))
    if b + c == 0:
        return TestResult(0.0, 1.0)
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return TestResult(chi2, _two_sided_normal(math.sqrt(chi2)))


def sign_test(differences: Sequence[float]) -> TestResult:
    """Test de signos: ¿mejora en más preguntas de las que empeora? Ignora los empates.

    Solo mira el signo de cada diferencia, no su tamaño.
    """
    d = np.asarray(differences, dtype=float)
    positive, negative = int((d > 0).sum()), int((d < 0).sum())
    return TestResult(
        float(min(positive, negative)), _binomial_two_sided(positive, positive + negative)
    )


def wilcoxon_test(differences: Sequence[float]) -> TestResult:
    """Wilcoxon de rangos con signo (aproximación normal, con corrección por empates).

    Ordena las diferencias por tamaño (sin las que valen 0) y suma los rangos de las
    positivas: mira el signo y, a la vez, cuánto mejora o empeora cada pregunta.
    Reproduce scipy.stats.wilcoxon(method="approx").
    """
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        raise ValueError("Todas las diferencias son 0: no hay nada que comparar")
    order = np.abs(d)
    ranks = np.empty(n)
    sorted_idx = np.argsort(order, kind="mergesort")
    i = 0
    ties = 0.0
    while i < n:  # rangos medios para los empates
        j = i
        while j + 1 < n and order[sorted_idx[j + 1]] == order[sorted_idx[i]]:
            j += 1
        ranks[sorted_idx[i : j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        ties += t**3 - t
        i = j + 1
    r_plus = float(ranks[d > 0].sum())
    r_minus = float(ranks[d < 0].sum())
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    z = (r_plus - mean) / sd
    return TestResult(min(r_plus, r_minus), _two_sided_normal(z))


def paired_permutation_test(
    differences: Sequence[float], *, n_resamples: int = 10_000, seed: int = 0
) -> TestResult:
    """Test de permutación pareado: si las dos versiones fueran intercambiables, el
    signo de cada diferencia sería cara o cruz. Se cambian signos al azar y se mira
    cuántas veces la media sale tan lejos de 0 como la observada.
    """
    d = np.asarray(differences, dtype=float)
    if len(d) == 0:
        raise ValueError("No hay diferencias")
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(d)))
    extreme = int((np.abs((signs * d).mean(axis=1)) >= observed - 1e-12).sum())
    return TestResult(float(d.mean()), (extreme + 1) / (n_resamples + 1))


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> TestResult:
    """Test z de dos proporciones **independientes** (grupos de preguntas distintos).

    Si los dos sistemas responden a las mismas preguntas, no es el test adecuado:
    usa McNemar.
    """
    for k, n in ((k1, n1), (k2, n2)):
        _check_counts(k, n, 0.95)
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return TestResult(0.0, 1.0)
    z = (k2 / n2 - k1 / n1) / se
    return TestResult(z, _two_sided_normal(z))


def _check_p_values(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Hace falta una lista no vacía de p-valores")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Los p-valores van de 0 a 1")
    return p


def bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Bonferroni: multiplica cada p-valor por el número de tests (máximo 1).

    Controla la probabilidad de **algún** falso positivo entre todos los tests.
    """
    p = _check_p_values(p_values)
    return np.minimum(p * len(p), 1.0)


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm: como Bonferroni, pero por pasos. Ordena los p-valores de menor a mayor y
    multiplica el i-ésimo por (m − i + 1). Controla lo mismo y nunca rechaza menos.
    """
    p = _check_p_values(p_values)
    m = len(p)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg: controla la **proporción** de falsos positivos entre lo que
    se declara significativo (FDR). Ordena los p-valores y multiplica el i-ésimo por
    m / i; luego toma, de mayor a menor, el mínimo acumulado.
    """
    p = _check_p_values(p_values)
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    stepped = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


@dataclass(frozen=True)
class VarianceComponents:
    """De dónde viene el ruido de una tasa media con varias ejecuciones por pregunta."""

    between: float  # varianza entre preguntas de su tasa real (unas son más fáciles)
    within: float  # varianza media de una misma pregunta entre ejecuciones
    n_questions: int
    n_runs: int

    def standard_error(self, n_questions: int | None = None, n_runs: int | None = None) -> float:
        """Error estándar de la media con n preguntas y k ejecuciones por pregunta:
        √((entre + dentro / k) / n). Repetir ejecuciones solo reduce la parte de dentro.
        """
        n = n_questions or self.n_questions
        k = n_runs or self.n_runs
        return math.sqrt((self.between + self.within / k) / n)


def variance_components(scores: Sequence[Sequence[float]]) -> VarianceComponents:
    """Separa la varianza de una matriz preguntas × ejecuciones (ANOVA de un factor).

    Dentro: la varianza de cada pregunta entre sus ejecuciones, de media. Entre: la
    varianza de las medias por pregunta, menos lo que en ella se debe al ruido de
    dentro (dentro / k). Con 0 y 1 vale igual: es una tasa de aprobados.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("Hace falta una matriz de al menos 2 preguntas × 2 ejecuciones")
    n, k = x.shape
    within = float(x.var(axis=1, ddof=1).mean())
    between = max(float(x.mean(axis=1).var(ddof=1)) - within / k, 0.0)
    return VarianceComponents(between, within, n, k)


# ─── A/B testing online ───────────────────────────────────────────────────


def assign_variant(unit_id: str, experiment: str, *, share_b: float = 0.5) -> str:
    """Asigna un usuario a "A" o "B" con un hash: siempre la misma versión para el mismo
    usuario en el mismo experimento, y repartos independientes entre experimentos.
    """
    if not 0 < share_b < 1:
        raise ValueError("share_b va entre 0 y 1")
    digest = hashlib.sha256(f"{experiment}:{unit_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return "B" if bucket < share_b else "A"


def sample_ratio_mismatch(n_a: int, n_b: int, *, share_b: float = 0.5) -> TestResult:
    """¿Llegan a cada versión los usuarios previstos? Test χ² de bondad de ajuste con un
    grado de libertad. Un p muy pequeño (se suele usar < 0,001) indica un fallo en la
    asignación o en el registro, y entonces los resultados del experimento no valen.
    """
    total = n_a + n_b
    if n_a < 0 or n_b < 0 or total == 0:
        raise ValueError("Hacen falta recuentos no negativos y al menos un usuario")
    expected_a, expected_b = total * (1 - share_b), total * share_b
    chi2 = (n_a - expected_a) ** 2 / expected_a + (n_b - expected_b) ** 2 / expected_b
    return TestResult(chi2, _two_sided_normal(math.sqrt(chi2)))


def cluster_difference_ci(
    successes_a: Sequence[int],
    trials_a: Sequence[int],
    successes_b: Sequence[int],
    trials_b: Sequence[int],
    *,
    level: float = 0.95,
    n_resamples: int = 2_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Intervalo de la diferencia de tasas (B − A) cuando cada usuario aporta varios casos.

    Cada posición es un usuario: sus éxitos y sus casos. Se remuestrean usuarios enteros
    en cada grupo, porque las conversaciones de un mismo usuario se parecen entre sí.
    """
    arms = [
        (np.asarray(s, dtype=float), np.asarray(t, dtype=float))
        for s, t in ((successes_a, trials_a), (successes_b, trials_b))
    ]
    if any(len(s) != len(t) or len(s) == 0 for s, t in arms):
        raise ValueError("Cada grupo necesita usuarios, con éxitos y casos de la misma longitud")
    rng = np.random.default_rng(seed)
    rates = []
    for s, t in arms:
        picks = rng.integers(0, len(s), size=(n_resamples, len(s)))
        rates.append(s[picks].sum(axis=1) / t[picks].sum(axis=1))
    diffs = rates[1] - rates[0]
    alpha = (1 - level) / 2
    estimate = arms[1][0].sum() / arms[1][1].sum() - arms[0][0].sum() / arms[0][1].sum()
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return ConfidenceInterval(float(estimate), float(low), float(high), level)


# ─── Acuerdo entre anotadores ─────────────────────────────────────────────


def cohen_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """κ de Cohen: cuánto coinciden dos anotadores más allá de lo que coincidirían por azar.

    κ = (acuerdo observado − acuerdo por azar) / (1 − acuerdo por azar). El acuerdo por
    azar sale de cuántas veces usa cada anotador cada etiqueta. 1 es acuerdo perfecto;
    0, el que darían dos anotadores que etiquetaran a ciegas con esas proporciones.
    """
    a, b = list(labels_a), list(labels_b)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Hacen falta dos listas de etiquetas de la misma longitud")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    categories = set(a) | set(b)
    chance = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    if chance == 1:
        return math.nan  # los dos usan siempre la misma etiqueta: κ no está definido
    return (observed - chance) / (1 - chance)


def fleiss_kappa(counts: Sequence[Sequence[int]]) -> float:
    """κ de Fleiss: el acuerdo de varios anotadores cuando todos etiquetan todos los casos.

    `counts` tiene una fila por caso y una columna por etiqueta: cuántos anotadores
    pusieron esa etiqueta a ese caso. Todas las filas deben sumar lo mismo.
    """
    table = np.asarray(counts, dtype=float)
    if table.ndim != 2 or len(table) == 0:
        raise ValueError("Hace falta una tabla casos × etiquetas")
    raters = table.sum(axis=1)
    if not np.allclose(raters, raters[0]) or raters[0] < 2:
        raise ValueError("Cada caso necesita el mismo número de anotadores, al menos 2")
    m = raters[0]
    per_case = ((table**2).sum(axis=1) - m) / (m * (m - 1))
    shares = table.sum(axis=0) / table.sum()
    chance = float((shares**2).sum())
    if chance == 1:
        return math.nan
    return (float(per_case.mean()) - chance) / (1 - chance)


def krippendorff_alpha(ratings: Sequence[Sequence[Hashable | None]]) -> float:
    """α de Krippendorff para etiquetas nominales: varios anotadores, y alguno puede no
    haber etiquetado algún caso (None).

    `ratings` tiene una fila por anotador y una columna por caso. α = 1 − desacuerdo
    observado / desacuerdo esperado, contando todas las parejas de etiquetas de un mismo
    caso. Los casos con una sola etiqueta no cuentan.
    """
    columns = list(zip(*ratings, strict=True))
    pairs: dict[tuple[Hashable, Hashable], float] = {}
    for column in columns:
        values = [v for v in column if v is not None and v == v]  # quita None y nan
        m = len(values)
        if m < 2:
            continue
        for i, c in enumerate(values):
            for j, k in enumerate(values):
                if i != j:
                    pairs[(c, k)] = pairs.get((c, k), 0.0) + 1 / (m - 1)
    if not pairs:
        raise ValueError("Ningún caso tiene al menos dos etiquetas")
    totals: dict[Hashable, float] = {}
    for (c, _), weight in pairs.items():
        totals[c] = totals.get(c, 0.0) + weight
    n = sum(totals.values())
    observed = sum(w for (c, k), w in pairs.items() if c != k)
    expected = sum(totals[c] * totals[k] for c in totals for k in totals if c != k) / (n - 1)
    if expected == 0:
        return math.nan
    return 1 - observed / expected

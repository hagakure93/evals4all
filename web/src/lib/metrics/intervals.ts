// Intervalos de confianza de una proporción y tamaño de muestra (familia 12). Las mismas fórmulas
// que los laboratorios de intervalos y tamaño de muestra; al compilar se comparan con sus cifras.

export const Z95 = 1.959963984540054;

export interface Interval {
	low: number;
	high: number;
}

const clamp = (x: number) => Math.min(1, Math.max(0, x));

/** Wald: p ± z·√(p(1−p)/n). Falla con pocos casos y proporciones cerca de 0 o 1. */
export function wald(successes: number, n: number, z = Z95): Interval {
	const p = successes / n;
	const half = z * Math.sqrt((p * (1 - p)) / n);
	return { low: clamp(p - half), high: clamp(p + half) };
}

/** Wilson: el intervalo recomendado para una proporción. */
export function wilson(successes: number, n: number, z = Z95): Interval {
	const p = successes / n;
	const z2 = z * z;
	const centre = (p + z2 / (2 * n)) / (1 + z2 / n);
	const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
	return { low: clamp(centre - half), high: clamp(centre + half) };
}

// Clopper-Pearson (exacto): se busca p tal que la cola binomial valga α/2, por bisección.
function logChoose(n: number, k: number): number {
	let s = 0;
	for (let i = 1; i <= k; i++) s += Math.log((n - k + i) / i);
	return s;
}
function binomCdf(k: number, n: number, p: number): number {
	if (k < 0) return 0;
	if (k >= n) return 1;
	if (p <= 0) return 1;
	if (p >= 1) return 0;
	let sum = 0;
	for (let i = 0; i <= k; i++) sum += Math.exp(logChoose(n, i) + i * Math.log(p) + (n - i) * Math.log(1 - p));
	return Math.min(1, sum);
}
function bisect(f: (p: number) => number, target: number, increasing: boolean): number {
	let lo = 0;
	let hi = 1;
	for (let i = 0; i < 60; i++) {
		const mid = (lo + hi) / 2;
		if (f(mid) < target === increasing) lo = mid;
		else hi = mid;
	}
	return (lo + hi) / 2;
}

/** Clopper-Pearson: nunca cubre de menos, a cambio de ser más ancho. */
export function exact(successes: number, n: number, alpha = 0.05): Interval {
	const low = successes === 0 ? 0 : bisect((p) => 1 - binomCdf(successes - 1, n, p), alpha / 2, true);
	const high = successes === n ? 1 : bisect((p) => binomCdf(successes, n, p), alpha / 2, false);
	return { low, high };
}

/** Casos para un margen de error dado: n = z²·p(1−p)/margen², redondeado hacia arriba. */
export function sampleSize(margin: number, p = 0.5, z = Z95): number {
	return Math.ceil((z * z * p * (1 - p)) / (margin * margin) - 1e-9);
}

export type Method = 'wald' | 'wilson' | 'exact';
export const METHODS: Record<Method, (k: number, n: number) => Interval> = { wald, wilson, exact };

/**
 * Cobertura real de un método: la probabilidad de que su intervalo contenga la tasa real,
 * sumando sobre todos los resultados posibles con la distribución binomial (sin simular).
 */
export function coverage(method: Method, n: number, p: number): number {
	let sum = 0;
	for (let k = 0; k <= n; k++) {
		const { low, high } = METHODS[method](k, n);
		if (low - 1e-12 <= p && p <= high + 1e-12) sum += Math.exp(logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p));
	}
	return sum;
}

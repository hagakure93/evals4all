// Métricas de recuperación en el navegador: las mismas reglas que evals4all/metrics/retrieval.py.
// Un fragmento es relevante si su nota llega al umbral (1 por defecto). Precision@k divide entre k.

export type Grades = Record<string, number>;

const relevant = (grades: Grades, threshold: number) => new Set(Object.keys(grades).filter((d) => grades[d] >= threshold));

export interface RetrievalScores {
	hits: number;
	relevant: number;
	hitRate: number;
	precision: number;
	recall: number;
	rr: number;
	ap: number;
	ndcg: number;
}

export function dcg(ranking: string[], grades: Grades, k: number, gain: 'linear' | 'exponential' = 'linear'): number {
	return ranking.slice(0, k).reduce((s, doc, i) => {
		const g = grades[doc] ?? 0;
		return s + (gain === 'linear' ? g : 2 ** g - 1) / Math.log2(i + 2);
	}, 0);
}

export function ndcg(ranking: string[], grades: Grades, k?: number, gain: 'linear' | 'exponential' = 'linear'): number {
	const ideal = Object.keys(grades).sort((a, b) => grades[b] - grades[a]);
	const kk = k ?? Math.max(ranking.length, ideal.length);
	const best = dcg(ideal, grades, kk, gain);
	return best ? dcg(ranking, grades, kk, gain) / best : 0;
}

/** Todas las métricas de la familia 04 para un ranking, mirando los k primeros. */
export function scores(ranking: string[], grades: Grades, k: number, threshold = 1, gain: 'linear' | 'exponential' = 'linear'): RetrievalScores {
	const rel = relevant(grades, threshold);
	const top = ranking.slice(0, k);
	let hits = 0;
	let rr = 0;
	let apSum = 0;
	top.forEach((doc, i) => {
		if (!rel.has(doc)) return;
		hits += 1;
		if (!rr) rr = 1 / (i + 1);
		apSum += hits / (i + 1);
	});
	const n = rel.size;
	return {
		hits,
		relevant: n,
		hitRate: hits > 0 ? 1 : 0,
		precision: hits / k,
		recall: n ? hits / n : 0,
		rr,
		ap: n ? apSum / n : 0,
		ndcg: ndcg(ranking, grades, k, gain),
	};
}

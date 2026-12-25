// Métricas léxicas en el navegador: las mismas reglas que evals4all/metrics (tokenize.py,
// bleu.py, rouge.py y exact_match.py). La calculadora de la web las usa en vivo, y al compilar
// se comprueba que dan lo mismo que los laboratorios con los casos de las fichas (D-048).

// tokenize(): cifras enteras («3,00», «1.500»), palabras y signos sueltos; en minúsculas y sin
// puntuación, salvo los símbolos con significado. Los caracteres chinos van uno a uno.
const LETTER = String.raw`(?:(?![\u4e00-\u9fff])[\p{L}\p{M}])`;
const TOKEN = new RegExp(String.raw`\p{Nd}+(?:[.,]\p{Nd}+)*|[\u4e00-\u9fff]|${LETTER}+(?:['’]${LETTER}+)*|[^\p{L}\p{M}\p{N}_\s]`, 'gu');
const MEANINGFUL = new Set(['%', '€', '$', '£', '+', '=']);
const PUNCT = /^[\p{P}\p{S}]+$/u;

export function tokenize(text: string, { stripAccents = false } = {}): string[] {
	let t = text.toLowerCase();
	if (stripAccents) t = t.normalize('NFD').replace(/\p{Mn}/gu, '');
	return (t.match(TOKEN) ?? []).filter((tok) => MEANINGFUL.has(tok) || !PUNCT.test(tok));
}

// exact_match.normalize(): además, sin tildes y sin artículos.
export const ARTICLES_ES = new Set(['el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'lo']);
export const normalize = (text: string) => tokenize(text, { stripAccents: true }).filter((t) => !ARTICLES_ES.has(t));

function ngrams(tokens: string[], n: number): Map<string, number> {
	const out = new Map<string, number>();
	for (let i = 0; i + n <= tokens.length; i++) {
		const key = tokens.slice(i, i + n).join('\u0000');
		out.set(key, (out.get(key) ?? 0) + 1);
	}
	return out;
}
const common = (a: Map<string, number>, b: Map<string, number>) => {
	let sum = 0;
	for (const [k, v] of a) sum += Math.min(v, b.get(k) ?? 0);
	return sum;
};
const total = (m: Map<string, number>) => [...m.values()].reduce((s, v) => s + v, 0);

export interface Prf {
	precision: number;
	recall: number;
	f1: number;
}
const prf = (matches: number, answerTotal: number, referenceTotal: number): Prf => {
	const precision = answerTotal ? matches / answerTotal : 0;
	const recall = referenceTotal ? matches / referenceTotal : 0;
	return { precision, recall, f1: matches === 0 ? 0 : (2 * precision * recall) / (precision + recall) };
};

export interface Bleu {
	score: number;
	precisions: number[];
	matches: number[];
	totals: number[];
	brevityPenalty: number;
	candidateLength: number;
	referenceLength: number;
}

/** sentence_bleu(): suavizado «exp» y orden efectivo, como sacrebleu. */
export function bleu(answer: string, reference: string, maxN = 4): Bleu {
	const cand = tokenize(answer);
	const ref = tokenize(reference);
	const matches: number[] = [];
	const totals: number[] = [];
	for (let n = 1; n <= maxN; n++) {
		const c = ngrams(cand, n);
		matches.push(common(c, ngrams(ref, n)));
		totals.push(total(c));
	}
	const c = cand.length;
	const r = ref.length;
	const bp = c >= r ? 1 : c === 0 ? 0 : Math.exp(1 - r / c);
	const precisions = new Array(maxN).fill(0);
	const result = (score: number): Bleu => ({ score, precisions, matches, totals, brevityPenalty: bp, candidateLength: c, referenceLength: r });
	if (!matches.some((m) => m > 0)) return result(0);
	let smooth = 1;
	let order = maxN;
	for (let n = 1; n <= maxN; n++) {
		if (totals[n - 1] === 0) break;
		order = n;
		if (matches[n - 1] > 0) precisions[n - 1] = matches[n - 1] / totals[n - 1];
		else {
			smooth *= 2;
			precisions[n - 1] = 1 / (smooth * totals[n - 1]);
		}
	}
	const used = precisions.slice(0, order);
	if (used.some((p) => p === 0)) return result(0);
	return result(bp * Math.exp(used.reduce((s, p) => s + Math.log(p), 0) / order));
}

/** ROUGE-N con tokenize(). */
export function rougeN(answer: string, reference: string, n = 1): Prf {
	const c = ngrams(tokenize(answer), n);
	const r = ngrams(tokenize(reference), n);
	return prf(common(c, r), total(c), total(r));
}

export function lcsLength(a: string[], b: string[]): number {
	let previous = new Array(b.length + 1).fill(0);
	for (const x of a) {
		const current = [0];
		for (let j = 1; j <= b.length; j++) current.push(x === b[j - 1] ? previous[j - 1] + 1 : Math.max(previous[j], current[j - 1]));
		previous = current;
	}
	return previous[b.length];
}

/** ROUGE-L: la subsecuencia común más larga. */
export function rougeL(answer: string, reference: string): Prf {
	const c = tokenize(answer);
	const r = tokenize(reference);
	return prf(lcsLength(c, r), c.length, r.length);
}

/** Exact Match: 1 si las dos normalizadas son iguales. */
export function exactMatch(answer: string, reference: string): number {
	const a = normalize(answer);
	const r = normalize(reference);
	return a.length === r.length && a.every((t, i) => t === r[i]) ? 1 : 0;
}

/** F1 de tokens (bolsas de palabras normalizadas), como SQuAD. */
export function tokenF1(answer: string, reference: string): Prf & { common: number } {
	const a = normalize(answer);
	const r = normalize(reference);
	if (!a.length || !r.length) {
		const s = a.length === r.length ? 1 : 0;
		return { precision: s, recall: s, f1: s, common: 0 };
	}
	const count = (ts: string[]) => ts.reduce((m, t) => m.set(t, (m.get(t) ?? 0) + 1), new Map<string, number>());
	const shared = common(count(a), count(r));
	return { ...prf(shared, a.length, r.length), common: shared };
}

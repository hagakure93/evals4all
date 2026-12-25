// Árbol de diagnóstico de un RAG (ficha «Leer las métricas juntas», #84). Para una respuesta que
// falla, cuatro preguntas en orden; se para en la primera alarma. Cualquier valor por debajo de 1
// (o por encima de 0 en Noise Sensitivity) cuenta como alarma.

export interface Scores {
	f: number; // Faithfulness
	cr: number; // Context Recall
	ns: number; // Noise Sensitivity (más bajo, mejor)
	cp: number; // Context Precision
	ar: number; // Answer Relevancy
	fc: number; // Factual Correctness
}

export type Leaf = 'invents' | 'missing' | 'noise' | 'short';
export const STEPS: { key: Leaf; test: (s: Scores) => boolean }[] = [
	{ key: 'invents', test: (s) => s.f < 1 },
	{ key: 'missing', test: (s) => s.cr < 1 },
	{ key: 'noise', test: (s) => s.ns > 0 },
	{ key: 'short', test: () => true },
];

/** Si la respuesta está mal según la referencia. */
export const fails = (s: Scores) => s.fc < 1;

/** La hoja del árbol en la que se para una respuesta que falla. */
export function diagnose(s: Scores): Leaf {
	return STEPS.find((step) => step.test(s))!.key;
}

/** Sin referencia (producción): la alarma de la ficha. */
export const noReferenceAlarm = (s: Pick<Scores, 'f' | 'ar'>) => s.f < 1 || s.ar < 0.5;

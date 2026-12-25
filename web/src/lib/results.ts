// Resultados de los laboratorios (D-048): las fichas no escriben números a mano.
//
// Cada laboratorio guarda sus cifras en src/data/results/<métrica>.json con
// evals4all.results.save_results(). Si una ficha pide una cifra que no existe,
// la web no compila: así no puede publicarse un número inventado o desfasado.

export type ResultValue = number | string;

export interface ResultsFile {
	metric: string;
	notebook: string;
	values: Record<string, ResultValue>;
}

const files = import.meta.glob<ResultsFile>('../data/results/*.json', {
	eager: true,
	import: 'default',
});

export function getResult(metric: string, key: string): ResultValue {
	const file = files[`../data/results/${metric}.json`];
	if (!file) {
		throw new Error(
			`No hay resultados de «${metric}»: ejecuta su laboratorio para generar ` +
				`web/src/data/results/${metric}.json`,
		);
	}
	if (!(key in file.values)) {
		throw new Error(
			`El laboratorio de «${metric}» (${file.notebook}) no calcula «${key}». ` +
				`Tiene: ${Object.keys(file.values).join(', ')}`,
		);
	}
	return file.values[key];
}

/** Formatea una cifra según el idioma de la página: 0,75 en español y 0.75 en inglés. */
export function formatResult(
	value: ResultValue,
	lang: string,
	{ digits = 2, percent = false }: { digits?: number; percent?: boolean } = {},
): string {
	if (typeof value === 'string') return value;
	return new Intl.NumberFormat(lang, {
		style: percent ? 'percent' : 'decimal',
		minimumFractionDigits: digits,
		maximumFractionDigits: digits,
	}).format(value);
}

/**
 * Para las piezas interactivas: la cifra que calcula la web tiene que ser la del laboratorio
 * (redondeada a 4 decimales, como se guardan). Si no, la web no compila.
 */
export function expectResult(metric: string, key: string, value: number, what: string): void {
	const lab = Number(getResult(metric, key));
	if (Math.abs(lab - value) > 0.00051) {
		throw new Error(`${what}: la web calcula ${value} y el laboratorio de «${metric}» da ${lab} (${key})`);
	}
}

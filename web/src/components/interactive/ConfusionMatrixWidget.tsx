// Matriz de confusión interactiva (familia 01): cambias los recuentos de las cuatro casillas y
// se recalculan accuracy, accuracy equilibrada, precision, recall y F1, con la cuenta a la vista.
import { useState } from 'preact/hooks';
import { num } from '../../lib/format';

export interface Cells {
	tp: number;
	fn: number;
	fp: number;
	tn: number;
}
export interface Preset {
	label: string;
	cells: Cells;
}

// Textos; el inglés y el chino llegan con las traducciones (D-045).
const T = {
	title: 'Prueba tú: mueve los recuentos',
	lead: 'La clase positiva es abstenerse. Suma o quita casos en cada casilla, o carga uno de los ejemplos, y mira cómo cambia cada métrica.',
	presets: 'Ejemplos',
	said: ['Se abstiene', 'Responde'],
	was: ['Debía abstenerse', 'Debía responder'],
	add: 'Añadir un caso a',
	remove: 'Quitar un caso de',
	total: 'casos',
	undefined: 'sin definir',
	undefinedNote: 'Divide entre 0.',
	names: { tp: 'VP', fn: 'FN', fp: 'FP', tn: 'VN' } as Record<keyof Cells, string>,
	hints: { tp: 'acierta', fn: 'se le escapa', fp: 'falsa alarma', tn: 'acierta' } as Record<keyof Cells, string>,
};

const ratio = (a: number, b: number) => (b ? a / b : undefined);

export default function ConfusionMatrixWidget({ presets }: { presets: Preset[] }) {
	const [cells, setCells] = useState<Cells>(presets[0].cells);
	const { tp, fn, fp, tn } = cells;
	const total = tp + fn + fp + tn;
	const accuracy = ratio(tp + tn, total);
	const precision = ratio(tp, tp + fp);
	const recall = ratio(tp, tp + fn);
	const specificity = ratio(tn, tn + fp);
	const balanced = recall !== undefined && specificity !== undefined ? (recall + specificity) / 2 : undefined;
	const f1 = ratio(2 * tp, 2 * tp + fp + fn);

	const change = (key: keyof Cells, delta: number) => setCells({ ...cells, [key]: Math.max(0, Math.min(999, cells[key] + delta)) });
	const active = presets.find((p) => (Object.keys(p.cells) as (keyof Cells)[]).every((k) => p.cells[k] === cells[k]));

	// Lo que llama la atención, en una frase.
	const notes: string[] = [];
	if (tp + fn === 0) notes.push('No hay ningún caso positivo: el recall no se puede calcular.');
	else if (recall === 0 && accuracy !== undefined && accuracy >= 0.7)
		notes.push(`Accuracy de ${num(accuracy)} sin detectar ni un caso positivo: es la trampa de la accuracy. La accuracy equilibrada (${num(balanced ?? 0)}) y el recall lo destapan.`);
	else if (precision === 1 && recall !== undefined && recall < 1) notes.push(`No da ninguna falsa alarma, pero se le escapan ${fn} de ${tp + fn}.`);
	else if (recall === 1 && precision !== undefined && precision < 1) notes.push(`No se le escapa ninguno, a cambio de ${fp} ${fp === 1 ? 'falsa alarma' : 'falsas alarmas'}.`);

	const cell = (key: keyof Cells) => (
		<td class={`e4a-cm__cell e4a-cm__cell--${key === 'tp' || key === 'tn' ? 'ok' : 'err'}`}>
			<span class="e4a-cm__name">
				{T.names[key]} <span class="e4a-cm__hint">{T.hints[key]}</span>
			</span>
			<span class="e4a-cm__count">{cells[key]}</span>
			<span class="e4a-cm__buttons">
				<button type="button" class="e4a-play__btn e4a-play__btn--icon" aria-label={`${T.remove} ${T.names[key]}`} onClick={() => change(key, -1)} disabled={cells[key] === 0}>
					−
				</button>
				<button type="button" class="e4a-play__btn e4a-play__btn--icon" aria-label={`${T.add} ${T.names[key]}`} onClick={() => change(key, 1)}>
					+
				</button>
			</span>
		</td>
	);

	const stat = (name: string, href: string, value: number | undefined, formula: string) => (
		<div class="e4a-play__stat">
			<a class="e4a-play__stat-name" href={href}>
				{name}
			</a>
			<span class="e4a-play__stat-value">{value === undefined ? T.undefined : num(value)}</span>
			<span class="e4a-play__stat-formula">{value === undefined ? T.undefinedNote : formula}</span>
		</div>
	);

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			<div class="e4a-play__row" role="group" aria-label={T.presets}>
				<span class="e4a-play__label">{T.presets}</span>
				{presets.map((p) => (
					<button type="button" class="e4a-play__btn" aria-pressed={active === p} onClick={() => setCells(p.cells)} key={p.label}>
						{p.label}
					</button>
				))}
			</div>
			<div class="e4a-cm__wrap">
				<table class="e4a-cm">
					<thead>
						<tr>
							<td />
							<th scope="col">{T.said[0]}</th>
							<th scope="col">{T.said[1]}</th>
						</tr>
					</thead>
					<tbody>
						<tr>
							<th scope="row">
								{T.was[0]} <span class="e4a-cm__hint">({tp + fn})</span>
							</th>
							{cell('tp')}
							{cell('fn')}
						</tr>
						<tr>
							<th scope="row">
								{T.was[1]} <span class="e4a-cm__hint">({fp + tn})</span>
							</th>
							{cell('fp')}
							{cell('tn')}
						</tr>
					</tbody>
				</table>
				<p class="e4a-play__note">
					{total} {T.total}
				</p>
			</div>
			<div class="e4a-play__stats" aria-live="polite">
				{stat('Accuracy', '/classification/accuracy/', accuracy, `(${tp} + ${tn}) / ${total}`)}
				{stat('Accuracy equilibrada', '/classification/accuracy/', balanced, `(${tp}/${tp + fn} + ${tn}/${tn + fp}) / 2`)}
				{stat('Precision', '/classification/precision-recall-f1/', precision, `${tp} / (${tp} + ${fp})`)}
				{stat('Recall', '/classification/precision-recall-f1/', recall, `${tp} / (${tp} + ${fn})`)}
				{stat('F1', '/classification/precision-recall-f1/', f1, `2·${tp} / (2·${tp} + ${fp} + ${fn})`)}
			</div>
			<p class="e4a-play__insight" aria-live="polite">{notes[0] ?? '\u00a0'}</p>
		</section>
	);
}

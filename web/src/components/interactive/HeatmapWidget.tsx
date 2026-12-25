// Mapa de calor métricas × tipos de respuesta (familia 08, «Leer las métricas juntas»). El color
// marca cuánto peor sale cada métrica que en las respuestas buenas: así se ve la firma de cada
// fallo. Pulsa una fila para leer su firma, o una columna para ordenar.
import { useState } from 'preact/hooks';
import { num } from '../../lib/format';

export interface HeatColumn {
	key: string;
	short: string;
	name: string;
	href: string;
	lowerBetter: boolean;
}
export interface HeatRow {
	key: string;
	label: string;
	n: number;
	values: Record<string, number>;
}

const T = {
	title: 'Prueba tú: la firma de cada fallo',
	lead: 'La media de cada métrica por tipo de respuesta. Cuanto más intenso el color, peor sale la métrica frente a las respuestas buenas. Pulsa una fila para leer su firma, o el nombre de una métrica para ordenar por ella.',
	type: 'Tipo (respuestas)',
	legendLow: 'como una buena',
	legendHigh: 'mucho peor',
	alarms: 'Lo que más cambia frente a una respuesta buena',
	noAlarms: 'Ninguna métrica cae más de 0,10 frente a las respuestas buenas.',
	few: 'Con tan pocas respuestas, la media es poco fiable.',
	sortBy: 'Ordenar por',
	lower: 'más bajo, mejor',
};

export default function HeatmapWidget({ rows, columns, baseline }: { rows: HeatRow[]; columns: HeatColumn[]; baseline: string }) {
	const base = rows.find((r) => r.key === baseline)!;
	const [selected, setSelected] = useState<string>(rows.find((r) => r.key !== baseline)!.key);
	const [sort, setSort] = useState<string | null>(null);

	// Cuánto peor que una buena, de 0 a 1.
	const worse = (row: HeatRow, col: HeatColumn) => {
		const d = col.lowerBetter ? row.values[col.key] - base.values[col.key] : base.values[col.key] - row.values[col.key];
		return Math.max(0, Math.min(1, d));
	};
	const sorted = sort ? [...rows].sort((a, b) => worse(b, columns.find((c) => c.key === sort)!) - worse(a, columns.find((c) => c.key === sort)!)) : rows;
	const row = rows.find((r) => r.key === selected)!;
	const alarms = columns
		.map((c) => ({ c, d: worse(row, c) }))
		.filter((x) => x.d >= 0.1)
		.sort((a, b) => b.d - a.d);

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			<div class="e4a-heat__wrap">
				<table class="e4a-heat">
					<thead>
						<tr>
							<th scope="col" class="e4a-heat__corner">
								{T.type}
							</th>
							{columns.map((c) => (
								<th scope="col" key={c.key} aria-sort={sort === c.key ? 'descending' : undefined}>
									<button type="button" class={`e4a-heat__col${sort === c.key ? ' e4a-heat__col--on' : ''}`} title={`${T.sortBy} ${c.name}${c.lowerBetter ? ` (${T.lower})` : ''}`} onClick={() => setSort(sort === c.key ? null : c.key)}>
										{c.short}
									</button>
								</th>
							))}
						</tr>
					</thead>
					<tbody>
						{sorted.map((r) => (
							<tr class={`${r.key === selected ? 'e4a-heat__row--on' : ''}${r.key === baseline ? ' e4a-heat__row--base' : ''}`} key={r.key} onClick={() => setSelected(r.key)}>
								<th scope="row">
									<button type="button" class="e4a-heat__rowbtn" aria-pressed={r.key === selected} onClick={() => setSelected(r.key)}>
										{r.label} <span class="e4a-heat__n">({r.n})</span>
									</button>
								</th>
								{columns.map((c) => {
									const w = worse(r, c);
									return (
										<td key={c.key} class={w > 0.5 ? 'e4a-heat__cell--strong' : ''} style={{ '--e4a-heat': `${Math.round(w * 100)}%` }} title={`${r.label} · ${c.name}: ${num(r.values[c.key])}`}>
											{num(r.values[c.key])}
										</td>
									);
								})}
							</tr>
						))}
					</tbody>
				</table>
			</div>
			<p class="e4a-heat__legend" aria-hidden="true">
				<span>{T.legendLow}</span>
				<span class="e4a-heat__ramp" />
				<span>{T.legendHigh}</span>
			</p>
			<div class="e4a-heat__detail" aria-live="polite">
				<p class="e4a-heat__detail-title">
					{row.label} <span class="e4a-heat__n">({row.n})</span>
				</p>
				{row.key === baseline ? null : alarms.length ? (
					<>
						<p class="e4a-play__label">{T.alarms}</p>
						<ul>
							{alarms.map(({ c }) => (
								<li key={c.key}>
									<a href={c.href}>{c.name}</a>: {num(row.values[c.key])} (en las buenas, {num(base.values[c.key])})
								</li>
							))}
						</ul>
					</>
				) : (
					<p>{T.noAlarms}</p>
				)}
				{row.n < 3 && <p class="e4a-play__note">{T.few}</p>}
			</div>
		</section>
	);
}

// Ranking interactivo (familia 04): cambias el orden de los fragmentos que devuelve el buscador,
// el corte k y qué nota cuenta como relevante, y se recalculan Hit Rate, Precision@k, Recall@k,
// RR, AP y nDCG, con la cuenta a la vista.
import { useState } from 'preact/hooks';
import { num } from '../../lib/format';
import { scores } from '../../lib/metrics/retrieval';

export interface RankingCase {
	id: string;
	question: string;
	history: boolean;
	grades: Record<string, number>;
	rankings: Record<string, string[]>;
	chunks: Record<string, { doc: string; title: string }>;
}
type Focus = 'precision' | 'mrr' | 'map' | 'ndcg';

const T = {
	title: 'Prueba tú: reordena el ranking',
	lead: 'Sube o baja fragmentos, cambia el corte k o qué nota cuenta como relevante. Las notas de relevancia no cambian: son la verdad del dataset.',
	cases: 'Pregunta',
	load: 'Ranking',
	ideal: 'Ordenar por nota',
	k: 'Mirar los primeros',
	threshold: 'Cuenta como relevante',
	any: 'nota 1 o más',
	essential: 'solo nota 3',
	up: 'Subir',
	down: 'Bajar',
	missing: 'Relevantes que el buscador no trajo',
	history: '(pregunta de conversación: el cliente ya había hablado de su tarjeta robada)',
	grade: ['parece, pero no sirve', 'ayuda', 'ayuda', 'imprescindible'],
	noGrade: 'sin nota',
};

export default function RankingWidget({ cases, focus, initial }: { cases: RankingCase[]; focus: Focus; initial: string }) {
	const start = cases.find((c) => c.id === initial) ?? cases[0];
	const [caseId, setCaseId] = useState(start.id);
	const [ranking, setRanking] = useState(start.rankings.v1);
	const [k, setK] = useState(5);
	const [threshold, setThreshold] = useState(1);
	const c = cases.find((x) => x.id === caseId)!;
	const s = scores(ranking, c.grades, k, threshold);

	const move = (i: number, d: number) => {
		const next = [...ranking];
		[next[i], next[i + d]] = [next[i + d], next[i]];
		setRanking(next);
	};
	const pick = (id: string) => {
		const nc = cases.find((x) => x.id === id)!;
		setCaseId(id);
		setRanking(nc.rankings.v1);
	};
	const isRel = (doc: string) => (c.grades[doc] ?? -1) >= threshold;
	const top = ranking.slice(0, k);
	const relPositions = top.map((d, i) => (isRel(d) ? i + 1 : 0)).filter(Boolean);
	const missing = Object.keys(c.grades).filter((d) => c.grades[d] >= threshold && !ranking.includes(d));
	const ideal = [...ranking].sort((a, b) => (c.grades[b] ?? -1) - (c.grades[a] ?? -1));

	const apFormula = relPositions.length ? `(${relPositions.map((p, i) => `${i + 1}/${p}`).join(' + ')}) / ${s.relevant}` : `0 / ${s.relevant}`;
	const stat = (key: Focus | 'other', name: string, href: string, value: number, detail: string) => (
		<div class={`e4a-play__stat${key === focus ? ' e4a-play__stat--focus' : ''}`} key={name}>
			<a class="e4a-play__stat-name" href={href}>
				{name}
			</a>
			<span class="e4a-play__stat-value">{num(value)}</span>
			<span class="e4a-play__stat-formula">{detail}</span>
		</div>
	);
	const all = [
		{ key: 'precision', el: stat('precision', `Precision@${k}`, '/retrieval/precision-recall-at-k/', s.precision, `${s.hits} / ${k}`) },
		{ key: 'precision', el: stat('precision', `Recall@${k}`, '/retrieval/precision-recall-at-k/', s.recall, `${s.hits} / ${s.relevant}`) },
		{ key: 'precision', el: stat('other', `Hit Rate@${k}`, '/retrieval/precision-recall-at-k/', s.hitRate, s.hitRate ? 'hay al menos uno' : 'ninguno arriba') },
		{ key: 'mrr', el: stat('mrr', 'RR', '/retrieval/mrr/', s.rr, relPositions.length ? `1 / ${relPositions[0]}` : 'ninguno: 0') },
		{ key: 'map', el: stat('map', 'AP', '/retrieval/map/', s.ap, apFormula) },
		{ key: 'ndcg', el: stat('ndcg', `nDCG@${k}`, '/retrieval/ndcg/', s.ndcg, 'notas descontadas / orden ideal') },
	];
	const ordered = [...all.filter((x) => x.key === focus), ...all.filter((x) => x.key !== focus)];

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			<div class="e4a-play__row" role="group" aria-label={T.cases}>
				<span class="e4a-play__label">{T.cases}</span>
				{cases.map((x) => (
					<button type="button" class="e4a-play__btn" aria-pressed={x.id === caseId} onClick={() => pick(x.id)} key={x.id}>
						{x.id}
					</button>
				))}
			</div>
			<p class="e4a-rank__question">
				«{c.question}» {c.history && <span class="e4a-play__note">{T.history}</span>}
			</p>
			<div class="e4a-play__row" role="group" aria-label={T.load}>
				<span class="e4a-play__label">{T.load}</span>
				{Object.keys(c.rankings).map((v) => (
					<button type="button" class="e4a-play__btn" aria-pressed={ranking.join() === c.rankings[v].join()} onClick={() => setRanking(c.rankings[v])} key={v}>
						{v}
					</button>
				))}
				<button type="button" class="e4a-play__btn" aria-pressed={ranking.join() === ideal.join() && !Object.values(c.rankings).some((r) => r.join() === ranking.join())} onClick={() => setRanking(ideal)}>
					{T.ideal}
				</button>
			</div>
			<ol class="e4a-rank__list">
				{ranking.map((doc, i) => {
					const g = c.grades[doc];
					const chunk = c.chunks[doc];
					return (
						<li class={`e4a-rank__item${i >= k ? ' e4a-rank__item--out' : ''}${isRel(doc) ? ' e4a-rank__item--rel' : ''}`} key={doc}>
							<span class="e4a-rank__pos">{i + 1}</span>
							<span class={`e4a-rank__grade e4a-rank__grade--${g ?? 'none'}`} title={g === undefined ? T.noGrade : T.grade[g]}>
								{g ?? '–'}
							</span>
							<span class="e4a-rank__text">
								<span class="e4a-rank__title">{chunk.title}</span>
								<span class="e4a-rank__doc">
									{chunk.doc} · {g === undefined ? T.noGrade : T.grade[g]}
								</span>
							</span>
							<span class="e4a-rank__moves">
								<button type="button" class="e4a-play__btn e4a-play__btn--icon" aria-label={`${T.up} «${chunk.title}»`} disabled={i === 0} onClick={() => move(i, -1)}>
									↑
								</button>
								<button type="button" class="e4a-play__btn e4a-play__btn--icon" aria-label={`${T.down} «${chunk.title}»`} disabled={i === ranking.length - 1} onClick={() => move(i, 1)}>
									↓
								</button>
							</span>
						</li>
					);
				})}
			</ol>
			{missing.length > 0 && (
				<p class="e4a-play__note">
					{T.missing}: {missing.map((d) => `${c.chunks[d].title} (${c.chunks[d].doc}, nota ${c.grades[d]})`).join('; ')}.
				</p>
			)}
			<div class="e4a-play__controls">
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.k}: <strong>k = {k}</strong>
					</span>
					<input type="range" min={1} max={ranking.length} value={k} onInput={(e) => setK(Number((e.target as HTMLInputElement).value))} />
				</label>
				<div class="e4a-play__control" role="group" aria-label={T.threshold}>
					<span class="e4a-play__label">{T.threshold}</span>
					<span class="e4a-play__row e4a-play__row--tight">
						<button type="button" class="e4a-play__btn" aria-pressed={threshold === 1} onClick={() => setThreshold(1)}>
							{T.any}
						</button>
						<button type="button" class="e4a-play__btn" aria-pressed={threshold === 3} onClick={() => setThreshold(3)}>
							{T.essential}
						</button>
					</span>
				</div>
			</div>
			<div class="e4a-play__stats" aria-live="polite">
				{ordered.map((x) => x.el)}
			</div>
		</section>
	);
}

// Diagnóstico de un RAG (2f, D-034): mueves las métricas de una respuesta y el árbol de «Leer las
// métricas juntas» dice dónde nace el fallo y qué probar. Sin referencia, solo queda una alarma.
import { useState } from 'preact/hooks';
import { diagnose, fails, type Leaf, noReferenceAlarm, type Scores, STEPS } from '../../lib/diagnosis';
import { num } from '../../lib/format';

export interface DiagnosisPreset {
	id: string;
	label: string;
	question: string;
	scores: Scores;
}

const METRICS: { key: keyof Scores; name: string; href: string; lowerBetter?: boolean }[] = [
	{ key: 'fc', name: 'Factual Correctness', href: '/rag/factual-correctness/' },
	{ key: 'f', name: 'Faithfulness', href: '/rag/faithfulness/' },
	{ key: 'cr', name: 'Context Recall', href: '/rag/context-recall/' },
	{ key: 'ns', name: 'Noise Sensitivity', href: '/rag/noise-sensitivity/', lowerBetter: true },
	{ key: 'cp', name: 'Context Precision', href: '/rag/context-precision/' },
	{ key: 'ar', name: 'Answer Relevancy', href: '/rag/answer-relevancy/' },
];

const QUESTIONS: Record<Leaf, string> = {
	invents: '¿Faithfulness < 1? ¿Dice algo que el contexto no dice?',
	missing: '¿Context Recall < 1? ¿Le falta al contexto información necesaria?',
	noise: '¿Noise Sensitivity > 0? ¿Repite un dato equivocado de otro fragmento?',
	short: 'Si no: tenía todo delante y fue fiel.',
};

const LEAVES: Record<Leaf, { where: 'generación' | 'recuperación'; title: string; why: string; try: string[] }> = {
	invents: {
		where: 'generación',
		title: 'Dice lo que el contexto no dice',
		why: 'Se inventa un dato, contradice un fragmento o responde cuando debía decir «no lo sé». Aunque el contexto también fuera malo, lo correcto era abstenerse.',
		try: [
			'Lee qué afirmación falla: Faithfulness lo dice afirmación por afirmación.',
			'Pide en el prompt que responda solo con el contexto y que diga «no lo sé» cuando falte el dato.',
			'Mide la abstención como un clasificador (matriz de confusión) para no pasarte al otro extremo.',
		],
	},
	missing: {
		where: 'recuperación',
		title: 'Al contexto le falta información',
		why: 'La respuesta es fiel a lo que recibió, pero el buscador no trajo todo lo necesario.',
		try: [
			'Comprueba que el fragmento existe en el índice y que no lo corta un mal troceado.',
			'Si la pregunta viene de una conversación, reescribe la consulta con el historial.',
			'Mira Recall@k: puede que el fragmento esté, pero más abajo de los k que lee el LLM.',
		],
	},
	noise: {
		where: 'recuperación',
		title: 'Repite un fragmento que confunde',
		why: 'El contexto tenía el dato bueno, pero también otro equivocado (un folleto caducado, otro producto), y la respuesta copió el malo.',
		try: [
			'Quita del índice los documentos caducados, o marca su fecha y filtra por ella.',
			'Que el fragmento bueno salga antes: mira nDCG y Context Precision.',
			'Una aserción de cifras frente a la documentación vigente atrapa este fallo sin juez.',
		],
	},
	short: {
		where: 'generación',
		title: 'Tenía todo, pero se queda corta',
		why: 'Contexto completo, respuesta fiel y sin ruido: el LLM no usó todo lo que tenía.',
		try: [
			'Mira qué afirmación de la referencia falta (Factual Correctness la señala).',
			'Pide en el prompt que conteste a todas las partes de la pregunta, con sus condiciones y límites.',
			'Comprueba si el dato estaba enterrado al final del contexto (Context Precision).',
		],
	},
};

const T = {
	title: 'Diagnostica una respuesta',
	lead: 'Carga un caso del curso o mueve las métricas de una respuesta. El árbol hace las preguntas en orden y se para en la primera alarma.',
	examples: 'Casos',
	withRef: 'Con referencia',
	noRef: 'Sin referencia (producción)',
	mode: 'Qué tienes',
	ok: 'Coincide con la referencia (Factual Correctness = 1): no hay fallo que diagnosticar.',
	step0: '¿Está mal? Factual Correctness < 1',
	born: 'Nace en la',
	tryTitle: 'Qué probar',
	also: 'Otras alarmas encendidas',
	alsoNote: 'El árbol se para en la primera; si hay más, puede que haya dos cosas que arreglar.',
	order: 'Context Precision < 1: el fragmento que sirve no salió el primero. El árbol no mira el orden, pero el LLM sí.',
	noRefLead: 'En producción no hay referencia: solo quedan Faithfulness y Answer Relevancy. La alarma de la ficha es «Faithfulness < 1 o Answer Relevancy < 0,5».',
	alarm: 'Salta la alarma: lee este caso a mano.',
	quiet: 'Sin alarma. Ojo: sin referencia se escapan fallos, como copiar fielmente un folleto caducado.',
	abstention: 'Una abstención correcta también baja Answer Relevancy: no todas las alarmas son fallos.',
	yes: 'sí',
	no: 'no',
	notReached: 'no se llega',
};

export default function DiagnosisWidget({ presets }: { presets: DiagnosisPreset[] }) {
	const [scores, setScores] = useState<Scores>(presets[0].scores);
	const [withRef, setWithRef] = useState(true);
	const active = presets.find((p) => (Object.keys(p.scores) as (keyof Scores)[]).every((k) => p.scores[k] === scores[k]));
	const set = (key: keyof Scores, v: number) => setScores({ ...scores, [key]: v });
	const visible = METRICS.filter((m) => (withRef ? m.key !== 'ar' : m.key === 'f' || m.key === 'ar'));

	const failing = fails(scores);
	const leaf = diagnose(scores);
	const stopAt = STEPS.findIndex((s) => s.key === leaf);
	const others = STEPS.slice(stopAt + 1, 3).filter((s) => s.test(scores));
	const info = LEAVES[leaf];
	const alarm = noReferenceAlarm(scores);

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			<div class="e4a-play__row" role="group" aria-label={T.mode}>
				<span class="e4a-play__label">{T.mode}</span>
				<button type="button" class="e4a-play__btn" aria-pressed={withRef} onClick={() => setWithRef(true)}>
					{T.withRef}
				</button>
				<button type="button" class="e4a-play__btn" aria-pressed={!withRef} onClick={() => setWithRef(false)}>
					{T.noRef}
				</button>
			</div>
			<div class="e4a-play__row" role="group" aria-label={T.examples}>
				<span class="e4a-play__label">{T.examples}</span>
				{presets.map((p) => (
					<button type="button" class="e4a-play__btn" aria-pressed={active === p} onClick={() => setScores(p.scores)} key={p.id} title={`${p.id}: «${p.question}»`}>
						{p.label}
					</button>
				))}
			</div>
			{active && (
				<p class="e4a-play__note">
					{active.id}: «{active.question}»
				</p>
			)}
			<div class="e4a-play__controls">
				{visible.map((m) => (
					<label class="e4a-play__control" key={m.key}>
						<span class="e4a-play__label">
							<a href={m.href}>{m.name}</a>: <strong>{num(scores[m.key])}</strong>
							{m.lowerBetter ? ' (más bajo, mejor)' : ''}
						</span>
						<input type="range" min={0} max={100} value={Math.round(scores[m.key] * 100)} onInput={(e) => set(m.key, Number((e.target as HTMLInputElement).value) / 100)} />
					</label>
				))}
			</div>

			{withRef ? (
				<div aria-live="polite">
					<ol class="e4a-diag__steps">
						<li class={`e4a-diag__step e4a-diag__step--${failing ? 'yes' : 'no'}`}>
							<span>{T.step0}</span>
							<strong>{failing ? T.yes : T.no}</strong>
						</li>
						{failing &&
							STEPS.map((s, i) => (
								<li class={`e4a-diag__step e4a-diag__step--${i < stopAt ? 'no' : i === stopAt ? 'yes' : 'skip'}`} key={s.key}>
									<span>{QUESTIONS[s.key]}</span>
									<strong>{i < stopAt ? T.no : i === stopAt ? (s.key === 'short' ? '' : T.yes) : T.notReached}</strong>
								</li>
							))}
					</ol>
					{failing ? (
						<div class="e4a-diag__leaf">
							<p class="e4a-diag__where">
								{T.born} <strong>{info.where}</strong>
							</p>
							<p class="e4a-diag__title">{info.title}</p>
							<p>{info.why}</p>
							<p class="e4a-play__label">{T.tryTitle}</p>
							<ul>
								{info.try.map((t) => (
									<li key={t}>{t}</li>
								))}
							</ul>
							{others.length > 0 && (
								<p class="e4a-play__insight">
									{T.also}: {others.map((o) => LEAVES[o.key].title.toLowerCase()).join('; ')}. {T.alsoNote}
								</p>
							)}
							{scores.cp < 1 && leaf !== 'invents' && <p class="e4a-play__note">{T.order}</p>}
						</div>
					) : (
						<p class="e4a-play__insight">{T.ok}</p>
					)}
				</div>
			) : (
				<div class="e4a-diag__leaf" aria-live="polite">
					<p>{T.noRefLead}</p>
					<p class="e4a-diag__title">{alarm ? T.alarm : T.quiet}</p>
					{alarm && scores.ar < 0.5 && scores.f === 1 && <p class="e4a-play__note">{T.abstention}</p>}
				</div>
			)}
		</section>
	);
}

// Explorador de Faithfulness (familia 08): la respuesta partida en afirmaciones, con el veredicto
// del juez en cada una. Cambias los veredictos y ves cómo se mueven Ragas y DeepEval, que no
// cuentan igual lo que el contexto no dice.
import { useState } from 'preact/hooks';
import { num } from '../../lib/format';

type Verdict = 'yes' | 'borderline' | 'no';
export interface FaithfulnessExample {
	id: string;
	label: string;
	question: string;
	answer: string;
	claims: { text: string; deepeval: Verdict; reason: string; vs_reference: string }[];
}

const T = {
	title: 'Prueba tú: cambia los veredictos',
	lead: 'El juez parte la respuesta en afirmaciones y decide, para cada una, si el contexto la respalda. Cambia sus veredictos y mira las dos notas.',
	examples: 'Respuesta',
	question: 'Pregunta',
	answer: 'Respuesta',
	claims: 'Afirmaciones',
	verdicts: { yes: 'El contexto lo dice', borderline: 'No lo dice', no: 'Dice lo contrario' } as Record<Verdict, string>,
	judge: 'El juez',
	reset: 'Volver a los veredictos del juez',
	reference: { coincide: 'coincide con la referencia', contradice: 'contradice la referencia', sobra: 'la referencia no lo dice' } as Record<string, string>,
	ragas: 'Ragas (y DeepEval estricto)',
	ragasHow: 'solo cuenta lo que el contexto dice',
	deepeval: 'DeepEval, por defecto',
	deepevalHow: 'solo resta lo que el contexto contradice',
};

export default function FaithfulnessWidget({ examples }: { examples: FaithfulnessExample[] }) {
	const [id, setId] = useState(examples[0].id);
	const ex = examples.find((e) => e.id === id)!;
	const judged = ex.claims.map((c) => c.deepeval);
	const [verdicts, setVerdicts] = useState<Verdict[]>(judged);
	const pick = (next: string) => {
		setId(next);
		setVerdicts(examples.find((e) => e.id === next)!.claims.map((c) => c.deepeval));
	};
	const n = verdicts.length;
	const yes = verdicts.filter((v) => v === 'yes').length;
	const notNo = verdicts.filter((v) => v !== 'no').length;
	const ragas = yes / n;
	const deepeval = notNo / n;
	const changed = verdicts.some((v, i) => v !== judged[i]);

	let insight = '';
	const contradictsRef = ex.claims.some((c) => c.vs_reference === 'contradice');
	if (ragas === 1 && contradictsRef) insight = 'Nota máxima y, sin embargo, falsa: es fiel a un fragmento equivocado que también se recuperó. Faithfulness no mira la referencia.';
	else if (ragas < deepeval) insight = `Las dos herramientas no hacen la misma pregunta: lo que el contexto no dice baja la nota de Ragas, pero no la de DeepEval por defecto (${num(ragas)} frente a ${num(deepeval)}).`;
	else if (ragas === 0) insight = 'Ninguna afirmación sale del contexto.';

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			<div class="e4a-play__row" role="group" aria-label={T.examples}>
				<span class="e4a-play__label">{T.examples}</span>
				{examples.map((e) => (
					<button type="button" class="e4a-play__btn" aria-pressed={e.id === id} onClick={() => pick(e.id)} key={e.id}>
						{e.label}
					</button>
				))}
			</div>
			<dl class="e4a-faith__case">
				<dt>{T.question}</dt>
				<dd>«{ex.question}»</dd>
				<dt>{T.answer}</dt>
				<dd>«{ex.answer}»</dd>
			</dl>
			<ol class="e4a-faith__claims">
				{ex.claims.map((c, i) => (
					<li class={`e4a-faith__claim e4a-faith__claim--${verdicts[i]}`} key={`${id}-${i}`}>
						<span class="e4a-faith__text">{c.text}</span>
						<span class="e4a-play__row e4a-play__row--tight" role="radiogroup" aria-label={c.text}>
							{(['yes', 'borderline', 'no'] as Verdict[]).map((v) => (
								<button type="button" role="radio" class="e4a-play__btn" aria-checked={verdicts[i] === v} onClick={() => setVerdicts(verdicts.map((x, j) => (j === i ? v : x)))} key={v}>
									{T.verdicts[v]}
								</button>
							))}
						</span>
						<span class="e4a-faith__why">
							{T.judge}: {c.reason} <span class="e4a-badge">{T.reference[c.vs_reference] ?? c.vs_reference}</span>
						</span>
					</li>
				))}
			</ol>
			<div class="e4a-play__stats" aria-live="polite">
				<div class="e4a-play__stat e4a-play__stat--focus">
					<a class="e4a-play__stat-name" href="/rag/faithfulness/">
						{T.ragas}
					</a>
					<span class="e4a-play__stat-value">{num(ragas)}</span>
					<span class="e4a-play__stat-formula">
						{yes} / {n}: {T.ragasHow}
					</span>
				</div>
				<div class="e4a-play__stat">
					<a class="e4a-play__stat-name" href="/rag/faithfulness/">
						{T.deepeval}
					</a>
					<span class="e4a-play__stat-value">{num(deepeval)}</span>
					<span class="e4a-play__stat-formula">
						{notNo} / {n}: {T.deepevalHow}
					</span>
				</div>
			</div>
			<p class="e4a-play__insight" aria-live="polite">{insight || '\u00a0'}</p>
			{changed && (
				<p>
					<button type="button" class="e4a-play__btn" onClick={() => setVerdicts(judged)}>
						{T.reset}
					</button>
				</p>
			)}
		</section>
	);
}

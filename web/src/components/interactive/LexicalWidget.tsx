// Calculadora léxica en vivo (familia 02): escribe una referencia y una respuesta y salen
// Exact Match, F1 de tokens, BLEU, ROUGE-1 y ROUGE-L, con las palabras que coinciden marcadas.
import { useMemo, useState } from 'preact/hooks';
import { num } from '../../lib/format';
import { bleu, exactMatch, rougeL, rougeN, tokenF1, tokenize } from '../../lib/metrics/lexical';

export interface LexicalExample {
	id: string;
	question: string;
	reference: string;
	answers: { key: string; label: string; text: string }[];
}

type Focus = 'bleu' | 'rouge' | 'exact';

const T = {
	title: 'Prueba tú: calculadora en vivo',
	lead: 'Elige un caso del curso o escribe el tuyo. Las cifras se recalculan con cada letra, con las mismas reglas que el laboratorio.',
	question: 'Pregunta',
	reference: 'Referencia',
	answer: 'Respuesta',
	answerWords: 'Palabras de la respuesta que están en la referencia',
	referenceWords: 'Palabras de la referencia que recoge la respuesta',
	of: 'de',
	tokens: 'Se cuentan palabras en minúsculas y sin puntuación; las cifras van enteras. Exact Match y F1 de tokens además quitan tildes y artículos.',
};

// Cada palabra de un lado recoge, como mucho, una aparición de la misma palabra en el otro.
function marks(tokens: string[], other: string[]) {
	const left = new Map<string, number>();
	for (const t of other) left.set(t, (left.get(t) ?? 0) + 1);
	return tokens.map((t) => {
		const n = left.get(t) ?? 0;
		if (n > 0) left.set(t, n - 1);
		return { t, hit: n > 0 };
	});
}

export default function LexicalWidget({ examples, focus }: { examples: LexicalExample[]; focus: Focus }) {
	const [reference, setReference] = useState(examples[0].reference);
	const [answer, setAnswer] = useState(examples[0].answers[1]?.text ?? examples[0].answers[0].text);

	const r = useMemo(() => {
		const b = bleu(answer, reference);
		return { b, f1: tokenF1(answer, reference), em: exactMatch(answer, reference), r1: rougeN(answer, reference, 1), rl: rougeL(answer, reference) };
	}, [answer, reference]);
	const ansTokens = marks(tokenize(answer), tokenize(reference));
	const refTokens = marks(tokenize(reference), tokenize(answer));
	const hits = (list: { hit: boolean }[]) => list.filter((x) => x.hit).length;

	const stat = (key: Focus | 'other', name: string, href: string, value: string, detail: string) => (
		<div class={`e4a-play__stat${key === focus ? ' e4a-play__stat--focus' : ''}`}>
			<a class="e4a-play__stat-name" href={href}>
				{name}
			</a>
			<span class="e4a-play__stat-value">{value}</span>
			<span class="e4a-play__stat-formula">{detail}</span>
		</div>
	);
	const stats = [
		stat('exact', 'Exact Match', '/lexical/exact-match/', String(r.em), r.em ? 'Iguales tras normalizar' : 'No son iguales tras normalizar'),
		stat('exact', 'F1 de tokens', '/lexical/exact-match/', num(r.f1.f1), `P ${num(r.f1.precision)} · R ${num(r.f1.recall)}`),
		stat('bleu', 'BLEU', '/lexical/bleu/', num(r.b.score), `p1–p4 ${r.b.precisions.map((p) => num(p)).join(' · ')} · BP ${num(r.b.brevityPenalty)}`),
		stat('rouge', 'ROUGE-1 (F1)', '/lexical/rouge/', num(r.r1.f1), `P ${num(r.r1.precision)} · R ${num(r.r1.recall)}`),
		stat('rouge', 'ROUGE-L (F1)', '/lexical/rouge/', num(r.rl.f1), `P ${num(r.rl.precision)} · R ${num(r.rl.recall)}`),
	];
	// La métrica de la ficha va primero.
	const order = { exact: [0, 1, 2, 3, 4], bleu: [2, 0, 1, 3, 4], rouge: [3, 4, 0, 1, 2] }[focus];

	return (
		<section class="e4a-play not-content" aria-label={T.title}>
			<p class="e4a-play__title">{T.title}</p>
			<p class="e4a-play__lead">{T.lead}</p>
			{examples.map((ex) => (
				<div class="e4a-play__row" role="group" aria-label={`${ex.id}: ${ex.question}`} key={ex.id}>
					<span class="e4a-play__label">{ex.id}</span>
					{ex.answers.map((a) => (
						<button
							type="button"
							class="e4a-play__btn"
							aria-pressed={reference === ex.reference && answer === a.text}
							onClick={() => {
								setReference(ex.reference);
								setAnswer(a.text);
							}}
							key={a.key}
						>
							{a.label}
						</button>
					))}
				</div>
			))}
			<div class="e4a-lex__texts">
				<label class="e4a-lex__field">
					<span class="e4a-play__label">{T.reference}</span>
					<textarea rows={3} value={reference} onInput={(e) => setReference((e.target as HTMLTextAreaElement).value)} />
				</label>
				<label class="e4a-lex__field">
					<span class="e4a-play__label">{T.answer}</span>
					<textarea rows={3} value={answer} onInput={(e) => setAnswer((e.target as HTMLTextAreaElement).value)} />
				</label>
			</div>
			<div class="e4a-play__stats" aria-live="polite">
				{order.map((i) => stats[i])}
			</div>
			<p class="e4a-lex__caption">
				{T.answerWords}: <strong>{hits(ansTokens)}</strong> {T.of} {ansTokens.length}
			</p>
			<p class="e4a-lex__tokens">
				{ansTokens.map((x, i) => (
					<span class={`e4a-lex__tok${x.hit ? ' e4a-lex__tok--hit' : ''}`} key={i}>
						{x.t}
					</span>
				))}
			</p>
			<p class="e4a-lex__caption">
				{T.referenceWords}: <strong>{hits(refTokens)}</strong> {T.of} {refTokens.length}
			</p>
			<p class="e4a-lex__tokens">
				{refTokens.map((x, i) => (
					<span class={`e4a-lex__tok${x.hit ? ' e4a-lex__tok--hit' : ''}`} key={i}>
						{x.t}
					</span>
				))}
			</p>
			<p class="e4a-play__note">{T.tokens}</p>
		</section>
	);
}

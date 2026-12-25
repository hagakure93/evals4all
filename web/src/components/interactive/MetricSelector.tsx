// Selector de métricas por entradas (D-088): marcas lo que tienes y lo que puedes usar, y
// salen las métricas que puedes calcular ya y las que tendrías con una sola pieza más.
// Todo se filtra en el navegador a partir de los metadatos de las fichas: no hay ningún LLM.
// La selección se guarda en la dirección (#tengo=…&puedo=…) para poder compartirla.
import { useEffect, useMemo, useState } from 'preact/hooks';

export interface SelectorMetric {
	id: string;
	name: string;
	tagline: string;
	href: string;
	inputs: string[];
	needs: string[];
	family: { number: string; label: string; color: string };
}

export interface SelectorOption {
	key: string;
	label: string;
	hint?: string;
}

interface Props {
	metrics: SelectorMetric[];
	inputs: SelectorOption[];
	needs: SelectorOption[];
	initial: string[];
	text: Record<string, string>;
}

const parseHash = (hash: string) => {
	const params = new URLSearchParams(hash.replace(/^#/, ''));
	const list = (key: string) => (params.get(key) ?? '').split(',').filter(Boolean);
	return params.has('tengo') ? { have: list('tengo'), can: list('puedo') } : undefined;
};

export default function MetricSelector({ metrics, inputs, needs, initial, text }: Props) {
	const [have, setHave] = useState<string[]>(initial);
	const [can, setCan] = useState<string[]>([]);

	// Al cargar (y si cambia el # a mano), la selección que venga en la dirección; después,
	// cada cambio se guarda en ella. «loaded» evita escribir la selección inicial encima del #
	// antes de haberlo leído.
	const [loaded, setLoaded] = useState(false);
	useEffect(() => {
		const known = new Set([...inputs, ...needs].map((o) => o.key));
		const read = () => {
			const fromHash = parseHash(window.location.hash);
			if (fromHash) {
				setHave(fromHash.have.filter((k) => known.has(k)));
				setCan(fromHash.can.filter((k) => known.has(k)));
			}
			setLoaded(true);
		};
		read();
		window.addEventListener('hashchange', read);
		return () => window.removeEventListener('hashchange', read);
	}, []);
	useEffect(() => {
		if (!loaded) return;
		const hash = `#tengo=${have.join(',')}&puedo=${can.join(',')}`;
		if (window.location.hash !== hash) history.replaceState(null, '', hash);
	}, [loaded, have, can]);

	const toggle = (list: string[], set: (v: string[]) => void, key: string) =>
		set(list.includes(key) ? list.filter((k) => k !== key) : [...list, key]);

	const { ready, almost } = useMemo(() => {
		const rows = metrics.map((m) => {
			const missing = [
				...m.inputs.filter((i) => !have.includes(i)).map((key) => ({ key, kind: 'input' as const })),
				...m.needs.filter((n) => n !== 'none' && !can.includes(n)).map((key) => ({ key, kind: 'need' as const })),
			];
			return { metric: m, missing };
		});
		return {
			ready: rows.filter((r) => r.missing.length === 0).map((r) => r.metric),
			almost: rows.filter((r) => r.missing.length === 1),
		};
	}, [metrics, have, can]);

	const name = (key: string, kind: 'input' | 'need') => (kind === 'input' ? inputs : needs).find((o) => o.key === key)?.label ?? key;
	const needLabels = (m: SelectorMetric) => m.needs.map((n) => needs.find((o) => o.key === n)?.label ?? text.codeOnly);

	const card = (m: SelectorMetric, missing?: { key: string; kind: 'input' | 'need' }) => (
		<li key={m.id}>
			<a class="e4a-selector__card" href={m.href} style={{ '--e4a-family': m.family.color }}>
				<span class="e4a-selector__family">
					{m.family.number} · {m.family.label}
				</span>
				<span class="e4a-selector__name">{m.name}</span>
				<span class="e4a-selector__tagline">{m.tagline}</span>
				<span class="e4a-selector__needs">
					{missing ? (
						<span class="e4a-selector__missing">
							{text.missing}: {name(missing.key, missing.kind)}
						</span>
					) : (
						needLabels(m).map((label) => (
							<span class="e4a-badge" key={label}>
								{label}
							</span>
						))
					)}
				</span>
			</a>
		</li>
	);

	const chips = (options: SelectorOption[], list: string[], set: (v: string[]) => void) => (
		<div class="e4a-selector__chips">
			{options.map((o) => (
				<label class={`e4a-selector__chip${list.includes(o.key) ? ' e4a-selector__chip--on' : ''}`} key={o.key}>
					<input type="checkbox" checked={list.includes(o.key)} onChange={() => toggle(list, set, o.key)} />
					<span class="e4a-selector__chip-name">{o.label}</span>
					{o.hint && <span class="e4a-selector__chip-hint">{o.hint}</span>}
				</label>
			))}
		</div>
	);

	return (
		<div class="e4a-selector not-content">
			<fieldset class="e4a-selector__group">
				<legend>{text.haveTitle}</legend>
				{chips(inputs, have, setHave)}
			</fieldset>
			<fieldset class="e4a-selector__group">
				<legend>{text.canTitle}</legend>
				<p class="e4a-selector__note">{text.canNote}</p>
				{chips(needs, can, setCan)}
			</fieldset>
			<p class="e4a-selector__actions">
				<button
					type="button"
					class="e4a-selector__reset"
					onClick={() => {
						setHave([]);
						setCan([]);
					}}
				>
					{text.reset}
				</button>
			</p>

			<h2 class="e4a-selector__title" aria-live="polite">
				{have.length === 0 ? text.empty : ready.length === 0 ? text.none : (ready.length === 1 ? text.readyOne : text.ready.replace('{n}', String(ready.length)))}
			</h2>
			{ready.length > 0 && <ul class="e4a-selector__list">{ready.map((m) => card(m))}</ul>}

			{have.length > 0 && almost.length > 0 && (
				<>
					<h2 class="e4a-selector__title e4a-selector__title--almost">{almost.length === 1 ? text.almostOne : text.almost.replace('{n}', String(almost.length))}</h2>
					<ul class="e4a-selector__list">{almost.map((r) => card(r.metric, r.missing[0]))}</ul>
				</>
			)}
		</div>
	);
}

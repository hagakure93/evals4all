// Relaciones entre métricas: eliges una ficha y salen las que se confunden con ella y las que
// la complementan (en los dos sentidos, según metrics/<id>.yaml). Pulsar una la pone en el centro.
import { useEffect, useState } from 'preact/hooks';

export interface RelNode {
	id: string;
	name: string;
	tagline: string;
	href: string;
	family: { number: string; label: string; color: string };
	confused: string[];
	complements: string[];
}

const T = {
	pick: 'Ficha',
	open: 'Abrir la ficha',
	confused: 'Se confunde con',
	confusedNote: 'Parecen medir lo mismo, pero no.',
	complements: 'Se complementa con',
	complementsNote: 'Miran lo que esta no ve: úsalas juntas.',
	none: 'Ninguna.',
	center: 'Ver sus relaciones',
};

export default function RelationsWidget({ nodes, initial }: { nodes: RelNode[]; initial: string }) {
	const byId = new Map(nodes.map((n) => [n.id, n]));
	const [id, setId] = useState(initial);
	useEffect(() => {
		const read = () => {
			const h = decodeURIComponent(window.location.hash.slice(1));
			if (byId.has(h)) setId(h);
		};
		read();
		window.addEventListener('hashchange', read);
		return () => window.removeEventListener('hashchange', read);
	}, []);
	const go = (next: string) => {
		setId(next);
		history.replaceState(null, '', `#${next}`);
	};
	const node = byId.get(id)!;
	const families = [...new Map(nodes.map((n) => [n.family.number, n.family])).values()];

	const card = (other: RelNode) => (
		<li class="e4a-rel__card" style={{ '--e4a-family': other.family.color }} key={other.id}>
			<button type="button" class="e4a-rel__go" onClick={() => go(other.id)} aria-label={`${T.center}: ${other.name}`}>
				<span class="e4a-rel__family">
					{other.family.number} · {other.family.label}
				</span>
				<span class="e4a-rel__name">{other.name}</span>
				<span class="e4a-rel__tagline">{other.tagline}</span>
			</button>
		</li>
	);
	const group = (title: string, note: string, ids: string[]) => (
		<div class="e4a-rel__group">
			<p class="e4a-play__label">
				{title} ({ids.length})
			</p>
			<p class="e4a-play__note">{note}</p>
			{ids.length ? <ul class="e4a-rel__list">{ids.map((x) => card(byId.get(x)!))}</ul> : <p class="e4a-play__note">{T.none}</p>}
		</div>
	);

	return (
		<section class="e4a-play not-content" aria-label="Relaciones entre métricas" style={{ '--e4a-family': node.family.color }}>
			<label class="e4a-rel__pick">
				<span class="e4a-play__label">{T.pick}</span>
				<select value={id} onChange={(e) => go((e.target as HTMLSelectElement).value)}>
					{families.map((f) => (
						<optgroup label={`${f.number} · ${f.label}`} key={f.number}>
							{nodes
								.filter((n) => n.family.number === f.number)
								.map((n) => (
									<option value={n.id} key={n.id}>
										{n.name}
									</option>
								))}
						</optgroup>
					))}
				</select>
			</label>
			<div class="e4a-rel__center" aria-live="polite">
				<span class="e4a-rel__family">
					{node.family.number} · {node.family.label}
				</span>
				<span class="e4a-rel__title">{node.name}</span>
				<span class="e4a-rel__tagline">{node.tagline}</span>
				<a href={node.href}>{T.open}</a>
			</div>
			<div class="e4a-rel__groups">
				{group(T.confused, T.confusedNote, node.confused)}
				{group(T.complements, T.complementsNote, node.complements)}
			</div>
		</section>
	);
}

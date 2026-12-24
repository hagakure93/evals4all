// Hyōka en la web (D-037, D-043, D-086): la misma pieza en la portada y en cada familia.
//
// - Portada: saluda dos veces y se queda en reposo, respirando en bucle lento.
// - Familia: señala dos veces, desaparece en una nube de humo («puf») y vuelve con el
//   accesorio de la familia. El humo tapa el cambio de tamaño entre la tira y la imagen.
// - Cierre de la portada: el busto con un guiño y un consejo para empezar (una expresión).
// - Con movimiento reducido, solo la imagen final, sin animación (estilos en hyoka.css).
//
// Devuelve HTML en texto porque la portada lo pasa al hero de Starlight (routeData.ts); la
// página de familia lo pinta con set:html. Los textos salen de dialogues.json, traducibles.
import dialogues from '../data/dialogues.json';
import hyoka from '../data/hyoka.json';

type Scene = { kind: 'home' } | { kind: 'homeEnd' } | { kind: 'family'; id: string };

const ALT: Record<string, { home: string; homeEnd: string; family: string }> = {
	es: {
		home: 'Hyōka, la mascota de Evals4all, saluda con la mano',
		homeEnd: 'Hyōka guiña un ojo y hace el gesto de la victoria',
		family: 'Hyōka con el objeto que representa esta familia',
	},
};

const escape = (text: string) =>
	text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');

const frames = (file: string, role: 'enter' | 'loop') =>
	`<span class="e4a-hyoka__frames e4a-hyoka__${role}" style="background-image:url('${file}')"></span>`;

export function hyokaHtml(scene: Scene, lang = 'es'): string {
	const alt = ALT[lang] ?? ALT.es;
	const pick = (text: Record<string, string>) => escape(text[lang] ?? text.es);
	const anim = hyoka.animations as Record<string, { file: string }>;

	if (scene.kind === 'home') {
		return [
			'<figure class="e4a-hyoka e4a-hyoka--home">',
			`<figcaption class="e4a-bubble">${pick(dialogues.home)}</figcaption>`,
			`<div class="e4a-hyoka__stage" role="img" aria-label="${escape(alt.home)}">`,
			frames(anim[hyoka.home.enter].file, 'enter'),
			frames(anim[hyoka.home.loop].file, 'loop'),
			'</div>',
			'</figure>',
		].join('');
	}

	if (scene.kind === 'homeEnd') {
		return [
			'<figure class="e4a-hyoka e4a-hyoka--bust">',
			`<img class="e4a-hyoka__bust" src="${hyoka.expressions.guino}" alt="${escape(alt.homeEnd)}" width="320" height="320" loading="lazy" decoding="async">`,
			`<figcaption class="e4a-bubble">${pick(dialogues.homeEnd)}</figcaption>`,
			'</figure>',
		].join('');
	}

	const family = (hyoka.families as Record<string, { image: string; action: string }>)[scene.id];
	const text = (dialogues.families as Record<string, Record<string, string>>)[scene.id];
	if (!family || !text) {
		throw new Error(`Falta Hyōka o su diálogo para la familia «${scene.id}»`);
	}
	return [
		'<figure class="e4a-hyoka e4a-hyoka--family">',
		`<div class="e4a-hyoka__stage" role="img" aria-label="${escape(alt.family)}">`,
		frames(anim[family.action].file, 'enter'),
		'<span class="e4a-hyoka__puf" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>',
		`<img class="e4a-hyoka__final" src="${family.image}" alt="" width="640" height="640" decoding="async">`,
		'</div>',
		`<figcaption class="e4a-bubble">${pick(text)}</figcaption>`,
		'</figure>',
	].join('');
}

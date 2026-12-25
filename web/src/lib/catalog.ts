// Catálogo de la web: las familias de families.json con sus fichas, en el orden de la barra
// lateral. Todo sale de los datos (families.json, metrics/<id>.yaml y el orden de cada página),
// así que una ficha nueva aparece sola en la portada y en la página de su familia.
import { getCollection } from 'astro:content';

import families from '../data/families.json';
import { pick } from './labels';

export interface CatalogSheet {
	id: string;
	href: string;
	order: number;
	kind: 'metric' | 'concept';
	name: string;
	tagline: string;
	summary: string;
	inputs: string[];
	needs: string[];
	detects?: string;
	misses?: string;
	simulated: boolean;
	notebook?: string;
	formula?: string;
	underlying?: string | null;
	range?: [number | null, number | null];
	higherIsBetter?: boolean;
	referenceFree?: boolean;
	tools: string[];
	confusedWith: string[];
	complements: string[];
}

export interface CatalogFamily {
	id: string;
	slug: string;
	number: string;
	color: string;
	core: boolean;
	label: string;
	href: string;
	description?: string;
	sheets: CatalogSheet[];
}

export async function getCatalog(lang = 'es'): Promise<CatalogFamily[]> {
	const metrics = new Map((await getCollection('metrics')).map((entry) => [entry.id, entry.data]));
	// Solo las páginas en español, que están en la raíz; las de en/ y zh/ llegan en la fase 2b.
	const pages = (await getCollection('docs')).filter(
		(page) => !page.id.startsWith('en/') && !page.id.startsWith('zh/'),
	);

	return families.map((family) => {
		const intro = pages.find((page) => page.id === family.slug);
		const sheets = pages
			.filter((page) => page.id.startsWith(`${family.slug}/`))
			.map((page) => {
				const route = page.id.slice(family.slug.length + 1);
				const id = route.replaceAll('-', '_'); // D-045: la ruta es el id con guiones
				const sheet = metrics.get(id);
				if (!sheet) {
					throw new Error(`La página ${page.id} no tiene metrics/${id}.yaml`);
				}
				return {
					id,
					href: `/${page.id}/`,
					order: page.data.sidebar.order ?? 0,
					kind: sheet.kind,
					name: pick(sheet.name, lang)!,
					tagline: pick(sheet.tagline, lang)!,
					summary: pick(sheet.summary, lang)!,
					inputs: sheet.inputs ?? [],
					needs: sheet.needs ?? [],
					detects: pick(sheet.detects, lang),
					misses: pick(sheet.misses, lang),
					simulated: sheet.simulated ?? false,
					notebook: sheet.notebook,
					formula: pick(sheet.formula, lang),
					underlying: sheet.underlying,
					range: sheet.range,
					higherIsBetter: sheet.higher_is_better,
					referenceFree: sheet.reference_free,
					tools: sheet.tools ?? [],
					confusedWith: sheet.relations?.confused_with ?? [],
					complements: sheet.relations?.complements ?? [],
				};
			})
			.sort((a, b) => a.order - b.order);
		return {
			id: family.id,
			slug: family.slug,
			number: family.id.slice(0, 2),
			color: family.color,
			core: family.core,
			label: family.label[lang as 'es'] ?? family.label.es,
			href: `/${family.slug}/`,
			description: intro?.data.description,
			sheets,
		};
	});
}

export async function getFamily(slug: string, lang = 'es'): Promise<CatalogFamily> {
	const family = (await getCatalog(lang)).find((f) => f.slug === slug || f.id === slug);
	if (!family) {
		throw new Error(`No existe la familia «${slug}» en families.json`);
	}
	return family;
}

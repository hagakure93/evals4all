// El color de una familia (families.json), para el borde de las piezas interactivas.
import families from '../../data/families.json';

export function familyColor(slug: string): string {
	const family = families.find((f) => f.slug === slug);
	if (!family) throw new Error(`No existe la familia «${slug}»`);
	return family.color;
}

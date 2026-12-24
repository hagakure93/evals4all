// Datos de ruta de Starlight: en la portada, el hueco de imagen del hero lo ocupa Hyōka,
// animado y con su bocadillo de presentación (D-037). Es el mecanismo oficial de Starlight
// para cambiar los datos de una página sin copiar sus componentes.
import { defineRouteMiddleware } from '@astrojs/starlight/route-data';

import { hyokaHtml } from './lib/hyoka';

export const onRequest = defineRouteMiddleware((context) => {
	const route = context.locals.starlightRoute;
	const hero = route.entry.data.hero;
	if (hero?.image && 'html' in hero.image && hero.image.html.includes('data-e4a-hyoka')) {
		hero.image = { html: hyokaHtml({ kind: 'home' }, route.lang), alt: '' };
	}
});

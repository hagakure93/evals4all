// Configuración de la web de Evals4all (Astro + Starlight, D-016).
//
// - Español en la raíz; inglés y chino con prefijo, aún sin contenido (D-045).
// - Rutas con identificadores en inglés: /lexical/bleu (D-045).
// - Se sirve en la raíz de evals4all.com (base '/'), desplegada desde main (D-049).
// - Al pie de cada página, «¿Has visto un error?» abre la plantilla de erratas (D-042).
// - Preact solo para las piezas interactivas (D-016); el resto de la web no carga JavaScript de Preact.
import preact from '@astrojs/preact';
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

import families from './src/data/families.json' with { type: 'json' };

// Barra lateral: una sección por familia, en el orden de la ruta sugerida (D-031).
// Las familias de las oleadas llevan la insignia «Próximamente» (D-035).
const sidebar = families.map((family) => ({
	label: family.label.es,
	translations: { en: family.label.en },
	collapsed: !family.core,
	...(family.core ? {} : { badge: { text: 'Próximamente', variant: 'note' } }),
	items: [{ autogenerate: { directory: family.slug } }],
}));

export default defineConfig({
	site: 'https://evals4all.com',
	base: '/',
	trailingSlash: 'ignore',
	integrations: [
		preact(),
		starlight({
			title: 'Evals4all',
			// Hyōka junto al nombre y como icono de la pestaña (D-086).
			logo: { src: './src/assets/hyoka-avatar.webp', alt: 'Hyōka', replacesTitle: false },
			favicon: '/hyoka/favicon-32.png',
			head: [
				{ tag: 'link', attrs: { rel: 'icon', href: '/hyoka/favicon-16.png', sizes: '16x16' } },
				{ tag: 'link', attrs: { rel: 'icon', href: '/hyoka/favicon-48.png', sizes: '48x48' } },
				// Visitas con GoatCounter (D-023): sin cookies y sin datos personales. Versión fija del
				// script con su huella de integridad: si alguien lo cambia, el navegador no lo ejecuta.
				// No cuenta en localhost. Es el único servicio externo que carga la web.
				{
					tag: 'script',
					attrs: {
						'data-goatcounter': 'https://evals4all.goatcounter.com/count',
						async: true,
						src: 'https://gc.zgo.at/count.v5.js',
						crossorigin: 'anonymous',
						integrity: 'sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ',
					},
				},
			],
			description:
				'Aprende a evaluar LLM, RAG y agentes, métrica a métrica, con teoría y laboratorios.',
			defaultLocale: 'root',
			locales: {
				root: { label: 'Español', lang: 'es' },
				en: { label: 'English', lang: 'en' },
				zh: { label: '简体中文', lang: 'zh-CN' },
			},
			social: [
				{
					icon: 'github',
					label: 'GitHub',
					href: 'https://github.com/hagakure93/evals4all',
				},
			],
			sidebar,
			// En la portada, Hyōka animado ocupa el hueco de imagen del hero (D-037).
			routeMiddleware: './src/routeData.ts',
			// Tipografía y colores de refactoring.guru (D-085): PT Sans y Fira Code, alojadas en la web.
			// Fichas sin emojis: la jerarquía se marca con tipografía (D-068).
			customCss: [
				'@fontsource/pt-sans/400.css',
				'@fontsource/pt-sans/400-italic.css',
				'@fontsource/pt-sans/700.css',
				'@fontsource/fira-code/400.css',
				'./src/styles/tipografia.css',
				'./src/styles/tema.css',
				'./src/styles/fichas.css',
				'./src/styles/componentes.css',
				'./src/styles/hyoka.css',
			],
			// Enlace «¿Has visto un error?» en lugar de «Editar página» (D-042), y pie de página con
			// la autoría y las licencias (D-041).
			components: {
				EditLink: './src/components/ErrataLink.astro',
				Footer: './src/components/Footer.astro',
				// Tema claro por defecto en la primera visita (autor, 2026-12-26).
				ThemeProvider: './src/components/ThemeProvider.astro',
			},
		}),
	],
});

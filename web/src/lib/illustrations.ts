// Ilustraciones de las fichas (2g, D-013): un SVG por ficha en src/illustrations/<id>.svg, con el id
// de metrics/<id>.yaml. Solo llevan clases; los colores salen de .e4a-ill (componentes.css) y del
// color de la familia. La tarjeta resumen muestra la ilustración si existe.
const files = import.meta.glob<string>('../illustrations/*.svg', {
	query: '?raw',
	import: 'default',
	eager: true,
});

export const ILLUSTRATIONS: Record<string, string> = Object.fromEntries(
	Object.entries(files).map(([path, svg]) => [path.split('/').pop()!.replace(/\.svg$/, ''), svg]),
);

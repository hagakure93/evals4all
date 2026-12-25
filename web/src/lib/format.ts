// Formato de cifras para las piezas interactivas (en el navegador no se carga results.ts,
// que arrastraría todos los resultados de los laboratorios).
export const num = (value: number, digits = 2, lang = 'es') =>
	new Intl.NumberFormat(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
export const pct = (value: number, digits = 0, lang = 'es') =>
	new Intl.NumberFormat(lang, { style: 'percent', minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
export const int = (value: number, lang = 'es') => new Intl.NumberFormat(lang, { useGrouping: 'always' } as Intl.NumberFormatOptions).format(value);

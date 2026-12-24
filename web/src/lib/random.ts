// Azar con semilla para los dibujos de las animaciones: la misma semilla da siempre el mismo
// dibujo, así que la web compila igual cada vez y el texto puede contar lo que se ve.

/** Generador mulberry32: devuelve una función que da números entre 0 y 1. */
export function seeded(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/**
 * Busca la primera semilla con la que `make` da un dibujo que cumple `ok`. Si no hay ninguna,
 * la web no compila: mejor eso que un dibujo que no cuadra con su texto.
 */
export function firstSeed<T>(make: (random: () => number) => T, ok: (value: T) => boolean, tries = 20000): T {
	for (let seed = 1; seed <= tries; seed++) {
		const value = make(seeded(seed));
		if (ok(value)) return value;
	}
	throw new Error(`Ninguna semilla entre 1 y ${tries} da un dibujo válido`);
}

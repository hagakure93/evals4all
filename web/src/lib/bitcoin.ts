// Donaciones en bitcoin (D-050). Solo se aceptan direcciones nativas SegWit (bc1…), y se comprueba
// su suma de control (BIP-173 para la versión 0, BIP-350 para Taproot y siguientes) antes de
// publicarlas: una errata en la dirección no compila. El QR se dibuja aquí, al construir la web,
// a partir del mismo texto; nunca se pide a un servicio externo.
import qrcode from 'qrcode-generator';

const CHARSET = 'qpzry9x8gf2tvdw0s3jn54khce6mua7l';
const GEN = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];

function polymod(values: number[]): number {
	let chk = 1;
	for (const v of values) {
		const top = chk >>> 25;
		chk = ((chk & 0x1ffffff) << 5) ^ v;
		for (let i = 0; i < 5; i++) if ((top >>> i) & 1) chk ^= GEN[i];
	}
	return chk >>> 0;
}
const expandHrp = (hrp: string) => [...[...hrp].map((c) => c.charCodeAt(0) >> 5), 0, ...[...hrp].map((c) => c.charCodeAt(0) & 31)];

function convertBits(data: number[], from: number, to: number): number[] | null {
	let acc = 0;
	let bits = 0;
	const out: number[] = [];
	const maxv = (1 << to) - 1;
	for (const value of data) {
		acc = (acc << from) | value;
		bits += from;
		while (bits >= to) {
			bits -= to;
			out.push((acc >> bits) & maxv);
		}
	}
	if (bits >= from || (acc << (to - bits)) & maxv) return null;
	return out;
}

/** El motivo por el que no vale una dirección, o null si es una dirección bc1 válida. */
export function bitcoinAddressError(address: string): string | null {
	if (address !== address.toLowerCase()) return 'tiene que ir en minúsculas';
	if (!address.startsWith('bc1')) return 'tiene que ser una dirección nativa SegWit (bc1…)';
	if (address.length < 14 || address.length > 90) return 'longitud imposible';
	const data = [...address.slice(3)].map((c) => CHARSET.indexOf(c));
	if (data.some((d) => d < 0)) return 'tiene caracteres que no existen en bech32';
	if (data.length < 7) return 'demasiado corta';
	const version = data[0];
	const constant = version === 0 ? 1 : 0x2bc830a3; // bech32 (v0) o bech32m (v1 en adelante)
	if (polymod([...expandHrp('bc'), ...data]) !== constant) return 'la suma de control no cuadra: hay una errata';
	// Solo SegWit v0 y Taproot (v1): las versiones siguientes existen, pero muchas carteras no envían a ellas.
	if (version > 1) return 'solo se aceptan direcciones bc1q (SegWit) o bc1p (Taproot)';
	const program = convertBits(data.slice(1, -6), 5, 8);
	if (!program || program.length < 2 || program.length > 40) return 'programa de longitud imposible';
	if (version === 0 && program.length !== 20 && program.length !== 32) return 'longitud imposible para la versión 0';
	if (version === 1 && program.length !== 32) return 'longitud imposible para Taproot';
	return null;
}

/** El QR del texto, como un único trazado SVG (módulos oscuros), con margen de 4 módulos. */
export function qrSvg(text: string): { size: number; path: string } {
	const qr = qrcode(0, 'M');
	qr.addData(text, 'Byte');
	qr.make();
	const n = qr.getModuleCount();
	const margin = 4;
	let path = '';
	for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (qr.isDark(r, c)) path += `M${c + margin} ${r + margin}h1v1h-1z`;
	return { size: n + 2 * margin, path };
}

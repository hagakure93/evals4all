// Simulador de intervalos de confianza y tamaño de muestra (familia 12).
// - «intervals»: k aciertos de n con Wald, Wilson y el exacto; y cuántas veces acierta cada método
//   (su cobertura exacta y 100 datasets simulados).
// - «size»: cuántos casos hacen falta para un margen de error.
import { useMemo, useState } from 'preact/hooks';
import { int, num, pct } from '../../lib/format';
import { coverage, METHODS, type Method, sampleSize, Z95 } from '../../lib/metrics/intervals';
import { seeded } from '../../lib/random';

export interface IntervalPreset {
	label: string;
	k: number;
	n: number;
}

const T = {
	titleIntervals: 'Prueba tú: intervalos de una proporción',
	leadIntervals: 'Elige cuántos casos tienes y cuántos aprueban. Las barras son el intervalo al 95 % de cada método.',
	titleSize: 'Prueba tú: ¿cuántos casos necesito?',
	leadSize: 'Elige el margen de error que quieres y la tasa que esperas. Si no tienes ni idea, deja el 50 %: es el caso que pide más casos.',
	presets: 'Ejemplos',
	n: 'Casos',
	k: 'Aprueban',
	methods: { wald: 'Wald', wilson: 'Wilson', exact: 'Exacto' } as Record<Method, string>,
	coverageTitle: '¿Acierta el 95 % de las veces?',
	coverageLead: 'Fija una tasa real y saca 100 datasets de ese tamaño. Cada línea es el intervalo de uno; en rojo, los que no contienen la tasa real.',
	truth: 'Tasa real',
	method: 'Método',
	again: 'Otros 100 datasets',
	hits: 'contienen la tasa real',
	exactCoverage: 'Cobertura exacta del método, sin simular',
	margin: 'Margen de error (±)',
	expected: 'Tasa que esperas',
	need: 'Casos necesarios',
	withN: 'Con 30 casos, el margen sería de',
	points: 'puntos',
};

const TICKS = [0, 0.25, 0.5, 0.75, 1];
const at = (p: number) => `${(p * 100).toFixed(2)}%`;

// Eje en HTML (no SVG): así el texto conserva su tamaño en el móvil.
function Axis() {
	return (
		<div class="e4a-ci__row e4a-ci__row--axis" aria-hidden="true">
			<span />
			<span class="e4a-ci__track">
				{TICKS.map((t) => (
					<span class="e4a-ci__tick" style={{ left: at(t) }} key={t}>
						{pct(t)}
					</span>
				))}
			</span>
			<span />
		</div>
	);
}

function binomial(random: () => number, n: number, p: number): number {
	let k = 0;
	for (let i = 0; i < n; i++) if (random() < p) k++;
	return k;
}

function Intervals({ presets }: { presets: IntervalPreset[] }) {
	const [n, setN] = useState(presets[0].n);
	const [k, setK] = useState(presets[0].k);
	const [truth, setTruth] = useState(0.9);
	const [method, setMethod] = useState<Method>('wald');
	const [seed, setSeed] = useState(1);
	const kk = Math.min(k, n);
	const p = kk / n;
	const rows = (Object.keys(METHODS) as Method[]).map((m) => ({ m, ...METHODS[m](kk, n) }));

	const sims = useMemo(() => {
		const random = seeded(seed);
		return Array.from({ length: 100 }, () => {
			const r = METHODS[method](binomial(random, n, truth), n);
			return { ...r, hit: r.low - 1e-12 <= truth && truth <= r.high + 1e-12 };
		});
	}, [seed, method, n, truth]);
	const cov = useMemo(() => coverage(method, n, truth), [method, n, truth]);
	const hits = sims.filter((s) => s.hit).length;

	return (
		<>
			<div class="e4a-play__row" role="group" aria-label={T.presets}>
				<span class="e4a-play__label">{T.presets}</span>
				{presets.map((pr) => (
					<button
						type="button"
						class="e4a-play__btn"
						aria-pressed={pr.n === n && pr.k === kk}
						onClick={() => {
							setN(pr.n);
							setK(pr.k);
						}}
						key={pr.label}
					>
						{pr.label}
					</button>
				))}
			</div>
			<div class="e4a-play__controls">
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.n}: <strong>{int(n)}</strong>
					</span>
					<input
						type="range"
						min={5}
						max={1000}
						value={n}
						onInput={(e) => {
							const next = Number((e.target as HTMLInputElement).value);
							setK(Math.round((kk / n) * next));
							setN(next);
						}}
					/>
				</label>
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.k}: <strong>{int(kk)}</strong> ({pct(p)})
					</span>
					<input type="range" min={0} max={n} value={kk} onInput={(e) => setK(Number((e.target as HTMLInputElement).value))} />
				</label>
			</div>
			<div class="e4a-ci" role="img" aria-label={rows.map((r) => `${T.methods[r.m]}: de ${pct(r.low)} a ${pct(r.high)}`).join('; ')}>
				{rows.map((r) => (
					<div class="e4a-ci__row" key={r.m}>
						<span class="e4a-ci__name">{T.methods[r.m]}</span>
						<span class="e4a-ci__track">
							<span class="e4a-ci__bar" style={{ left: at(r.low), width: `max(4px, ${at(r.high - r.low)})` }} />
							<span class="e4a-ci__dot" style={{ left: at(p) }} />
						</span>
						<span class="e4a-ci__value">
							{pct(r.low)}–{pct(r.high)}
						</span>
					</div>
				))}
				<Axis />
			</div>

			<p class="e4a-play__subtitle">{T.coverageTitle}</p>
			<p class="e4a-play__lead">{T.coverageLead}</p>
			<div class="e4a-play__controls">
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.truth}: <strong>{pct(truth)}</strong>
					</span>
					<input type="range" min={50} max={99} value={Math.round(truth * 100)} onInput={(e) => setTruth(Number((e.target as HTMLInputElement).value) / 100)} />
				</label>
				<div class="e4a-play__control" role="group" aria-label={T.method}>
					<span class="e4a-play__label">{T.method}</span>
					<span class="e4a-play__row e4a-play__row--tight">
						{(Object.keys(METHODS) as Method[]).map((m) => (
							<button type="button" class="e4a-play__btn" aria-pressed={m === method} onClick={() => setMethod(m)} key={m}>
								{T.methods[m]}
							</button>
						))}
					</span>
				</div>
			</div>
			<div class="e4a-ci" role="img" aria-label={`${hits} de 100 ${T.hits}`}>
				<div class="e4a-ci__row">
					<span class="e4a-ci__name">100 datasets</span>
					<span class="e4a-ci__track e4a-ci__track--sims">
						<svg viewBox="0 0 100 200" preserveAspectRatio="none" aria-hidden="true">
							{sims.map((sim, i) => (
								<line class={`e4a-ci__sim${sim.hit ? '' : ' e4a-ci__sim--miss'}`} key={i} x1={sim.low * 100} x2={Math.max(sim.high * 100, sim.low * 100 + 0.4)} y1={1 + i * 2} y2={1 + i * 2} vector-effect="non-scaling-stroke" />
							))}
						</svg>
						<span class="e4a-ci__truth" style={{ left: at(truth) }} />
					</span>
					<span />
				</div>
				<Axis />
			</div>
			<div class="e4a-play__row">
				<button type="button" class="e4a-play__btn" onClick={() => setSeed(seed + 1)}>
					{T.again}
				</button>
			</div>
			<div class="e4a-play__stats" aria-live="polite">
				<div class="e4a-play__stat e4a-play__stat--focus">
					<span class="e4a-play__stat-name">{T.methods[method]}</span>
					<span class="e4a-play__stat-value">{hits} / 100</span>
					<span class="e4a-play__stat-formula">{T.hits}</span>
				</div>
				<div class="e4a-play__stat">
					<span class="e4a-play__stat-name">{T.exactCoverage}</span>
					<span class="e4a-play__stat-value">{pct(cov, 1)}</span>
					<span class="e4a-play__stat-formula">
						n = {int(n)}, tasa real {pct(truth)}
					</span>
				</div>
			</div>
		</>
	);
}

function Size({ baseN }: { baseN: number }) {
	const [margin, setMargin] = useState(5);
	const [expected, setExpected] = useState(50);
	const need = sampleSize(margin / 100, expected / 100);
	const current = Z95 * Math.sqrt(((expected / 100) * (1 - expected / 100)) / baseN);
	return (
		<>
			<div class="e4a-play__controls">
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.margin}: <strong>{margin} {T.points}</strong>
					</span>
					<input type="range" min={1} max={15} value={margin} onInput={(e) => setMargin(Number((e.target as HTMLInputElement).value))} />
				</label>
				<label class="e4a-play__control">
					<span class="e4a-play__label">
						{T.expected}: <strong>{expected} %</strong>
					</span>
					<input type="range" min={50} max={99} value={expected} onInput={(e) => setExpected(Number((e.target as HTMLInputElement).value))} />
				</label>
			</div>
			<div class="e4a-play__stats" aria-live="polite">
				<div class="e4a-play__stat e4a-play__stat--focus">
					<span class="e4a-play__stat-name">{T.need}</span>
					<span class="e4a-play__stat-value">{int(need)}</span>
					<span class="e4a-play__stat-formula">
						1,96² · {num(expected / 100)} · {num(1 - expected / 100)} / {num(margin / 100)}²
					</span>
				</div>
				<div class="e4a-play__stat">
					<span class="e4a-play__stat-name">{T.withN}</span>
					<span class="e4a-play__stat-value">±{num(current * 100, 1)}</span>
					<span class="e4a-play__stat-formula">{T.points}</span>
				</div>
			</div>
		</>
	);
}

export default function IntervalsWidget({ mode, presets, baseN }: { mode: 'intervals' | 'size'; presets: IntervalPreset[]; baseN: number }) {
	const title = mode === 'intervals' ? T.titleIntervals : T.titleSize;
	return (
		<section class="e4a-play not-content" aria-label={title}>
			<p class="e4a-play__title">{title}</p>
			<p class="e4a-play__lead">{mode === 'intervals' ? T.leadIntervals : T.leadSize}</p>
			{mode === 'intervals' ? <Intervals presets={presets} /> : <Size baseN={baseN} />}
		</section>
	);
}

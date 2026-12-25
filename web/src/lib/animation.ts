// Animaciones de las fichas (D-016): SVG dibujado en Astro y movido con GSAP en el navegador.
//
// Cada animación es un componente que pinta su SVG dentro de <AnimationFrame> y registra aquí
// cómo construir su línea de tiempo:
//
//   registerAnimation('confusion-matrix', (root, gsap) => {
//     const tl = gsap.timeline();
//     tl.addLabel('paso-1'); …            // una etiqueta al empezar cada paso
//     return tl;
//   });
//
// Reglas:
// - El SVG se dibuja en su estado final y la línea de tiempo usa gsap.from(): sin JavaScript se
//   ve el dibujo completo.
// - GSAP se carga solo cuando la animación entra en pantalla (carga diferida).
// - Con movimiento reducido no se anima: se muestra el final y los botones saltan de paso.
// - Cada paso tiene un texto, que se lee en voz alta con los lectores de pantalla.
// - Los saltos de paso no silencian los onUpdate: las animaciones que redibujan en cada
//   fotograma (contadores, el punto de una curva) quedan bien también al saltar.
import type { gsap as GsapType } from 'gsap';

type Timeline = ReturnType<typeof GsapType.timeline>;
export type BuildTimeline = (root: HTMLElement, gsap: typeof GsapType) => Timeline;

const builders = new Map<string, BuildTimeline>();
let gsapPromise: Promise<typeof GsapType> | undefined;

const loadGsap = () => (gsapPromise ??= import('gsap').then((module) => module.gsap));

export function registerAnimation(id: string, build: BuildTimeline): void {
	builders.set(id, build);
	for (const root of document.querySelectorAll<HTMLElement>(`[data-e4a-anim="${id}"]`)) {
		watch(root);
	}
}

function watch(root: HTMLElement): void {
	if (root.dataset.e4aReady) return;
	root.dataset.e4aReady = 'waiting';
	const observer = new IntersectionObserver(
		(entries) => {
			if (entries.some((entry) => entry.isIntersecting)) {
				observer.disconnect();
				void start(root);
			}
		},
		{ threshold: 0.35 },
	);
	observer.observe(root);
}

async function start(root: HTMLElement): Promise<void> {
	const gsap = await loadGsap();
	const build = builders.get(root.dataset.e4aAnim!)!;
	const steps: string[] = JSON.parse(root.querySelector('.e4a-anim__steps')!.textContent!);
	const text = root.querySelector<HTMLElement>('.e4a-anim__text')!;
	const count = root.querySelector<HTMLElement>('.e4a-anim__count')!;
	const play = root.querySelector<HTMLButtonElement>('[data-action="play"]')!;
	const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

	const tl = build(root.querySelector<HTMLElement>('.e4a-anim__stage')!, gsap).pause();
	const marks = Object.values(tl.labels).sort((a, b) => a - b);
	if (marks.length !== steps.length) {
		console.warn(`Animación ${root.dataset.e4aAnim}: ${marks.length} etiquetas y ${steps.length} textos`);
	}

	// Un salto de paso es una animación aparte que mueve la línea de tiempo (tweenTo). Antes de
	// cualquier otro botón se detiene, para que no se peleen por la posición.
	let jump: ReturnType<Timeline['tweenTo']> | undefined;
	const stopJump = () => {
		jump?.kill();
		jump = undefined;
	};
	const playing = () => tl.isActive() || Boolean(jump?.isActive());

	let shown = -1;
	const last = marks.length - 1;
	const stepAt = (time: number) => Math.max(0, marks.filter((mark) => mark <= time + 1e-3).length - 1);
	// Final de un paso: justo antes de que empiece el siguiente.
	const endOf = (index: number) => (index >= last ? tl.duration() : marks[index + 1] - 0.01);
	const render = () => {
		const step = Math.min(stepAt(tl.time()), steps.length - 1);
		if (step !== shown) {
			shown = step;
			text.textContent = steps[step];
			count.textContent = `${step + 1}/${steps.length}`;
		}
		const state = playing() ? 'pause' : tl.progress() >= 1 ? 'replay' : 'play';
		play.dataset.state = state;
		const labels = { play: play.dataset.labelPlay, pause: play.dataset.labelPause, replay: play.dataset.labelReplay };
		play.setAttribute('aria-label', labels[state] ?? '');
	};
	tl.eventCallback('onUpdate', render);
	tl.eventCallback('onComplete', render);

	// Con movimiento reducido, ir a un paso es mostrar cómo queda; si no, reproducirlo entero.
	const goTo = (wanted: number) => {
		stopJump();
		const index = Math.max(0, Math.min(wanted, last));
		tl.pause();
		if (reduced) {
			tl.seek(endOf(index), false);
		} else {
			tl.seek(marks[index], false);
			jump = tl.tweenTo(endOf(index), { onComplete: render });
		}
		render();
	};

	root.querySelector('[data-action="restart"]')!.addEventListener('click', () => {
		stopJump();
		if (reduced) goTo(0);
		else tl.restart();
		render();
	});
	root.querySelector('[data-action="back"]')!.addEventListener('click', () => {
		const current = stepAt(tl.time());
		const nearStart = tl.time() - marks[current] < 0.3;
		goTo(reduced || nearStart ? current - 1 : current);
	});
	root.querySelector('[data-action="forward"]')!.addEventListener('click', () => {
		goTo(stepAt(tl.time()) + 1);
	});
	play.addEventListener('click', () => {
		const wasPlaying = playing();
		stopJump();
		if (wasPlaying) tl.pause();
		else if (tl.progress() >= 1) tl.restart();
		else tl.play();
		render();
	});

	(root as HTMLElement & { e4aTimeline?: Timeline }).e4aTimeline = tl; // para pruebas
	root.dataset.e4aReady = 'ready';
	if (reduced) {
		tl.progress(1, false);
	} else {
		tl.play(0);
	}
	render();
}

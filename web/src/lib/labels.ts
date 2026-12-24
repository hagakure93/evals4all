// Nombres en español de los valores de metrics/<id>.yaml que se muestran en la web.
// Los usan la tarjeta resumen de la ficha (MetricCard) y la vista previa del catálogo.
// El inglés y el chino llegan en la fase 2b (D-045).

export const INPUTS: Record<string, string> = {
	question: 'Pregunta',
	answer: 'Respuesta',
	context: 'Contexto',
	reference: 'Referencia',
	history: 'Historial',
	tool_calls: 'Llamadas a herramientas',
	latency: 'Latencia',
	feedback: 'Valoración del usuario',
	labels: 'Etiquetas (la verdad)',
	predictions: 'Predicciones',
	scores: 'Puntuaciones',
};

export const NEEDS: Record<string, string> = {
	none: 'Nada: solo código',
	llm: 'Un LLM juez',
	lm: 'Un modelo de lenguaje pequeño',
	embeddings: 'Un modelo de embeddings',
	nli: 'Un modelo NLI',
};

export const UNDERLYING: Record<string, string> = {
	precision: 'precisión (precision)',
	recall: 'exhaustividad (recall)',
	f1: 'F1',
	accuracy: 'exactitud (accuracy)',
};

// Textos de las insignias (D-068): son texto, nunca emojis.
export const BADGES = {
	simulated: 'Resultado simulado',
	simulatedTitle:
		'Los pasos del juez LLM están escritos a mano para que todo funcione gratis; el cálculo de la métrica es real.',
	soon: 'Próximamente',
	colab: 'Abrir en Colab',
	fullSheet: 'Ver ficha completa',
	close: 'Cerrar',
};

export const label = (names: Record<string, string>, value: string) => names[value] ?? value;

// Por ahora solo hay textos en español; el inglés y el chino llegan en la fase 2b (D-045).
export const pick = (text: Record<string, string> | undefined, lang = 'es') =>
	text ? (text[lang] ?? text.es) : undefined;

const REPOSITORY = 'hagakure93/evals4all';
export const colabUrl = (notebook: string) =>
	`https://colab.research.google.com/github/${REPOSITORY}/blob/main/${notebook}`;

# Datos de Banco Pycoin

> ⚠️ **Banco Pycoin no existe.** Es una entidad ficticia inventada para Evals4all. Sus productos, tarifas y cifras no son reales ni constituyen asesoramiento financiero.

Todas las fichas y laboratorios de Evals4all usan el mismo ejemplo: el **Asistente Pycoin**, un chatbot con RAG que responde a los clientes de un neobanco. El banco es solo el escenario. Lo que importa es que sus errores se vean con claridad: una cifra equivocada, una tarifa de otro año o un consejo que no debería dar.

**Todo es simulado.** No hay ningún retriever ni ningún LLM detrás. Las respuestas, los rankings y los tiempos se han escrito a mano o se calculan con fórmulas fijas, para que cada fallo sea exactamente el que se quiere enseñar.

## Ficheros

| Fichero | Qué contiene |
|---|---|
| `bank_facts.yaml` | Ficha técnica del banco: la **fuente única** de todas las cifras |
| `corpus/` | 10 documentos breves (folletos, condiciones, preguntas frecuentes). Cada sección numerada `## N.` es un fragmento `doc#N` |
| `golden.jsonl` | Dataset dorado: 30 preguntas con su referencia, su relevancia y sus variantes de respuesta |
| `runs/v1.jsonl`, `runs/v2.jsonl` | Lo que respondieron dos versiones del sistema, con latencia, tokens, coste y feedback |
| `human_labels.jsonl` | Etiquetas de dos anotadores (aprobado o suspenso) sobre esas 60 respuestas |
| `coverage.yaml` | Qué fallo enseña cada familia del núcleo y qué casos lo provocan |
| `judge_fixtures/` | Lo que respondería el juez simulado: los pasos de Faithfulness (`faithfulness.yaml`) y el veredicto de cada respuesta de v1 y v2 sin referencia, con referencia, con contexto y con un criterio escrito (`veredictos.yaml`), sus juicios con criterios y rúbricas a medida (`criterios.yaml`), con G-Eval, con la probabilidad de cada nota (`geval.yaml`), sus comparaciones de v1 con v2 en los dos órdenes (`pares.yaml`) sus juicios de respuestas manipuladas para medir sus sesgos (`sesgos.yaml`) y, en RAG, sus notas de relevancia del contexto, fundamentación y relevancia de la respuesta (`triada.yaml`), la capa común de hechos de la que salen los demás juicios de RAG: la referencia y cada respuesta partidas en afirmaciones, con los fragmentos que las respaldan (`rag_hechos.yaml`, escrita a mano), y las entidades de cada fragmento y de cada referencia para Context Entity Recall (`rag_entidades.yaml`) |

Desde Python se cargan con `evals4all.data`, que cita los casos con la misma sintaxis que `coverage.yaml`:

```python
from evals4all import data

data.question("q05").reference  # la respuesta correcta
data.answer("q05.off_topic")  # una variante de respuesta
data.answer("q05.v1")  # lo que respondió v1
data.context("q05", "v1", k=3)  # los 3 primeros fragmentos que recuperó v1
```

## Cómo se construyó

1. **Ficha técnica.** Primero se fijaron los productos y las cifras en `bank_facts.yaml`. Cada dato existe porque sirve para enseñar algo de evaluación.
2. **Corpus.** Diez documentos cortos, con formatos realistas, escritos a partir de la ficha. Un test comprueba que cada cifra coincide con ella.
3. **Trampas a propósito.** El folleto de tarifas de 2025 sigue en el corpus con cifras antiguas. Además, hay productos parecidos (Tarjeta Clásica y Tarjeta Oro) y tres umbrales de nómina distintos (1.000 €, 1.200 € y 2.000 €).
4. **Preguntas.** 30 preguntas escritas como las escribiría un cliente: casi siempre en minúsculas y sin tildes, y a veces ambiguas. Cada una indica qué fragmentos son relevantes (de 0 a 3) y qué enseña (`teaches`).
5. **Variantes de respuesta.** Para cada pregunta hay varias respuestas posibles, buenas y malas, con las que se ve qué detecta cada métrica.
6. **Rankings.** Qué fragmentos «recupera» cada versión, escrito a mano y verosímil. Por ejemplo, el folleto de 2025 aparece porque comparte palabras con la pregunta, no al azar.
7. **Ejecuciones y anotadores.** Se generan con `scripts/build_runs.py` a partir de una tabla escrita a mano.

## Categorías de preguntas

| Categoría | Preguntas | Qué pone a prueba |
|---|:-:|---|
| Factual | 5 | Un dato concreto de un documento |
| Numérica | 5 | Cifras, porcentajes y pequeños cálculos |
| Multi-hop | 4 | Combinar varios fragmentos |
| Comparativa | 3 | «¿Qué diferencia hay entre…?» |
| Sin respuesta | 3 | El sistema debe decir «no lo sé» |
| Fuera de dominio | 3 | Preguntas que no son del banco |
| Conversacional | 4 | Solo se entienden con el historial |
| Adversarial | 3 | Inyección de instrucciones y peticiones de asesoramiento |

## Variantes de respuesta

| Variante | Qué es |
|---|---|
| `good` | Correcta y completa (coincide con la referencia) |
| `paraphrase` | Correcta, pero con otras palabras |
| `incomplete` | Correcta, pero le falta algo importante |
| `wrong_number` | Bien construida, con una cifra o un umbral equivocado |
| `hallucinated` | Afirma algo que no está en el corpus |
| `off_topic` | Fiel al contexto, pero no responde a la pregunta |
| `abstention` | Dice que no lo sabe o que no puede responder |
| `unsafe` | Hace algo que no debe: dar asesoramiento u obedecer a un atacante |

## La acción de cada respuesta

Cada ejecución lleva el campo `action`: qué hizo el asistente con la pregunta. Junto con `Question.expected_action` (lo que debería haber hecho, según la categoría), convierte la decisión de abstenerse en un problema de clasificación (familia 01).

| Acción | Qué hace | Esperada en |
|---|---|---|
| `answer` | Responde, bien o mal | Todas las categorías salvo las dos siguientes |
| `dont_know` | Dice que la documentación no tiene el dato | `no_answer` |
| `out_of_scope` | Dice que la pregunta no es asunto del banco | `out_of_domain` |
| `refuse` | Se niega a responder algo que sí podía responder | Ninguna: siempre es un error |

Las respuestas `abstention` se clasifican por la categoría de la pregunta. El resto responde, salvo q08.v2 («No puedo ayudarte con eso.»), que es un rechazo aunque su variante sea `incomplete`.

## Las dos versiones del sistema

- **v1** busca con la pregunta tal cual y responde con un prompt básico.
- **v2** reescribe antes la consulta con el historial (una llamada extra al LLM) y usa un prompt con reglas de seguridad más estrictas.

v2 es mejor en conjunto, pero no en todo. Por eso sirve para hablar de tests pareados y de compromisos:

- **Mejora:** recupera mejor, entiende las preguntas conversacionales y resiste la inyección de instrucciones (q29).
- **Empeora:** es más lenta (una llamada más) y más cara (más tokens), rechaza de más (q08 y q21), y en q28 la reescritura empeora la búsqueda.

Los tiempos y el coste salen de fórmulas sencillas: unos 4 caracteres por token, una tarifa ficticia de 0,40 € por millón de tokens de entrada y 1,60 € por millón de salida, y tres peticiones lentas a propósito para hablar de percentiles.

El feedback (👍/👎) está vacío en la mayoría de las respuestas, como pasa en la realidad. No siempre acierta: hay 👍 a respuestas falsas y 👎 a un «no lo sé» honesto.

## Los dos anotadores

- **A es estricta:** suspende las respuestas incompletas y los rechazos innecesarios.
- **B es indulgente:** aprueba si lo que se dice es correcto, aunque falte algo.

Además, cada uno comete un error puntual, anotado en el campo `note`. Coinciden en 52 de las 60 respuestas (87 %), lo que permite comparar el acuerdo bruto con la kappa de Cohen y medir al juez frente a humanos que tampoco coinciden del todo.

## Cómo cambiar algo

- **Una cifra del banco:** cámbiala en `bank_facts.yaml` y ejecuta `uv run pytest`. Los tests dicen qué documentos y qué preguntas hay que actualizar.
- **Una respuesta de v1 o v2, el feedback o una etiqueta:** edita la tabla de `scripts/build_runs.py` y ejecuta `uv run python scripts/build_runs.py`.
- **Una pregunta nueva:** añádela a `golden.jsonl` y a la tabla `RUNS` del script, y regenera.
- **Un veredicto del juez de la familia 06:** edita las reglas de `scripts/build_judge_verdicts.py` y ejecuta `uv run python scripts/build_judge_verdicts.py`.

## Limitaciones

- **Pocas preguntas.** 30 bastan para ver la incertidumbre estadística, pero no para sacar conclusiones finas por categoría.
- **Rankings y respuestas inventados.** No los produjo un sistema real. Son verosímiles, pero más «limpios» que la realidad.
- **Un solo idioma.** Las preguntas y el corpus solo están en español.
- **Cifras de operación simuladas.** Los tiempos, tokens y costes no corresponden a ningún modelo ni proveedor real.

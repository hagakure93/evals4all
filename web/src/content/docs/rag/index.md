---
title: "Métricas RAG"
description: Medir por separado lo que se recupera y lo que se escribe, para saber qué pieza de un RAG falla.
sidebar:
  label: Presentación
  order: 0
---

Un sistema RAG tiene dos piezas: un **buscador** que trae fragmentos de la documentación y un **LLM** que escribe la respuesta con ellos. Cuando la respuesta sale mal, la primera pregunta es cuál de las dos ha fallado: si el buscador no trajo lo que hacía falta, cambiar el prompt no arregla nada. Las métricas de esta familia miden cada pieza por separado: unas miran los fragmentos recuperados, otras la respuesta frente a esos fragmentos y otras la respuesta frente a la respuesta esperada.

## El hilo de la familia

Todas las fichas parten de las mismas 60 respuestas de Banco Pycoin (30 preguntas, versiones v1 y v2), con sus fragmentos recuperados, su respuesta esperada y las etiquetas de la anotadora humana A.

Casi todas estas métricas usan un LLM como juez: para partir una respuesta en afirmaciones, decidir si un fragmento sirve o si el contexto respalda una frase. En el curso, ese juez es **simulado**: sus juicios salen de una capa de hechos escrita a mano, la misma para todas las fichas, para que los laboratorios funcionen sin clave ni LLM de pago y den siempre el mismo resultado. Ragas y DeepEval construyen los prompts y calculan las métricas de verdad, y cada laboratorio comprueba que el cálculo desde cero da lo mismo.

La conclusión se repite en todas:

- **Aciertan** cuando se usan para localizar el fallo: cada tipo de error (una cifra de un folleto caducado, un fragmento que falta, un dato inventado) enciende una combinación distinta.
- **Engañan** cuando se toman como nota de calidad. Una respuesta puede ser fiel a un fragmento equivocado, contestar a la pregunta y estar mal. Y el mismo nombre no garantiza la misma cuenta: Ragas y DeepEval no hacen la misma pregunta en Faithfulness ni en Answer Relevancy.

## En orden

1. [La tríada RAG](/rag/rag-triad/): tres preguntas sin respuesta esperada (relevancia del contexto, fundamentación y relevancia de la respuesta) que ya separan buscador y LLM.

**El buscador**

2. [Context Precision](/rag/context-precision/): si los fragmentos que sirven salen arriba, con y sin respuesta esperada.
3. [Context Recall](/rag/context-recall/): si el contexto trae todo lo que hace falta para responder.
4. [Context Entity Recall](/rag/context-entity-recall/): lo mismo, contando nombres y cifras.

**La respuesta frente al contexto**

5. [Faithfulness y Response Groundedness](/rag/faithfulness/): si el contexto respalda lo que dice la respuesta, y en qué se diferencian Ragas y DeepEval.
6. [Answer Relevancy](/rag/answer-relevancy/): si la respuesta contesta a lo que se preguntó.
7. [Noise Sensitivity](/rag/noise-sensitivity/): si la respuesta repite un error que viene de un fragmento.

**La respuesta frente a la respuesta esperada**

8. [Factual Correctness](/rag/factual-correctness/): precision, recall o F1 de afirmaciones frente a la referencia.
9. [Answer Correctness](/rag/answer-correctness/): la misma F1, mezclada con el parecido entre los dos textos.

**Todo junto**

10. [Leer las métricas juntas](/rag/reading-metrics/): la firma de cada fallo y un árbol de cuatro preguntas para decidir si el fallo está en el buscador o en el LLM.

Cada ficha tiene su laboratorio en Colab, con el código desde cero y la comparación con Ragas o DeepEval.

## Lo que no puede hacer

Estas métricas acotan el fallo, pero no dan la causa: un fallo puede tener dos piezas rotas a la vez, o depender de por qué el LLM eligió un fragmento. Para eso hay que leer los casos, como en el [análisis de errores](/fundamentals/error-analysis/). Las que no necesitan respuesta esperada sirven en producción, pero castigan las abstenciones correctas y no ven las respuestas fieles a un fragmento equivocado. Y todas las que usan un juez arrastran sus errores: antes de fiarse de ellas, hay que [evaluar al evaluador](/llm-as-a-judge/judge-evaluation/). Lo que se puede comprobar con código, como una cifra del folleto vigente, es más barato y más estable comprobarlo con las reglas de la [familia 05](/deterministic/).

---
title: "LLM-as-a-judge"
description: Un LLM que evalúa las respuestas de otro, y cómo saber si se puede confiar en él.
sidebar:
  label: Presentación
  order: 0
---

Hay cosas que ninguna regla escrita a mano puede comprobar: si una respuesta está completa, si omite una condición que cambia lo que paga el cliente, si una paráfrasis dice lo mismo que la respuesta esperada. Para eso se usa un **LLM como juez**: se le da la pregunta, la respuesta y un criterio, y dice si aprueba, pone una nota o elige la mejor de dos respuestas. Es rápido y barato comparado con una persona, pero es un modelo más: se equivoca, y lo hace de formas que hay que conocer.

## El hilo de la familia

Todas las fichas parten de las mismas 60 respuestas de Banco Pycoin (30 preguntas, versiones v1 y v2) y de las etiquetas de dos anotadoras humanas, A y B. Cada juez se compara con ellas, como un clasificador más.

Los jueces de esta familia son **simulados**: sus veredictos los ha escrito el curso a mano, con los errores típicos de un juez real, para que los laboratorios funcionen sin clave ni LLM de pago y den siempre el mismo resultado. Ragas y DeepEval construyen los prompts y calculan las métricas de verdad.

La conclusión se repite en todas:

- **Acierta** cuando ve la respuesta esperada y tiene el criterio escrito: con referencia y un criterio claro, coincide con las personas tanto como ellas entre sí.
- **Engaña** cuando le falta información (sin referencia aprueba cifras inventadas que suenan bien), cuando el criterio queda en el aire y cuando algo que no debería contar le influye: el orden, la longitud, una cita, un tono seguro.

## En orden

1. [Modalidades de juez](/llm-as-a-judge/judge-modalities/): qué ve el juez (solo la respuesta, la respuesta esperada o los fragmentos recuperados) y cómo cambia lo que caza.
2. [Diseñar un buen juez](/llm-as-a-judge/judge-design/): el ciclo de mirar los desacuerdos, escribir el criterio y medir con preguntas que no se usaron para ajustarlo.
3. [Criterios y rúbricas a medida](/llm-as-a-judge/custom-criteria/): criterios propios con valores fijos y rúbricas de 1 a 5 escritas para el negocio.
4. [G-Eval](/llm-as-a-judge/g-eval/): del criterio a los pasos, y una nota ponderada por la duda del juez.
5. [Comparación por pares y Elo](/llm-as-a-judge/pairwise-elo/): elegir la mejor de dos respuestas, en los dos órdenes, y ordenar muchos sistemas con Bradley–Terry.
6. [Los siete sesgos del juez](/llm-as-a-judge/judge-biases/): lo que cambia el veredicto sin cambiar si la respuesta es correcta, y cómo probarlo.
7. [Evaluar al evaluador](/llm-as-a-judge/judge-evaluation/): TPR, TNR, κ y Spearman frente a las personas, y cómo corregir las cifras del juez.

Las cuatro primeras enseñan a construir el juez; las tres últimas, a desconfiar de él con método. Cada ficha tiene su laboratorio en Colab, con el código desde cero y la comparación con Ragas o DeepEval.

## Lo que no puede hacer

Un juez no sustituye a las personas: se mide con ellas. Necesita una muestra etiquetada a mano para saber cuánto se equivoca, y volver a medirlo cada vez que cambia el modelo, el prompt o el sistema que evalúa. Tampoco sustituye a las reglas de la familia 05: lo que se puede comprobar con código (un formato, una cifra del folleto) es más barato y más estable comprobarlo así. Y en un sistema RAG, para saber si el fallo está en lo que se recuperó o en lo que se escribió, hacen falta las métricas de la familia 08, que usan este mismo juez por dentro.

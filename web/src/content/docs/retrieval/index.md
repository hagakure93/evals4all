---
title: "Métricas de recuperación"
description: Medir el buscador de un RAG antes que sus respuestas.
sidebar:
  label: Presentación
  order: 0
---

Un RAG tiene dos piezas: un **buscador**, que elige qué fragmentos de la documentación lee el LLM, y el **LLM**, que redacta la respuesta con ellos. Si el buscador falla, el LLM no puede arreglarlo: responde sin el dato o con el documento equivocado. Estas métricas miden solo el buscador, sin LLM y casi sin coste.

## El hilo de la familia

Cada pregunta del dataset de Banco Pycoin trae una **nota de relevancia** para los fragmentos que importan: 3 si es imprescindible, 2 o 1 si ayuda, 0 si lo parece pero no lo es (como el folleto de tarifas del año pasado). Y trae el **ranking** que devuelve cada versión del buscador:

- **v1** busca con la pregunta tal cual: a veces pone delante el documento desactualizado, o uno que comparte palabras pero habla de otra cosa, y en las preguntas de conversación busca sin el historial.
- **v2** reescribe antes la consulta con el historial. En conjunto ordena mejor, pero no acierta siempre.

Todas las fichas comparan esas dos versiones con las mismas preguntas.

## En orden

1. [Hit Rate, Precision@k y Recall@k](/retrieval/precision-recall-at-k/): si los fragmentos necesarios están entre los k primeros.
2. [MRR](/retrieval/mrr/): a qué altura aparece el primer fragmento que sirve.
3. [MAP](/retrieval/map/): si están arriba todos los que sirven, no solo el primero.
4. [nDCG](/retrieval/ndcg/): si lo más útil está lo más arriba, usando las notas tal cual.

Cada una mira algo que la anterior no ve. Cada ficha tiene su laboratorio en Colab, con el código desde cero y, donde existe, la comparación con Ragas o `scikit-learn`.

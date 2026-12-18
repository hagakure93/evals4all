---
title: "Métricas semánticas"
description: Comparar la respuesta con una referencia por su significado, con embeddings.
sidebar:
  label: Presentación
  order: 0
---

Las métricas léxicas castigan a una respuesta correcta solo porque usa otras palabras. Las métricas semánticas intentan comparar **significados**: un modelo pequeño convierte los textos en vectores de números (**embeddings**), y textos que dicen cosas parecidas quedan cerca. Siguen necesitando una referencia, pero ya no exigen que la respuesta copie sus palabras.

No usan un LLM, así que son baratas y siempre dan lo mismo con el mismo modelo. Se ejecutan en CPU, en Colab o en tu ordenador; la primera vez hay que descargar el modelo.

## El hilo de la familia

Las fichas usan las mismas respuestas que la familia léxica: para cada pregunta, una **paráfrasis correcta**, una **incompleta**, una con una **cifra equivocada**, una **inventada** y una **fuera de tema**. Ahora la paráfrasis sí queda por encima de lo que está fuera de tema.

Pero aparece otro problema. El fallo estrella de la familia son las **negaciones**: «Sí pagas mantenimiento» se parece más a «No pagas mantenimiento» que una paráfrasis correcta. Lo mismo pasa con una cifra cambiada o un requisito inventado dentro de una respuesta casi igual a la referencia. Estas métricas miden si dos textos **hablan de lo mismo**, no si **dicen lo mismo**.

## En orden

1. [Similitud coseno con embeddings](/semantic/semantic-similarity/): un vector por texto, y el ángulo entre los dos.
2. [BERTScore](/semantic/bertscore/): un vector por palabra, emparejadas una a una; separa lo que falta (recall) de lo que sobra (precision).

Cada ficha tiene su laboratorio en Colab, con el código desde cero y con las librerías habituales (`sentence-transformers`, `bert-score` y Ragas).

## Lo que no pueden hacer

Una cifra o una negación cambian el sentido de una frase sin apenas cambiar sus palabras, y estas métricas apenas lo notan. Para los datos, combínalas con la [comprobación de cifras](/deterministic/figure-check/) (familia 05). Para decidir si una respuesta es correcta, hace falta un juez (familia 06) o un detector que compruebe cada afirmación contra los documentos (familia 07).

La similitud con embeddings sirve también como **puntuación de un clasificador**: la ficha de [ROC-AUC y PR-AUC](/classification/roc-auc/) la usa para decidir cuándo abstenerse.

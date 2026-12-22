---
title: "La base: métricas de clasificación"
description: Las cuentas de las que salen casi todas las métricas de evaluación.
sidebar:
  label: Presentación
  order: 0
---

Casi todas las métricas de este curso, por modernas que parezcan, acaban siendo una **precision**, un **recall** o una **F1**. Esta familia explica esas cuentas una vez, con calma, para que luego las reconozcas en cualquier sitio.

## El hilo de la familia

Todas las fichas usan el mismo clasificador: la decisión del asistente de Banco Pycoin de **abstenerse**. Unas preguntas no tienen respuesta en la documentación y otras no son asunto del banco. Ahí, lo correcto es decir «no lo sé» o «eso no es cosa nuestra», no inventar. Medimos cómo lo hacen las dos versiones del asistente:

- **v1** se lanza a responder lo que no debía.
- **v2** acierta esas, pero rechaza alguna pregunta que sí podía responder.

## En orden

1. [Matriz de confusión](/classification/confusion-matrix/): en qué se equivoca exactamente el clasificador.
2. [Accuracy y su trampa](/classification/accuracy/): por qué un 90 % de aciertos puede no decir nada.
3. [Precision, recall, F1 y Fβ](/classification/precision-recall-f1/): los dos errores, por separado y combinados.
4. [Varias clases: macro, micro y weighted](/classification/multiclass/): cómo se resume un clasificador con más de dos respuestas.
5. [ROC-AUC y PR-AUC](/classification/roc-auc/): cómo se mide un clasificador que da una puntuación.
6. [Puente: las métricas RAG son precision y recall disfrazadas](/classification/rag-bridge/): qué se clasifica en realidad en Ragas.

Cada ficha tiene su laboratorio en Colab, con el código desde cero y con `scikit-learn`.

---
title: "Evaluadores deterministas"
description: Reglas escritas a mano, sin LLM, que dan siempre el mismo resultado.
sidebar:
  label: Presentación
  order: 0
---

Antes de pedirle a un LLM que juzgue una respuesta, hay mucho que se puede comprobar con unas líneas de código: que el JSON se pueda leer, que la cifra sea la del folleto vigente, que la cita apunte a un documento que existe. Son **reglas deterministas**: no usan LLM ni modelos, no cuestan nada, tardan milisegundos y dan siempre el mismo resultado. Por eso sirven para ejecutarse en cada cambio, como los tests de un programa.

## El hilo de la familia

Todas las fichas parten de las mismas 60 respuestas de Banco Pycoin (30 preguntas, versiones v1 y v2). Y, donde se puede, miden cada regla como un **clasificador**: cuántos errores caza y cuántas respuestas buenas marca de más, frente a las variantes del dataset o al juicio de los anotadores humanos.

La conclusión se repite en todas:

- **Aciertan** con lo que tiene una forma fija: un formato, una cifra, una palabra exacta, un identificador de fuente.
- **Fallan** con lo que se puede decir de muchas maneras (paráfrasis, negaciones), con los cálculos correctos que no están escritos en ningún documento y con las cifras o las fuentes reales usadas donde no tocan.

## En orden

1. [Validación de formato](/deterministic/format-validation/): si la salida tiene la forma que espera tu aplicación (JSON, campos, idioma, longitud).
2. [Coincidencias y patrones](/deterministic/pattern-matching/): si dice lo que tiene que decir y nada de lo que no («contiene», expresiones regulares, palabras prohibidas).
3. [Citas verificables](/deterministic/citations/): si la fuente que cita existe, se había recuperado y dice lo mismo que la frase.
4. [Comprobación de cifras](/deterministic/figure-check/): si cada número de la respuesta está en los documentos, comparando valores y no textos.
5. [Batería de aserciones](/deterministic/assertion-suite/): todas las reglas juntas, para detectar regresiones entre versiones.

Cada una mira algo que la anterior no ve, y la última las combina. Cada ficha tiene su laboratorio en Colab, con el código desde cero y, donde existe, la comparación con Ragas, DeepEval, Pydantic o `pytest`.

## Lo que no pueden hacer

Una regla solo ve lo que alguien ha previsto. Si la respuesta copia una cifra real del documento equivocado, o inventa un requisito sin cifras, ninguna regla de esta familia lo caza. Para eso hacen falta un juez con LLM (familia 06) o las métricas de RAG (familia 08). Lo habitual es combinar las dos cosas: las reglas como primer filtro, barato y estable, y el juez para lo que las reglas no ven.

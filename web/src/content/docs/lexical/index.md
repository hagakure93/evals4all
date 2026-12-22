---
title: "Métricas léxicas"
description: Comparar la respuesta con una referencia, palabra a palabra o letra a letra.
sidebar:
  label: Presentación
  order: 0
---

Las métricas léxicas comparan el **texto** de la respuesta con el de una **referencia** escrita a mano. No entienden lo que dicen: cuentan palabras, trozos de palabras o letras que coinciden. Son rápidas, gratis y deterministas, y son las primeras que se inventaron para evaluar texto generado, en traducción automática y resumen.

## El hilo de la familia

Todas las fichas usan las mismas respuestas del dataset de Banco Pycoin: para cada pregunta, una respuesta que **copia la referencia**, una **paráfrasis correcta**, una **incompleta**, una con una **cifra equivocada**, una **inventada** y una **fuera de tema**. La pregunta es siempre la misma: ¿la métrica pone la paráfrasis correcta por encima de la respuesta inventada?

Casi nunca lo hace. Esa es la lección de la familia: estas métricas miden **parecido** con la referencia, no **corrección**. Cada ficha enseña dónde, aun así, son la herramienta adecuada.

## En orden

1. [BLEU](/lexical/bleu/): cuántas secuencias de palabras de la respuesta aparecen en la referencia.
2. [Exact Match y F1 de tokens](/lexical/exact-match/): si la respuesta es igual a la referencia, o cuántas palabras comparten.
3. [ROUGE](/lexical/rouge/): cuánto de la referencia aparece en la respuesta.
4. [chrF y METEOR](/lexical/chrf-meteor/): la comparación con letras y con raíces, más tolerante con tildes y plurales.
5. [Distancia de edición, WER y CER](/lexical/edit-distance/): cuántos cambios separan la respuesta de la referencia.
6. [Perplexity](/lexical/perplexity/): lo sorprendido que queda un modelo de lenguaje al leer el texto. No usa referencia y no mide si la respuesta es correcta.

Cada ficha tiene su laboratorio en Colab, con el código desde cero y con las librerías habituales (`sacrebleu`, `rouge-score`, `nltk`, `jiwer` y Ragas).

Para comparar **significados** en lugar de palabras hacen falta las métricas semánticas de la familia siguiente.

---
title: "Fiabilidad estadística"
description: ¿Me puedo fiar de esta cifra? Intervalos, tamaño de muestra, comparar versiones, repetir ejecuciones, experimentos online y etiquetas humanas.
sidebar:
  label: Presentación
  order: 0
---

Todas las familias anteriores dan una cifra: «v2 aprueba el 83 %», «el F1 de tokens es 0,72», «la Precision@5 es 0,6». Esta familia no añade métricas nuevas. Responde a la pregunta que viene después de cualquiera de ellas: **¿me puedo fiar de esta cifra?**

Una evaluación es una muestra: unas preguntas concretas, respondidas una vez, etiquetadas por unas personas concretas. Con otras preguntas, otra ejecución u otras anotadoras, la cifra sería otra. Las fichas de esta familia enseñan a medir cuánto, y a no confundir ese ruido con una mejora.

No usan ningún modelo: todo se calcula en segundos, en Colab o en tu ordenador.

## El hilo de la familia

Todas las fichas giran en torno a la misma pregunta de Banco Pycoin: **¿v2 es mejor que v1?** En las 30 preguntas del golden dataset, v1 aprueba 14 y v2, 25. Parece claro, pero hay muchas formas de engañarse:

- **Con 30 preguntas**, la cifra de cada versión tiene un margen de error de más de diez puntos.
- **Si las dos versiones responden a las mismas preguntas** y se analizan como si fueran grupos distintos, el p-valor sale equivocado.
- **Partiendo por categorías**, ninguna tiene preguntas suficientes para decir nada, y con muchos segmentos alguno saldrá «significativo» por azar.
- **Si se vuelve a ejecutar**, la nota cambia.
- **Con clientes reales**, el feedback apunta en la dirección contraria y mirar el resultado cada día dispara los falsos positivos.
- **Las etiquetas** que se usan como verdad dependen de quién las ponga.

## En orden

1. [Intervalos de confianza](/statistics/confidence-intervals/): cuánto podría cambiar la cifra con otras preguntas parecidas. Wilson, bootstrap y bootstrap por clústeres.
2. [Tamaño de muestra](/statistics/sample-size/): cuántas preguntas hacen falta para un margen dado, para descartar un fallo raro o para ver una mejora.
3. [Tests pareados](/statistics/paired-tests/): comparar dos versiones pregunta a pregunta. McNemar, Wilcoxon, permutación.
4. [Comparaciones múltiples y segmentos](/statistics/multiple-comparisons/): Bonferroni, Holm, Benjamini-Hochberg y la paradoja de Simpson.
5. [No determinismo: repetir ejecuciones](/statistics/nondeterminism/): separar el ruido de las preguntas del de las ejecuciones.
6. [A/B testing online](/statistics/ab-testing/): comparar con clientes reales, por usuario, sin mirar cada día y comprobando el reparto.
7. [Acuerdo entre anotadores](/statistics/inter-annotator-agreement/): cuánto se puede fiar uno de las etiquetas humanas. Cohen, Fleiss y Krippendorff.

Cada ficha tiene su laboratorio en Colab, con el código desde cero y la comprobación con `scipy` o `scikit-learn`. Cuando hace falta algo que no está en los datos del curso (ejecuciones repetidas, tráfico de clientes), el laboratorio lo simula y lo dice.

## Lo que no pueden hacer

La estadística dice cuánto se puede fiar uno de una cifra, no si la cifra mide lo que importa. Un intervalo estrecho sobre un dataset que no se parece al uso real es una respuesta precisa a la pregunta equivocada. Para eso están el [diseño del dataset](/fundamentals/dataset-design/) y el [análisis de errores](/fundamentals/error-analysis/).

Tampoco sustituye a mirar los casos: detrás de cada desacuerdo, de cada pregunta inestable y de cada segmento raro hay respuestas concretas que conviene leer.

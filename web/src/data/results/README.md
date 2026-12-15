# Resultados de los laboratorios

Un JSON por métrica (`<id>.json`) con las cifras que muestran las fichas (D-048).
Los genera cada laboratorio con `evals4all.results.save_results()`. **No se editan a mano.**

```json
{
  "metric": "bleu",
  "notebook": "notebooks/02_lexicas/bleu.ipynb",
  "values": { "q01.paraphrase": 0.1832 }
}
```

En una ficha `.mdx`, la cifra se muestra con el componente `Result`:

```mdx
import Result from '../../components/Result.astro';

BLEU da <Result metric="bleu" key="q01.paraphrase" /> a la paráfrasis.
```

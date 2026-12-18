"""Perplexity: la cuenta a mano y, con el extra «semantic», el modelo de verdad."""

import math

import pytest

from evals4all import data
from evals4all.metrics.perplexity import perplexity_from_log_probs


def test_perplexity_by_hand():
    # Un modelo que duda entre 2 y luego entre 4 opciones: media geométrica, √8
    assert perplexity_from_log_probs([math.log(1 / 2), math.log(1 / 4)]) == pytest.approx(8**0.5)
    # Si acierta siempre con seguridad total, la perplexity es 1
    assert perplexity_from_log_probs([0.0, 0.0]) == 1.0
    with pytest.raises(ValueError):
        perplexity_from_log_probs([])


def test_perplexity_matches_transformers_loss():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from evals4all.metrics.perplexity import _causal_model, perplexity, token_log_probs

    tokenizer, model = _causal_model("qwen_small")
    text = data.question("q15").reference
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        loss = model(ids, labels=ids).loss.item()
    assert perplexity(text) == pytest.approx(math.exp(loss), rel=1e-5)
    # sin contexto, el primer token no se puntúa
    assert len(token_log_probs(text)) == ids.shape[1] - 1

    # con contexto, se puntúan todos los tokens del texto y ninguno del contexto
    scored = token_log_probs(text, context="Pregunta: cuanto pago al mes?\nRespuesta: ")
    assert len(scored) == ids.shape[1]
    assert "".join(token for token, _ in scored) == text

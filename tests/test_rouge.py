"""ROUGE desde cero: casos a mano y comparación con rouge_score (extra «lexical»)."""

import pytest

from evals4all import data
from evals4all.metrics.rouge import lcs_length, rouge_l, rouge_n
from evals4all.metrics.tokenize import tokenize


def test_lcs_length_by_hand():
    assert lcs_length(list("abcbdab"), list("bdcaba")) == 4
    assert lcs_length([], ["a"]) == 0


def test_rouge_n_by_hand():
    # respuesta: desde, la, app (3) · referencia: desde, la, app, en, tarjetas (5)
    r1 = rouge_n("Desde la app.", "Desde la app, en Tarjetas.", 1)
    assert (r1.precision, r1.recall) == (1.0, 0.6)
    assert r1.f1 == pytest.approx(0.75)
    r2 = rouge_n("Desde la app.", "Desde la app, en Tarjetas.", 2)
    assert (r2.precision, r2.recall) == (1.0, 0.5)


def test_rouge_l_sees_order():
    same_words = "edad mayor ser"
    assert rouge_n(same_words, "ser mayor de edad", 1).recall == 0.75
    assert rouge_l(same_words, "ser mayor de edad").recall == 0.25


def test_no_overlap_and_invalid_n():
    assert rouge_n("hola", "adiós").f1 == 0.0
    with pytest.raises(ValueError):
        rouge_n("a", "a", 0)


def test_best_of_several_references():
    assert rouge_l("trece meses", ["30 días", "trece meses"]).f1 == 1.0


def test_same_as_rouge_score_on_the_dataset():
    rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")

    class Tokenizer:
        def tokenize(self, text):
            return tokenize(text)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=Tokenizer())
    for q in data.golden():
        for answer in q.answers.values():
            theirs = scorer.score(q.reference, answer)
            for key, ours in [
                ("rouge1", rouge_n(answer, q.reference, 1)),
                ("rouge2", rouge_n(answer, q.reference, 2)),
                ("rougeL", rouge_l(answer, q.reference)),
            ]:
                assert ours.precision == pytest.approx(theirs[key].precision)
                assert ours.recall == pytest.approx(theirs[key].recall)
                assert ours.f1 == pytest.approx(theirs[key].fmeasure)

"""BLEU desde cero frente a sacrebleu, con los mismos tokens (extra «lexical»)."""

import math

import pytest

from evals4all import data
from evals4all.metrics.bleu import (
    brevity_penalty,
    clipped_matches,
    closest_reference_length,
    corpus_bleu,
    ngrams,
    sentence_bleu,
)
from evals4all.metrics.tokenize import tokenize

# Todas las variantes de respuesta del dataset frente a su referencia.
PAIRS = [(q.answers[v], q.reference) for q in data.golden() for v in q.answers]

# ─── Piezas ────────────────────────────────────────────────────────────────


def test_ngrams():
    assert ngrams(["a", "b", "a", "b"], 2) == {("a", "b"): 2, ("b", "a"): 1}
    assert ngrams(["a"], 2) == {}


def test_clipping_stops_repetition_from_scoring():
    """El ejemplo clásico: «el el el el» no puede tener precisión 1."""
    assert clipped_matches(["el"] * 4, [["el", "gato"]], 1) == (1, 4)


def test_clipping_uses_the_best_reference():
    refs = [["el", "gato"], ["el", "el", "perro"]]
    assert clipped_matches(["el", "el", "el"], refs, 1) == (2, 3)


def test_closest_reference_length_prefers_shorter_on_ties():
    assert closest_reference_length(5, [3, 7, 9]) == 3


def test_brevity_penalty():
    assert brevity_penalty(10, 8) == 1.0
    assert brevity_penalty(5, 10) == pytest.approx(math.exp(-1))
    assert brevity_penalty(0, 3) == 0.0


def test_identical_answer_scores_one():
    reference = data.question("q01").reference
    assert sentence_bleu(reference, reference).score == pytest.approx(1.0)


def test_no_overlap_scores_zero():
    assert sentence_bleu("nada que ver", "Desde la app, en Tarjetas").score == 0.0


def test_unknown_smoothing():
    with pytest.raises(ValueError, match="exp"):
        sentence_bleu("a", "a", smoothing="add-k")


def test_corpus_needs_one_reference_per_answer():
    with pytest.raises(ValueError):
        corpus_bleu(["a", "b"], ["a"])


# ─── Igual que sacrebleu ───────────────────────────────────────────────────


@pytest.fixture
def sacrebleu():
    """sacrebleu solo está con el extra «lexical»: sin él, estos tests se saltan."""
    return pytest.importorskip("sacrebleu")


def joined(text: str) -> str:
    """Los tokens de evals4all, separados por espacios, para sacrebleu sin tokenizar."""
    return " ".join(tokenize(text))


@pytest.mark.parametrize("smoothing", ["exp", "none"])
@pytest.mark.parametrize("effective_order", [True, False])
def test_sentence_bleu_matches_sacrebleu(sacrebleu, smoothing, effective_order):
    reference_metric = sacrebleu.BLEU(
        tokenize="none", smooth_method=smoothing, effective_order=effective_order
    )
    for candidate, reference in PAIRS:
        ours = sentence_bleu(
            candidate, reference, smoothing=smoothing, effective_order=effective_order
        )
        theirs = reference_metric.sentence_score(joined(candidate), [joined(reference)])
        assert ours.score * 100 == pytest.approx(theirs.score, abs=1e-6), candidate
        assert ours.brevity_penalty == pytest.approx(theirs.bp)
        assert ours.matches == theirs.counts and ours.totals == theirs.totals


def test_sentence_bleu_matches_sacrebleu_with_several_references(sacrebleu):
    q = data.question("q01")
    refs = [q.reference, q.answers["paraphrase"]]
    ours = sentence_bleu(q.answers["good"], refs)
    theirs = sacrebleu.sentence_bleu(
        joined(q.answers["good"]), [joined(r) for r in refs], tokenize="none"
    )
    assert ours.score * 100 == pytest.approx(theirs.score)


def test_corpus_bleu_matches_sacrebleu(sacrebleu):
    candidates = [c for c, _ in PAIRS]
    references = [r for _, r in PAIRS]
    ours = corpus_bleu(candidates, references)
    theirs = sacrebleu.corpus_bleu(
        [joined(c) for c in candidates], [[joined(r) for r in references]], tokenize="none"
    )
    assert ours.score * 100 == pytest.approx(theirs.score)
    assert ours.reference_length == theirs.ref_len


def test_corpus_bleu_is_not_the_mean_of_sentence_bleu():
    """Una lección del laboratorio: BLEU de corpus ≠ media de BLEU por frase.

    El corpus suma recuentos, así que una respuesta larga pesa más que una corta.
    """
    candidates = ["uno dos tres cuatro cinco seis siete ocho", "nada que ver"]
    references = ["uno dos tres cuatro cinco seis siete ocho", "otra cosa distinta"]
    per_sentence = [sentence_bleu(c, r).score for c, r in zip(candidates, references, strict=True)]
    assert per_sentence == [pytest.approx(1.0), 0.0]
    assert sum(per_sentence) / 2 == pytest.approx(0.5)
    # (8/11 · 7/9 · 6/7 · 5/5) ^ (1/4): la respuesta larga domina
    assert corpus_bleu(candidates, references).score == pytest.approx(0.8345, abs=1e-4)

"""Distancia de edición desde cero: casos a mano y comparación con jiwer y rapidfuzz."""

import pytest

from evals4all import data
from evals4all.metrics.edit_distance import cer, edit_ops, levenshtein, similarity, wer
from evals4all.metrics.tokenize import tokenize


def test_levenshtein_by_hand():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_operations_are_counted_separately():
    ops = edit_ops(["la", "app"], ["desde", "la", "app"])
    assert (ops.substitutions, ops.deletions, ops.insertions, ops.hits) == (0, 1, 0, 2)
    ops = edit_ops(["desde", "la", "app", "web"], ["desde", "la", "app"])
    assert (ops.substitutions, ops.deletions, ops.insertions, ops.hits) == (0, 0, 1, 3)
    ops = edit_ops(list("nomina"), list("nómina"))
    assert (ops.substitutions, ops.hits, ops.reference_length) == (1, 5, 6)


def test_wer_has_no_ceiling():
    # 1 palabra en la referencia, 3 en la respuesta: 1 sustitución + 2 inserciones
    assert wer("uno dos tres", "cero").rate == 3.0


def test_wer_uses_the_tokenizer():
    assert wer("Desde la app.", "desde la APP").rate == 0.0


def test_cer_collapses_spaces_and_can_lowercase():
    assert cer("hola   mundo", "hola mundo").rate == 0.0
    assert cer("Hola", "hola").rate == 0.25
    assert cer("Hola", "hola", lowercase=True).rate == 0.0


def test_empty_reference():
    assert wer("", "").rate == 0.0
    assert wer("algo", "").rate == float("inf")


def test_similarity_is_bounded():
    assert similarity("", "") == 1.0
    assert similarity("abc", "xyz") == 0.0
    assert similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)


def test_same_as_jiwer_on_the_dataset():
    jiwer = pytest.importorskip("jiwer")
    for q in data.golden():
        for answer in q.answers.values():
            theirs = jiwer.wer(" ".join(tokenize(q.reference)), " ".join(tokenize(answer)))
            assert wer(answer, q.reference).rate == pytest.approx(theirs)
            assert cer(answer, q.reference).rate == pytest.approx(jiwer.cer(q.reference, answer))


def test_same_as_rapidfuzz_on_the_dataset():
    rapidfuzz = pytest.importorskip("rapidfuzz.distance")
    for q in data.golden():
        for answer in q.answers.values():
            theirs = rapidfuzz.Levenshtein.normalized_similarity(answer, q.reference)
            assert similarity(answer, q.reference) == pytest.approx(theirs)

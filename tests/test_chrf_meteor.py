"""chrF y METEOR desde cero: casos a mano y comparación con sacrebleu y nltk (extra «lexical»)."""

import pytest

from evals4all import data
from evals4all.metrics.chrf import char_ngrams, chrf
from evals4all.metrics.meteor import count_chunks, meteor
from evals4all.metrics.tokenize import tokenize


def test_char_ngrams_ignore_spaces():
    assert char_ngrams("a b", 2) == {"ab": 1}


def test_chrf_identical_and_disjoint():
    assert chrf("hipoteca", "hipoteca").score == pytest.approx(1.0)
    assert chrf("xyz", "abc").score == 0.0
    assert chrf("", "abc").score == 0.0


def test_chrf_is_case_sensitive_unless_asked():
    assert chrf("HOLA", "hola").score == 0.0
    assert chrf("HOLA", "hola", lowercase=True).score == pytest.approx(1.0)


def test_count_chunks_by_hand():
    assert count_chunks([(0, 0), (1, 1), (2, 2)]) == 1
    assert count_chunks([(0, 2), (1, 0), (2, 1)]) == 2


def test_meteor_by_hand():
    # 3 palabras idénticas en el mismo orden: P = R = 1, 1 trozo → penalización 0,5 · (1/3)³
    s = meteor("ser mayor edad", "ser mayor edad", stemmer=None)
    assert s.chunks == 1
    assert s.score == pytest.approx(1 - 0.5 * (1 / 3) ** 3)


def test_meteor_stems_and_accents():
    pytest.importorskip("nltk")
    assert meteor("maximo", "máximo", stemmer=None).score == 0.0
    assert meteor("maximo", "máximo").score > 0.4


def test_same_as_sacrebleu_and_nltk_on_the_dataset():
    sacrebleu = pytest.importorskip("sacrebleu")
    meteor_score = pytest.importorskip("nltk.translate.meteor_score").meteor_score
    from nltk.stem.snowball import SnowballStemmer

    class NoWordNet:
        def synsets(self, word):
            return []

    spanish = SnowballStemmer("spanish")
    for q in data.golden():
        for answer in q.answers.values():
            expected = sacrebleu.sentence_chrf(answer, [q.reference]).score / 100
            assert chrf(answer, q.reference).score == pytest.approx(expected)
            expected = meteor_score(
                [tokenize(q.reference)], tokenize(answer), stemmer=spanish, wordnet=NoWordNet()
            )
            assert meteor(answer, q.reference).score == pytest.approx(expected)

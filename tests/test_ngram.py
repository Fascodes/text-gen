"""Testy poprawności: rozkłady sumują się do 1, MLE i Laplace zgadzają się z nltk.lm.
Uruchomienie: python -m pytest tests  (albo python tests/test_ngram.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ngram import NGramLM, build_vocab, sample_transform  # noqa: E402

SENTS = [s.split() for s in [
    "the cat sat on the mat .", "the dog sat on the log .", "a cat saw a dog .",
    "the cat ate the fish .", "on the mat the dog slept ."]]


def test_distributions_sum_to_one():
    for n in (1, 2, 3):
        for m in ("mle", "laplace", "kn"):
            if m == "kn" and n == 1:
                continue
            lm = NGramLM(n, m).fit(SENTS)
            for hist in ([], ["the"], ["on", "the"], ["unseen", "context"], ["<s>", "<s>"]):
                p = lm.dist(hist)
                if m == "mle" and p.sum() == 0:
                    continue  # MLE: niewidziany kontekst nie ma rozkładu
                assert abs(p.sum() - 1) < 1e-9, (n, m, hist, p.sum())
                # zgodność wersji wektorowej i skalarnej
                for w in ("cat", "mat", ".", "</s>", "dog"):
                    assert abs(p[lm.idx[w]] - lm.prob(w, hist)) < 1e-12


def test_against_nltk():
    from nltk.lm import MLE, Laplace
    from nltk.lm.preprocessing import padded_everygram_pipeline
    for n in (2, 3):
        for ours, theirs in (("mle", MLE), ("laplace", Laplace)):
            lm = NGramLM(n, ours).fit(SENTS)
            # nltk dopełnia (n-1) x <s> i (n-1) x </s>, więc porównujemy tylko konteksty bez </s>;
            # nltk liczy też <s> do słownika, stąd w Laplace różni się V o 1 — porównujemy z tą poprawką
            train, vocab = padded_everygram_pipeline(n, SENTS)
            ref = theirs(n)
            ref.fit(train, vocab)
            for ctx in (["the"], ["on", "the"], ["sat", "on"]):
                if len(ctx) != n - 1:
                    continue
                for w in ("cat", "mat", "dog", "the"):
                    a, b = lm.prob(w, ctx), ref.score(w, ctx)
                    if ours == "mle":
                        assert abs(a - b) < 1e-12, (n, ctx, w, a, b)
                    else:
                        c = lm.counts[n][tuple(ctx)][w]
                        tot = lm.totals[n][tuple(ctx)]
                        assert abs(b - (c + 1) / (tot + len(ref.vocab))) < 1e-12
                        assert abs(a - (c + 1) / (tot + lm.V)) < 1e-12


def test_perplexity_mle_inf_and_unk():
    vocab = build_vocab(SENTS, 2)
    lm = NGramLM(2, "mle").fit(SENTS, vocab)
    r = lm.perplexity([["dog", "cat", "."]])  # bigram "dog cat" niewidziany -> P = 0
    assert r["perplexity"] == float("inf") and r["zero_prob_tokens"] >= 1
    kn = NGramLM(3, "kn").fit(SENTS, vocab)
    r = kn.perplexity([["the", "zebra", "sat", "."]])
    assert np.isfinite(r["perplexity"]) and r["zero_prob_tokens"] == 0


def test_sampling_transform():
    p = np.array([0.5, 0.3, 0.2, 0.0])
    assert np.allclose(sample_transform(p, 1.0), p)
    assert np.count_nonzero(sample_transform(p, 1.0, top_k=2)) == 2
    cold = sample_transform(p, 0.5)
    assert cold[0] > p[0] and abs(cold.sum() - 1) < 1e-12


def test_generation_reproducible():
    lm = NGramLM(2, "kn").fit(SENTS)
    a = lm.generate(["the"], 20, np.random.default_rng(1))
    b = lm.generate(["the"], 20, np.random.default_rng(1))
    assert a == b and len([w for w in a if w != "</s>"]) == 20


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)

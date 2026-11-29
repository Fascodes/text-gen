"""Własna implementacja modeli n-gramowych: MLE, Laplace (add-one) i interpolowany Kneser-Ney.

Konwencje:
- każde zdanie/wers jest dopełniane (n-1) tokenami <s> z lewej i jednym </s> z prawej;
- słownik V zawiera wszystkie tokeny treningowe, </s> i <unk>, ale nie <s>
  (<s> jest tylko kontekstem, nigdy nie jest przewidywany);
- prawdopodobieństwa są liczone tak, by dla każdego kontekstu sumowały się do 1 po V
  (sprawdzane w tests/test_ngram.py).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
METHODS = ("mle", "laplace", "kn")


class NGramLM:
    def __init__(self, n: int, method: str = "mle", discount: float = 0.75):
        if method not in METHODS:
            raise ValueError(method)
        if method == "kn" and n < 2:
            raise ValueError("Kneser-Ney ma sens dla n >= 2")
        self.n, self.method, self.d = n, method, discount

    # ------------------------------------------------------------------ trening
    def pad(self, sent: list[str]) -> list[str]:
        return [BOS] * (self.n - 1) + list(sent) + [EOS]

    def fit(self, sents: list[list[str]], vocab: set[str] | None = None) -> "NGramLM":
        """`vocab` — opcjonalny zamknięty słownik; słowa spoza niego zamieniane są na <unk>."""
        if vocab is not None:
            sents = [[w if w in vocab else UNK for w in s] for s in sents]
        words = {w for s in sents for w in s} | {EOS, UNK}
        words.discard(BOS)
        self.vocab = sorted(words)
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.closed_vocab = vocab

        # counts[k][ctx] = Counter słów po kontekście ctx (krotka długości k-1), k = 1..n
        self.counts = {k: defaultdict(Counter) for k in range(1, self.n + 1)}
        for s in sents:
            p = self.pad(s)
            for i in range(self.n - 1, len(p)):
                for k in range(1, self.n + 1):
                    ctx = tuple(p[i - k + 1 : i])
                    self.counts[k][ctx][p[i]] += 1
        self.totals = {k: {c: sum(cnt.values()) for c, cnt in self.counts[k].items()} for k in self.counts}

        if self.method == "kn":
            self._fit_kn()
        return self

    def _fit_kn(self):
        """Liczności kontynuacji: N1+(• ctx w) = liczba różnych słów v, dla których c(v ctx w) > 0.
        Rząd najwyższy używa zwykłych liczności, niższe — liczności kontynuacji."""
        self.kn = {self.n: self.counts[self.n]}
        for k in range(self.n - 1, 0, -1):
            cont = defaultdict(Counter)
            for ctx_hi, cnt in self.counts[k + 1].items():
                ctx = ctx_hi[1:]
                for w in cnt:
                    cont[ctx][w] += 1
            self.kn[k] = cont
        self.kn_tot = {k: {c: sum(v.values()) for c, v in self.kn[k].items()} for k in self.kn}
        # wektor rzędu 1 (unigramy kontynuacji interpolowane z rozkładem jednostajnym)
        cnt, tot = self.kn[1][()], self.kn_tot[1][()]
        p = np.full(self.V, self.d * len(cnt) / tot / self.V)
        for w, c in cnt.items():
            p[self.idx[w]] += max(c - self.d, 0) / tot
        self._kn_uni = p

    # ------------------------------------------------------------ prawdopodobieństwa
    def _ctx(self, history) -> tuple:
        h = tuple(history)[-(self.n - 1):] if self.n > 1 else ()
        if self.closed_vocab is not None:
            h = tuple(w if (w in self.closed_vocab or w == BOS) else UNK for w in h)
        return h

    def prob(self, word: str, history=()) -> float:
        ctx = self._ctx(history)
        if self.closed_vocab is not None and word not in self.closed_vocab and word != EOS:
            word = UNK
        if self.method == "mle":
            tot = self.totals[self.n].get(ctx, 0)
            return self.counts[self.n][ctx][word] / tot if tot else 0.0
        if self.method == "laplace":
            tot = self.totals[self.n].get(ctx, 0)
            c = self.counts[self.n][ctx][word] if tot else 0
            return (c + 1) / (tot + self.V)
        return self._kn_prob(word, ctx)

    def _kn_prob(self, word, ctx) -> float:
        k = len(ctx) + 1
        if k == 1:
            return float(self._kn_uni[self.idx[word]]) if word in self.idx else 0.0
        lower = self._kn_prob(word, ctx[1:])
        tot = self.kn_tot[k].get(ctx, 0)
        if not tot:  # nieznany kontekst -> cała masa przechodzi na rząd niższy
            return lower
        cnt = self.kn[k][ctx]
        alpha = max(cnt.get(word, 0) - self.d, 0) / tot
        gamma = self.d * len(cnt) / tot
        return alpha + gamma * lower

    def dist(self, history=()) -> np.ndarray:
        """Pełny rozkład P(· | historia) jako wektor nad self.vocab."""
        ctx = self._ctx(history)
        if self.method == "kn":
            return self._kn_dist(ctx)
        p = np.zeros(self.V)
        tot = self.totals[self.n].get(ctx, 0)
        for w, c in self.counts[self.n].get(ctx, {}).items():
            p[self.idx[w]] = c
        if self.method == "mle":
            return p / tot if tot else p
        return (p + 1) / (tot + self.V)

    def _kn_dist(self, ctx) -> np.ndarray:
        if not ctx:
            return self._kn_uni.copy()
        p = self._kn_dist(ctx[1:])
        k = len(ctx) + 1
        tot = self.kn_tot[k].get(ctx, 0)
        if not tot:
            return p
        cnt = self.kn[k][ctx]
        p *= self.d * len(cnt) / tot
        for w, c in cnt.items():
            p[self.idx[w]] += max(c - self.d, 0) / tot
        return p

    # ------------------------------------------------------------------ perplexity
    def perplexity(self, sents: list[list[str]]) -> dict:
        """PP = exp(-1/N * sum log P(w_i | kontekst)), N = liczba przewidywanych tokenów
        (słowa + </s>, bez <s>). Przy zerowym prawdopodobieństwie PP = inf."""
        logp, N, zeros = 0.0, 0, 0
        for s in sents:
            p = self.pad(s)
            for i in range(self.n - 1, len(p)):
                pr = self.prob(p[i], p[:i])
                N += 1
                if pr <= 0:
                    zeros += 1
                else:
                    logp += math.log(pr)
        pp = math.inf if zeros else math.exp(-logp / N)
        return {"perplexity": pp, "tokens": N, "zero_prob_tokens": zeros}

    # ------------------------------------------------------------------ generowanie
    def generate(self, seed: list[str], num_words: int = 100, rng: np.random.Generator | None = None,
                 temperature: float = 1.0, top_k: int | None = None) -> list[str]:
        """Generuje `num_words` tokenów (bez znaczników </s>) po seedzie.
        Po wylosowaniu </s> kontekst jest resetowany do (n-1) x <s> — nowe zdanie."""
        rng = rng or np.random.default_rng(0)
        history = [BOS] * (self.n - 1) + list(seed)
        out: list[str] = []
        banned = [self.idx[w] for w in (UNK,) if w in self.idx]
        produced = 0
        while produced < num_words:
            p = self.dist(history)
            p[banned] = 0.0
            if p.sum() == 0:  # MLE: kontekst niewidziany (np. seed spoza danych) -> nowe zdanie
                history = [BOS] * (self.n - 1)
                out.append(EOS)
                continue
            p = sample_transform(p, temperature, top_k)
            w = self.vocab[rng.choice(self.V, p=p)]
            out.append(w)
            if w == EOS:
                history = [BOS] * (self.n - 1)
            else:
                history.append(w)
                produced += 1
        return out


def sample_transform(p: np.ndarray, temperature: float = 1.0, top_k: int | None = None) -> np.ndarray:
    """Temperatura: p_i^(1/T) / sum_j p_j^(1/T); top-k: zostaw k najbardziej prawdopodobnych."""
    p = p.astype(float).copy()
    if top_k is not None and top_k < np.count_nonzero(p):
        keep = np.argsort(-p, kind="stable")[:top_k]
        mask = np.zeros_like(p, dtype=bool)
        mask[keep] = True
        p[~mask] = 0.0
    if temperature != 1.0:
        nz = p > 0
        logp = np.log(p[nz]) / temperature
        logp -= logp.max()
        p[nz] = np.exp(logp)
    return p / p.sum()


def build_vocab(sents: list[list[str]], min_count: int = 2) -> set[str]:
    """Słownik zamknięty: słowa o liczności < min_count zostaną zamienione na <unk>."""
    c = Counter(w for s in sents for w in s)
    return {w for w, k in c.items() if k >= min_count}

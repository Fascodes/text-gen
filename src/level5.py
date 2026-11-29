"""Poziom 5.0: poezja (Mickiewicz, Słowacki, Norwid; jednostka = wers).

1) 5 nowych wierszy po 6 wersów — dla trzech metod:
   - słowny model Kneser-Ney (n = 3, temperatura 0.7),
   - znakowy model Kneser-Ney (n = 7, tokeny = pojedyncze znaki, temperatura 0.7),
   - markovify (łańcuch Markowa na słowach, state_size = 2).
   Wiersze 1-3: modele uczone na jednym autorze (Mickiewicz / Słowacki / Norwid),
   wiersze 4-5: model uczony na wszystkich trzech autorach.
2) Odsetek skopiowanych 5- i 6-gramów słów — dla różnych n i metod:
   - poezja: średnia z 20 wierszy na konfigurację (korpus "wszyscy", temperatura 1.0),
   - proza: wszystkie teksty wygenerowane na poziomach 3.0 i 4.0.
"""
import csv
import random
import re

import markovify
import numpy as np

from common import (OUT, RANDOM_SEED, RESULTS, copied_fraction, detokenize, split_on_eos, word_ngrams)
from ngram import EOS, NGramLM, sample_transform
from preprocess import load_corpus, load_poetry, tokenize

AUTHORS = ("mickiewicz", "slowacki", "norwid")
POEM_PLAN = [("mickiewicz", 1), ("slowacki", 2), ("norwid", 3), ("all", 4), ("all", 5)]
VERSES = 6
N_EVAL_POEMS = 20
MIN_WORDS, MIN_CHARS = 4, 20  # minimalna długość wersu (modele n-gramowe)


# ------------------------------------------------------------------ korpusy
def poetry_corpora():
    c = {a: load_poetry(a) for a in AUTHORS}
    c["all"] = [v for a in AUTHORS for v in c[a]]
    return c


def verse_text(tokens: list[str]) -> str:
    return detokenize(tokens).lower()


def as_chars(verses: list[list[str]]) -> list[list[str]]:
    return [list(verse_text(v)) for v in verses]


# ------------------------------------------------------------------ generatory
def gen_verses_ngram(lm: NGramLM, k: int, rng, temperature=1.0, top_k=None, max_len=200,
                     min_len: int = 0, char_level: bool = False) -> list[list[str]]:
    """Generuje k wersów; każdy zaczyna się od (n-1) x <s> i kończy na wylosowanym </s>.
    Dopóki wers ma mniej niż `min_len` słów (albo znaków dla modelu znakowego), P(</s>) = 0
    — bez tego model często kończy wers po jednym słowie i przecinku."""
    verses = []
    while len(verses) < k:
        hist, cur = ["<s>"] * (lm.n - 1), []
        while len(cur) < max_len:
            p = lm.dist(hist)
            p[lm.idx["<unk>"]] = 0.0
            length = len(cur) if char_level else sum(w[0].isalnum() for w in cur)
            if length < min_len and p.sum() - p[lm.idx[EOS]] > 0:
                p[lm.idx[EOS]] = 0.0
            p = sample_transform(p, temperature, top_k)
            w = lm.vocab[rng.choice(lm.V, p=p)]
            if w == EOS:
                break
            cur.append(w)
            hist.append(w)
        if cur:
            verses.append(cur)
    return verses


def gen_poem(method: str, model, k: int, seed: int, temperature=1.0):
    """Zwraca listę wersów jako listy tokenów słownych (dla znakowego — po tokenizacji)."""
    rng = np.random.default_rng(seed)
    if method == "markovify":
        random.seed(seed)  # markovify używa modułu random
        out = []
        tries = 0
        while len(out) < k and tries < 1000:
            s = model.make_sentence(tries=100)
            tries += 1
            if s:
                out.append(s.split(" "))
        return out
    char = method.startswith("char")
    verses = gen_verses_ngram(model, k, rng, temperature, min_len=MIN_CHARS if char else MIN_WORDS, char_level=char)
    if char:
        return [tokenize("".join(v)) for v in verses]
    return verses


def build_model(method: str, n: int, verses: list[list[str]], test_output=True):
    if method == "markovify":
        text = "\n".join(" ".join(v) for v in verses)
        m = markovify.NewlineText(text, state_size=n, retain_original=True)
        if not test_output:
            m.make_sentence = _no_overlap_test(m)
        return m
    kind, smooth = method.split("_")
    data = as_chars(verses) if kind == "char" else verses
    return NGramLM(n, smooth).fit(data)


def _no_overlap_test(m):
    orig = m.make_sentence
    return lambda tries=100: orig(tries=tries, test_output=False)


# ------------------------------------------------------------------ wiersze
def write_poems(corpora):
    configs = [("word_kn", 3, 0.7, "słowny Kneser-Ney, n=3"), ("char_kn", 7, 0.7, "znakowy Kneser-Ney, n=7"),
               ("markovify", 2, None, "markovify.NewlineText, state_size=2 (test_output=True)")]
    for method, n, temp, desc in configs:
        models = {}
        blocks = []
        for author, i in POEM_PLAN:
            if author not in models:
                models[author] = build_model(method, n, corpora[author])
            seed = RANDOM_SEED + i
            verses = gen_poem(method, models[author], VERSES, seed, temperature=temp or 1.0)
            src5 = word_ngrams(corpora[author], 5)
            src6 = word_ngrams(corpora[author], 6)
            cp5, _ = copied_fraction(verses, src5, 5)
            cp6, _ = copied_fraction(verses, src6, 6)
            text = "\n".join(_cap(verse_text(v)) for v in verses)
            blocks.append(
                f"## Wiersz {i} — korpus: {author}\n"
                f"# method: {desc}\n# n: {n}\n# seed: <s> (każdy wers zaczyna się od początku wersu)\n"
                f"# random_seed: {seed}\n# temperature: {temp or 'n/d (markovify losuje wprost z liczności)'}\n"
                f"# top_k: none\n"
                f"# copied_5grams: {cp5:.2f}\n# copied_6grams: {cp6:.2f}\n\n{text}\n")
        path = OUT / "level5" / "poems" / f"poems_{method}_n{n}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n\n".join(blocks), encoding="utf-8")
        print(path.read_text(encoding="utf-8"))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# ------------------------------------------------------------------ odsetek skopiowanych n-gramów
def poetry_copy_table(corpora):
    verses = corpora["all"]
    src = {5: word_ngrams(verses, 5), 6: word_ngrams(verses, 6)}
    configs = [("word_mle", n) for n in (2, 3, 4)] + [("word_kn", n) for n in (2, 3, 4)] + \
              [("char_mle", n) for n in (5, 7, 9)] + [("char_kn", n) for n in (5, 7, 9)] + \
              [("markovify", n) for n in (1, 2, 3)] + [("markovify_notest", n) for n in (2, 3)]
    rows = []
    for method, n in configs:
        base = method.replace("_notest", "")
        model = build_model(base, n, verses, test_output=(method != "markovify_notest"))
        c5, c6, nw = [], [], []
        for s in range(N_EVAL_POEMS):
            poem = gen_poem(base, model, VERSES, 1000 + s)
            c5.append(copied_fraction(poem, src[5], 5)[0])
            c6.append(copied_fraction(poem, src[6], 6)[0])
            nw.append(sum(len(v) for v in poem))
        rows.append({"text": "poezja (wszyscy autorzy)", "method": method, "n": n,
                     "copied_5grams": round(float(np.nanmean(c5)), 3),
                     "copied_6grams": round(float(np.nanmean(c6)), 3),
                     "samples": N_EVAL_POEMS, "avg_tokens": round(float(np.mean(nw)), 1)})
        print(rows[-1])
    return rows


def prose_copy_table():
    """Odsetek skopiowanych n-gramów dla tekstów prozatorskich z poziomów 3.0 i 4.0."""
    rows = []
    src = {}
    for lang in ("en", "pl"):
        corpus = load_corpus(lang)
        src[lang] = {5: word_ngrams(corpus, 5), 6: word_ngrams(corpus, 6)}
    for f in sorted((OUT / "level3").glob("*_100pct.txt")) + sorted((OUT / "level4").rglob("*.txt")):
        meta = dict(re.findall(r"^# (\w+): (.*)$", f.read_text(encoding="utf-8"), re.M))
        toks = f.read_text(encoding="utf-8").split("# --- tokeny (</s> = koniec zdania) ---\n")[1].split("\n")[0].split()
        units = split_on_eos(toks)
        lang = meta["language"]
        rows.append({"text": f"proza {lang} ({f.parent.name}/{f.name})", "method": meta["method"].split(" ")[0],
                     "n": meta["n"], "temperature": meta.get("temperature"), "top_k": meta.get("top_k"),
                     "copied_5grams": round(copied_fraction(units, src[lang][5], 5)[0], 3),
                     "copied_6grams": round(copied_fraction(units, src[lang][6], 6)[0], 3)})
    return rows


def main():
    corpora = poetry_corpora()
    for a, v in corpora.items():
        print(a, "wersów:", len(v), "tokenów:", sum(map(len, v)))
    write_poems(corpora)
    rows = poetry_copy_table(corpora)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "copied_ngrams_poetry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    prose = prose_copy_table()
    with open(RESULTS / "copied_ngrams_prose.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prose[0]))
        w.writeheader()
        w.writerows(prose)
    for r in prose:
        print(r)


if __name__ == "__main__":
    main()

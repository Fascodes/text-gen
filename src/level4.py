"""Poziom 4.0:
1) generowanie modelami z wygładzaniem Laplace i Kneser-Ney (n = 2, 3; 100% tekstu),
2) perplexity: trening na pierwszych 90% tekstu, test na ostatnich 10%, wspólny słownik
   (słowa o liczności < 2 w części treningowej -> <unk>), tabela język x metoda x n,
3) strategie losowania dla najlepszego modelu: temperatura 0.5/1.0/1.5 oraz top-k 3/10/50.
"""
import csv
import math

import numpy as np

from common import (NUM_WORDS, OUT, RANDOM_SEED, RESULTS, SEEDS, copied_fraction, is_word, split_on_eos,
                    word_ngrams, write_generated)
from ngram import NGramLM, build_vocab
from preprocess import first_fraction, load_corpus, n_words

PPL_CONFIGS = [("mle", n) for n in (1, 2, 3, 4)] + [("laplace", n) for n in (1, 2, 3, 4)] + \
              [("kn", n) for n in (2, 3, 4)]
TEMPERATURES = (0.5, 1.0, 1.5)
TOP_KS = (3, 10, 50)
EVAL_SEEDS = range(10)  # do uśrednionych statystyk strategii losowania
METHOD_NAME = {"mle": "MLE", "laplace": "Laplace", "kn": "Kneser-Ney (interpolowany, d=0.75)"}


def save_csv(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def perplexity_table(corpora):
    rows = []
    for lang, corpus in corpora.items():
        train = first_fraction(corpus, 0.9)
        test = corpus[len(train):]
        vocab = build_vocab(train, min_count=2)
        oov = sum(1 for s in test for w in s if w not in vocab) / n_words(test)
        for method, n in PPL_CONFIGS:
            lm = NGramLM(n, method).fit(train, vocab)
            r = lm.perplexity(test)
            rows.append({"language": lang, "method": method, "n": n, "perplexity": r["perplexity"],
                         "zero_prob_tokens": r["zero_prob_tokens"], "test_tokens": r["tokens"],
                         "zero_prob_pct": round(100 * r["zero_prob_tokens"] / r["tokens"], 2),
                         "vocab_size": lm.V, "test_oov_rate": round(oov, 4),
                         "train_words": n_words(train), "test_words": n_words(test)})
            print(rows[-1])
        # dodatkowo: wpływ dyskontu d w Kneser-Ney (n = 3)
        for d in (0.25, 0.5, 0.75, 0.9):
            lm = NGramLM(3, "kn", discount=d).fit(train, vocab)
            rows.append({"language": lang, "method": f"kn_d{d}", "n": 3,
                         "perplexity": lm.perplexity(test)["perplexity"], "zero_prob_tokens": 0,
                         "test_tokens": "", "zero_prob_pct": 0, "vocab_size": lm.V,
                         "test_oov_rate": round(oov, 4), "train_words": n_words(train),
                         "test_words": n_words(test)})
    save_csv("perplexity.csv", rows)
    return rows


def text_stats(lm, toks, src5):
    """Statystyki próbki: odsetek skopiowanych 5-gramów, różnorodność (distinct-1/2),
    średnia log-prawdopodobieństwa wg modelu (na token), średnia długość zdania."""
    words = [t for t in toks if t != "</s>"]
    units = split_on_eos(toks)
    cp, _ = copied_fraction(units, src5, 5)
    ws = [t for t in words if is_word(t)]
    bigr = list(zip(ws, ws[1:]))
    hist = ["<s>"] * (lm.n - 1)
    lp = []
    for t in toks:
        lp.append(math.log(max(lm.prob(t, hist), 1e-300)))
        hist = ["<s>"] * (lm.n - 1) if t == "</s>" else hist + [t]
    return {"copied_5grams": cp, "distinct_1": len(set(ws)) / max(len(ws), 1),
            "distinct_2": len(set(bigr)) / max(len(bigr), 1), "avg_logprob": float(np.mean(lp)),
            "avg_sentence_len": float(np.mean([len(u) for u in units]))}


def main():
    corpora = {lang: load_corpus(lang) for lang in ("en", "pl")}

    # 1) generowanie z wygładzaniem
    for lang, corpus in corpora.items():
        for method in ("laplace", "kn"):
            for n in (2, 3):
                lm = NGramLM(n, method).fit(corpus)
                toks = lm.generate(SEEDS[lang], NUM_WORDS, np.random.default_rng(RANDOM_SEED))
                meta = {"language": lang, "n": n, "method": METHOD_NAME[method], "train_fraction": "100%",
                        "seed": " ".join(SEEDS[lang]), "random_seed": RANDOM_SEED,
                        "temperature": 1.0, "top_k": "none"}
                write_generated(OUT / "level4" / "smoothing" / f"{lang}_{method}_n{n}.txt", SEEDS[lang] + toks, meta)

    # 2) perplexity
    rows = perplexity_table(corpora)

    # 3) strategie losowania dla najlepszego (najniższa perplexity) modelu w każdym języku
    stats_rows = []
    for lang, corpus in corpora.items():
        cand = [r for r in rows if r["language"] == lang and r["method"] in ("mle", "laplace", "kn")]
        best = min(cand, key=lambda r: r["perplexity"])
        method, n = best["method"], best["n"]
        print("najlepszy model", lang, method, n, best["perplexity"])
        lm = NGramLM(n, method).fit(corpus)
        src5 = word_ngrams(corpus, 5)
        settings = [("temperature", t, None) for t in TEMPERATURES] + [("top_k", 1.0, k) for k in TOP_KS]
        for kind, t, k in settings:
            toks = lm.generate(SEEDS[lang], NUM_WORDS, np.random.default_rng(RANDOM_SEED), temperature=t, top_k=k)
            tag = f"T{t}" if kind == "temperature" else f"k{k}"
            meta = {"language": lang, "n": n, "method": METHOD_NAME[method], "train_fraction": "100%",
                    "seed": " ".join(SEEDS[lang]), "random_seed": RANDOM_SEED, "temperature": t,
                    "top_k": k if k else "none", "selected_because": f"najniższa perplexity ({best['perplexity']:.1f})"}
            write_generated(OUT / "level4" / "sampling" / f"{lang}_{method}_n{n}_{tag}.txt", SEEDS[lang] + toks, meta)
            # statystyki uśrednione po 10 ziarnach losowości (0..9) — jedna próbka to za mało
            agg = [text_stats(lm, lm.generate(SEEDS[lang], NUM_WORDS, np.random.default_rng(s), temperature=t,
                                               top_k=k), src5) for s in EVAL_SEEDS]
            row = {"language": lang, "model": f"{method} n={n}", "setting": tag}
            for key in agg[0]:
                row[key] = round(float(np.mean([a[key] for a in agg])), 3)
            stats_rows.append(row)
            print(row)
    save_csv("sampling_stats.csv", stats_rows)


if __name__ == "__main__":
    main()

"""Poziom 3.0: modele MLE n = 1, 2, 3 dla PL i EN, uczone na 10% / 50% / 80% / 100% tekstu,
po 100 wygenerowanych słów z każdego modelu.
Wynik: outputs/level3/{lang}_n{n}_{pct:03d}pct.txt oraz results/level3_copied.csv."""
import csv

import numpy as np

from common import NUM_WORDS, OUT, RANDOM_SEED, RESULTS, SEEDS, copied_fraction, split_on_eos, word_ngrams, write_generated
from ngram import NGramLM
from preprocess import first_fraction, load_corpus, n_words

FRACTIONS = (0.1, 0.5, 0.8, 1.0)


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for lang in ("en", "pl"):
        corpus = load_corpus(lang)
        src5 = word_ngrams(corpus, 5)
        for frac in FRACTIONS:
            train = first_fraction(corpus, frac)
            train5 = word_ngrams(train, 5)
            for n in (1, 2, 3):
                lm = NGramLM(n, "mle").fit(train)
                rng = np.random.default_rng(RANDOM_SEED)
                toks = lm.generate(SEEDS[lang], NUM_WORDS, rng)
                pct = int(round(frac * 100))
                meta = {
                    "language": lang, "n": n, "method": "MLE", "train_fraction": f"{pct}%",
                    "train_words": n_words(train), "seed": " ".join(SEEDS[lang]),
                    "random_seed": RANDOM_SEED, "temperature": 1.0, "top_k": "none",
                }
                write_generated(OUT / "level3" / f"{lang}_n{n}_{pct:03d}pct.txt", SEEDS[lang] + toks, meta)
                units = split_on_eos(SEEDS[lang] + toks)
                cp_train, total = copied_fraction(units, train5, 5)
                # jedna próbka 100 słów to ~50 5-gramów — uśredniamy dodatkowo po 10 ziarnach (0..9)
                mean10 = np.mean([copied_fraction(split_on_eos(SEEDS[lang] + lm.generate(
                    SEEDS[lang], NUM_WORDS, np.random.default_rng(s))), train5, 5)[0] for s in range(10)])
                rows.append({"language": lang, "n": n, "train_fraction": pct, "train_words": n_words(train),
                             "vocab": lm.V, "copied_5grams_train": round(cp_train, 3), "num_5grams": total,
                             "copied_5grams_full_book": round(copied_fraction(units, src5, 5)[0], 3),
                             "copied_5grams_train_mean10": round(float(mean10), 3)})
                print(rows[-1])
    with open(RESULTS / "level3_copied.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

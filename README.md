# Laboratorium 5 — generowanie tekstu modelami n-gramowymi

Przetwarzanie Języka Naturalnego, poziom **5.0**. Autorzy: *Nazwisko Imię, Nazwisko Imię* (uzupełnić).

Pełne sprawozdanie z opisem algorytmów: [`sprawozdanie.pdf`](sprawozdanie.pdf).

## Teksty

| Język / typ | Utwór | Źródło | Słów (tokenów) po preprocessingu |
|---|---|---|---|
| angielski | A. Conan Doyle, *The Adventures of Sherlock Holmes* | Project Gutenberg #1661 | 125 595 |
| polski | B. Prus, *Lalka*, tom I | Wolne Lektury | 148 670 |
| poezja | A. Mickiewicz — liryka (99 utworów) | Wolne Lektury | 32 839 |
| poezja | J. Słowacki — liryka i poematy (78 utworów, bez prozy *Anhellego*) | Wolne Lektury | 80 332 |
| poezja | C. K. Norwid — liryka + *Promethidion* | Wolne Lektury | 12 509 |

Wszystkie teksty są w domenie publicznej i leżą w `data/raw/` (odtwarzalne skryptem `src/download.py`).

**Preprocessing** (`src/preprocess.py`): usunięcie nagłówka i stopki Gutenberga / Wolnych Lektur (licencja, ISBN,
informacje o wydaniu), spisu treści i tytułów rozdziałów; podział prozy na zdania (po `. ! ? …`, z listą skrótów
typu *Mr.*, *np.*), poezji — na wersy (linie, bez numerów części i akapitów prozy > 20 słów); lowercase;
interpunkcja jako osobne tokeny; każde zdanie/wers dopełnione `<s>` (n−1 razy) i `</s>`.

## Struktura repozytorium

```
src/
  download.py    pobranie tekstów
  preprocess.py  czyszczenie, podział na zdania/wersy, tokenizacja
  ngram.py       własna implementacja: MLE, Laplace, interpolowany Kneser-Ney, perplexity, temperatura, top-k
  common.py      detokenizacja, zapis tekstów z metadanymi, odsetek skopiowanych n-gramów
  level3.py      poziom 3.0 (MLE n=1,2,3 × 10/50/80/100% tekstu)
  level4.py      poziom 4.0 (Laplace, KN, perplexity, strategie losowania)
  level5.py      poziom 5.0 (poezja: słowny KN, znakowy KN, markovify; kopiowanie n-gramów)
  figures.py     wykresy
tests/test_ngram.py  testy (rozkłady sumują się do 1, MLE/Laplace zgodne z nltk.lm)
outputs/
  level3/                 {język}_n{n}_{część}pct.txt          — 24 pliki
  level4/smoothing/       {język}_{metoda}_n{n}.txt
  level4/sampling/        {język}_kn_n3_T{t}.txt / _k{k}.txt
  level5/poems/           poems_{metoda}_n{n}.txt              — po 5 wierszy
results/                  CSV z perplexity, odsetkiem kopiowania, statystykami losowania + wykresy PNG
report/                   źródło sprawozdania (LaTeX); PDF w katalogu głównym
```

Każdy wygenerowany plik zaczyna się nagłówkiem z `n`, metodą, seedem, `random_seed`, temperaturą i `top_k`
(oraz częścią tekstu) — wyniki są w pełni powtarzalne. Na końcu pliku jest też surowa sekwencja tokenów.

## Uruchomienie

```powershell
pip install -r requirements.txt
```
```powershell
python src/download.py; python tests/test_ngram.py
```
```powershell
cd src; python level3.py; python level4.py; python level5.py; python figures.py
```

Dlaczego własna implementacja, a nie `nltk.lm`: `KneserNeyInterpolated` z nltk liczy liczności kontynuacji,
przeglądając wszystkie n-gramy przy każdym zapytaniu — perplexity jednego modelu trigramowego na 13 tys. tokenów
to ok. 8 minut (zmierzone), a do generowania potrzebny jest rozkład po całym słowniku w każdym kroku. Poza tym
w nltk najniższy rząd KN to rozkład jednostajny 1/V zamiast unigramów kontynuacji. Własny kod liczy wszystko
w sekundach i jest zweryfikowany testami: dla MLE wyniki są identyczne z `nltk.lm.MLE`, dla Laplace'a różnią się
tylko rozmiarem słownika (nltk wlicza `<s>` do V), a wszystkie rozkłady sumują się do 1.

## Poziom 3.0 — ocena wyników (MLE)

Seed: `sherlock holmes` (EN) i `pan ignacy` (PL) — oba występują już w pierwszych 10% książek. `random_seed = 42`.

Fragmenty (100% tekstu):

* **n = 1** — *„Sherlock holmes the his two scribble. that the horner foremost with orders this his and major…”*
  Słowa losowane niezależnie wg częstości: dużo „the”, „i”, przecinków, brak jakiejkolwiek składni.
* **n = 2** — *„Pan ignacy trzech lat upłynęło na drabinkę, ubrano w dziwnie przypatrywał się za prędko…”*
  Lokalnie (pary słów) poprawnie, ale zdania nie mają sensu ani spójnej składni; po polsku gorzej niż po
  angielsku, bo bigram nie pilnuje związków zgody (przypadek, rodzaj) dalej niż o jedno słowo.
* **n = 3** — *„Sherlock holmes stepped briskly into the back yard and upon the mud-bank what they stole.”*
  Tekst brzmi poprawnie na odcinkach kilku–kilkunastu słów; całość nadal nie ma sensu (skacze między wątkami).

**Od jakiego n tekst brzmi poprawnie?** Od n = 3 — dopiero trigramy dają zdania, które gramatycznie
„brzmią” jak książka. n = 2 to poprawne pary słów, n = 1 to sałatka słowna.

**Czy model przepisuje fragmenty książki?** Tak, i rośnie to szybko z n. Odsetek 5-gramów wygenerowanego tekstu
występujących dosłownie w danych treningowych (średnia z 10 próbek, `results/level3_copied.csv`):

| część tekstu | EN n=1 | EN n=2 | EN n=3 | PL n=1 | PL n=2 | PL n=3 |
|---|---|---|---|---|---|---|
| 10% | 0% | 0.4% | **48%** | 0% | 3.1% | **63%** |
| 50% | 0% | 0% | 34% | 0% | 0.8% | 45% |
| 80% | 0% | 0.3% | 23% | 0% | 0.8% | 44% |
| 100% | 0% | 0.2% | 22% | 0% | 0% | 39% |

Trigram MLE uczony na 10% tekstu przepisuje całe zdania (np. *„Sherlock holmes staggered back, white with chagrin
and surprise”* — dosłownie z *A Scandal in Bohemia*), bo większość kontekstów dwuwyrazowych ma tylko jedną
kontynuację. Po polsku kopiowania jest więcej niż po angielsku: bogata fleksja daje więcej różnych form słów,
więc przy tej samej liczbie słów konteksty są rzadsze.

**Wpływ ilości tekstu:** więcej danych → większy słownik (EN: 2 259 → 8 299 słów, PL: 4 629 → 22 094) i więcej
kontynuacji dla każdego kontekstu, więc trigram mniej przepisuje i częściej „skleja” fragmenty z różnych miejsc.
Dla n = 1 i 2 ilość tekstu prawie nic nie zmienia w jakości — ograniczeniem jest długość kontekstu, nie dane.
Przy 10% tekst jest też monotematyczny (opisuje tylko pierwsze rozdziały).

## Poziomy 4.0 i 5.0 — najważniejsze wyniki

Perplexity (trening: pierwsze 90%, test: ostatnie 10%, słowa o liczności < 2 → `<unk>`):

| język | MLE n=1 | MLE n=2 | MLE n=3 | Laplace n=1 | Laplace n=2 | Laplace n=3 | KN n=2 | KN n=3 |
|---|---|---|---|---|---|---|---|---|
| EN | 245.5 | ∞ (19% tok. P=0) | ∞ (53%) | 248.1 | 344.5 | 1463.1 | 74.3 | **67.4** |
| PL | 254.9 | ∞ (24%) | ∞ (56%) | 260.0 | 569.8 | 2570.4 | 97.0 | **95.7** |

* MLE dla n ≥ 2 ma nieskończoną perplexity — każdy niewidziany n-gram w teście ma P = 0.
* Laplace jest gorszy od samego unigramu i pogarsza się z n: dodanie 1 do każdej z V ≈ 4–8 tys. komórek
  zabiera zbyt dużo masy obserwowanym n-gramom.
* Kneser-Ney jest najlepszy (n = 3); n = 4 już nie pomaga (EN 69.6, PL 99.5) — za mało danych.
* Losowanie (KN n=3): niska temperatura / małe k → powtarzalne frazy („i have a little… i am afraid”),
  więcej kopiowania; T = 1.5 → sałatka słowna. Najlepszy kompromis: top-k ≈ 10–50 albo T ≈ 0.7–1.0.
* Poezja: słowny KN n=3 i znakowy KN n=7 prawie nie kopiują (< 2% 5-gramów), markovify (state_size=2) kopiuje
  22% 5-gramów mimo wbudowanego testu oryginalności, a bez niego — 46%. Wiersze: `outputs/level5/poems/`.

Szczegóły, tabele, wzory i wnioski — w sprawozdaniu.

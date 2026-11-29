"""Wczytywanie i preprocessing tekstów: usuwanie nagłówków/stopek, podział na zdania
(lub wersy dla poezji), lowercase, tokenizacja z interpunkcją jako osobnymi tokenami."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

BOS, EOS, UNK = "<s>", "</s>", "<unk>"

# słowo (litery, z apostrofem/łącznikiem w środku), liczba albo pojedynczy znak interpunkcji
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*|\d+|[^\w\s]", re.UNICODE)
# granica zdania: po . ! ? … (opcjonalnie zamykający cudzysłów/nawias), potem biały znak
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])[\"”»'’)]*\s+")
# skróty, po których kropka nie kończy zdania
ABBREV = {"mr", "mrs", "dr", "st", "p", "np", "tzn", "itd", "itp", "ks", "św", "m", "r", "j", "s", "dn", "hr"}


def strip_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text)
    text = text[start.end() if start else 0 : end.start() if end else len(text)]
    # pomijamy tytuł i spis treści: tekst zaczyna się od pierwszego nagłówka WIELKIMI literami
    m = re.search(r"\n\s*I\.\s+A SCANDAL IN BOHEMIA", text)
    return text[m.start():] if m else text


def strip_wolnelektury(text: str) -> str:
    """Wolne Lektury: stopka (licencja, wydanie) zaczyna się od linii '-----';
    nagłówek (autor, tytuł, opcjonalnie ISBN) kończy się pierwszym blokiem >= 3 pustych linii."""
    text = text.replace("\r\n", "\n")
    cut = text.find("\n-----")
    if cut != -1:
        text = text[:cut]
    isbn = re.search(r"^ISBN[^\n]*\n", text[:3000], re.M)
    if isbn:
        return text[isbn.end():]
    m = re.search(r"\n[ \t]*\n[ \t]*\n[ \t]*\n", text[:3000])
    if m:
        text = text[m.end():]
    return text


def tokenize(s: str) -> list[str]:
    s = s.lower().replace("–", "—")
    return [t for t in TOKEN_RE.findall(s) if t not in {"_", "*"}]


def is_heading(para: str) -> bool:
    """Tytuły rozdziałów: 'I.', 'I. A SCANDAL IN BOHEMIA', 'I. Jak wygląda firma...?', 'Tom I'."""
    p = " ".join(para.split())
    if len(p) > 150:
        return False
    if re.fullmatch(r"(?i)tom\s+[IVX]+", p):
        return True
    return bool(re.match(r"^[IVXLC]+\.(\s|$)", p)) or (p.isupper() and len(p.split()) < 10)


def split_sentences(text: str) -> list[str]:
    """Akapity -> zdania (łamania wierszy wewnątrz akapitu są łączone)."""
    out = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = " ".join(para.split())
        if not para or is_heading(para):
            continue
        buf = ""
        for p in SENT_SPLIT_RE.split(para):
            buf = f"{buf} {p}" if buf else p
            last = re.findall(r"(\w+)\.$", buf)
            if last and last[0].lower() in ABBREV:
                continue  # skrót — nie kończymy zdania
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


def load_corpus(lang: str) -> list[list[str]]:
    """Zwraca listę zdań (listy tokenów, bez <s>/</s>) w kolejności z książki."""
    if lang == "en":
        text = strip_gutenberg((RAW / "sherlock.txt").read_text(encoding="utf-8-sig"))
    elif lang == "pl":
        text = strip_wolnelektury((RAW / "lalka.txt").read_text(encoding="utf-8-sig"))
    else:
        raise ValueError(lang)
    return [t for t in (tokenize(s) for s in split_sentences(text)) if t]


# "Anhelli" Słowackiego to proza poetycka — nie ma podziału na wersy
PROSE_WORKS = {"slowacki-anhelli"}
MAX_VERSE_WORDS = 20


def load_poetry(author: str) -> list[list[str]]:
    """Poezja: jednostką jest wers (niepusta linia). Pomijamy numery części, gwiazdki,
    nagłówki z samymi wielkimi literami i podpisy autora."""
    verses = []
    for f in sorted((RAW / "poetry" / author).glob("*.txt")):
        if f.stem in PROSE_WORKS:
            continue
        text = strip_wolnelektury(f.read_text(encoding="utf-8-sig"))
        for ln in text.split("\n"):
            ln = ln.strip()
            if not ln or re.fullmatch(r"[IVXLC0-9]+\.?|[\W_]+", ln):
                continue
            if ln.isupper() and len(ln.split()) < 8:
                continue
            t = tokenize(ln)
            # linie > MAX_VERSE_WORDS słów to akapity prozy (przedmowy, przypisy), nie wersy
            if t and sum(w[0].isalnum() for w in t) <= MAX_VERSE_WORDS:
                verses.append(t)
    return verses


def first_fraction(sents: list[list[str]], frac: float) -> list[list[str]]:
    """Pierwsze `frac` tekstu liczone w słowach (od początku książki), z dokładnością do zdania."""
    total = sum(len(s) for s in sents)
    out, acc = [], 0
    for s in sents:
        if acc >= frac * total:
            break
        out.append(s)
        acc += len(s)
    return out


def n_words(sents) -> int:
    return sum(len(s) for s in sents)

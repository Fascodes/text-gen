"""Wspólne narzędzia: detokenizacja, zapis wygenerowanych tekstów z metadanymi, odsetek skopiowanych n-gramów."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RESULTS = ROOT / "results"

SEEDS = {"en": ["sherlock", "holmes"], "pl": ["pan", "ignacy"]}
RANDOM_SEED = 42
NUM_WORDS = 100

_NO_SPACE_BEFORE = set(".,;:!?)]}…”»’%")
_NO_SPACE_AFTER = set("([{„«“‘")


def detokenize(tokens: list[str], eos_newline: bool = False) -> str:
    """Skleja tokeny w czytelny tekst; </s> -> koniec zdania (spacja albo nowa linia)."""
    out, prev = [], None
    for t in tokens:
        if t == "<s>":
            continue
        if t == "</s>":
            out.append("\n" if eos_newline else " ")
            prev = None
            continue
        if out and prev is not None and t not in _NO_SPACE_BEFORE and prev not in _NO_SPACE_AFTER:
            out.append(" ")
        out.append(t)
        prev = t
    text = "".join(out)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(ln.strip() for ln in text.split("\n"))
    # wielka litera na początku zdania — tylko dla czytelności
    text = re.sub(r"(^|[.!?…]\s+|\n)([a-ząćęłńóśźż])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text.strip()


def write_generated(path: Path, tokens: list[str], meta: dict, eos_newline: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "\n".join(f"# {k}: {v}" for k, v in meta.items())
    words = [t for t in tokens if t != "</s>"]
    path.write_text(
        f"{head}\n\n{detokenize(tokens, eos_newline)}\n\n"
        f"# --- tokeny (</s> = koniec zdania) ---\n{' '.join(tokens)}\n# liczba tokenów (bez </s>): {len(words)}\n",
        encoding="utf-8",
    )


def is_word(t: str) -> bool:
    return bool(re.search(r"\w", t)) and t not in {"<s>", "</s>", "<unk>"}


def word_ngrams(units: list[list[str]], n: int) -> set[tuple]:
    """n-gramy SŁÓW (interpunkcja pominięta) w obrębie jednostek (zdań / wersów / wierszy)."""
    res = set()
    for u in units:
        w = [t for t in u if is_word(t)]
        res.update(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return res


def copied_fraction(generated_units: list[list[str]], source_ngrams: set[tuple], n: int) -> tuple[float, int]:
    """Jaka część n-gramów słów wygenerowanego tekstu występuje dosłownie w tekście źródłowym.
    N-gramy liczone są w obrębie wygenerowanych zdań/wersów — tak samo jak w źródle
    (n-gram przechodzący przez granicę zdania i tak nie mógłby być dosłowną kopią)."""
    gen = []
    for u in generated_units:
        w = [t for t in u if is_word(t)]
        gen.extend(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    if not gen:
        return float("nan"), 0
    return sum(g in source_ngrams for g in gen) / len(gen), len(gen)


def split_on_eos(tokens: list[str]) -> list[list[str]]:
    units, cur = [], []
    for t in tokens:
        if t == "</s>":
            if cur:
                units.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        units.append(cur)
    return units

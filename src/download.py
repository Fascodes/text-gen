"""Pobiera teksty źródłowe:
- angielski: A. Conan Doyle, "The Adventures of Sherlock Holmes" (Project Gutenberg #1661),
- polski: B. Prus, "Lalka", tom I (Wolne Lektury),
- poezja (domena publiczna, Wolne Lektury, gatunek "liryka"): Mickiewicz, Słowacki, Norwid.
"""
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

NOVELS = {
    "sherlock.txt": [
        "https://www.gutenberg.org/files/1661/1661-0.txt",
        "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
        "https://gutenberg.pglaf.org/1/6/6/1661/1661-0.txt",
    ],
    "lalka.txt": ["https://wolnelektury.pl/media/book/txt/lalka-tom-pierwszy.txt"],
}

AUTHORS = {"mickiewicz": "adam-mickiewicz", "slowacki": "juliusz-slowacki", "norwid": "cyprian-kamil-norwid"}
EXTRA = {"norwid": ["promethidion"]}
# przekłady (litewskie, angielskie) — pomijamy, chcemy tylko polski oryginał
FOREIGN = ("mickevicius", "mickievicius", "mickiewicius", "krymo-sonetai", "mickiewicz-the-tempest",
           "mickiewicz-to-", "mickiewicz-uncertainty", "slowacki-hugo", "slowacki-in-sophies",
           "slowacki-my-testament", "norwid-in-verona", "norwid-my-little-song")


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pjn-lab5-ngram/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for fname, urls in NOVELS.items():
        dst = RAW / fname
        if dst.exists() and dst.stat().st_size > 300_000:
            continue
        for u in urls:
            try:
                data = get(u)
                if len(data) > 300_000:
                    dst.write_bytes(data)
                    print("ok", fname, u)
                    break
            except Exception as e:  # noqa: BLE001
                print("fail", u, e)

    for short, slug in AUTHORS.items():
        out = RAW / "poetry" / short
        out.mkdir(parents=True, exist_ok=True)
        books = json.loads(get(f"https://wolnelektury.pl/api/authors/{slug}/kinds/liryka/books/"))
        slugs = [b["href"].rstrip("/").split("/")[-1] for b in books]
        slugs = [s for s in slugs if not s.startswith(FOREIGN)]
        # zbiory (np. "sonety-krymskie") mają osobno utwory-dzieci -> pomijamy rodzica, by nie dublować
        slugs = [s for s in slugs if not any(o.startswith(s + "-") for o in slugs)]
        slugs += EXTRA.get(short, [])
        for s in slugs:
            dst = out / f"{s}.txt"
            if dst.exists():
                continue
            try:
                dst.write_bytes(get(f"https://wolnelektury.pl/media/book/txt/{s}.txt"))
            except Exception as e:  # noqa: BLE001
                print("fail", s, e)
            time.sleep(0.2)
        print(short, len(list(out.glob("*.txt"))), "utworów")


if __name__ == "__main__":
    main()

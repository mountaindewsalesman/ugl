"""Which nouns take "a / an" when indefinite and singular, and which are said bare?

    python tools/build_countability.py data/raw [more folders or files]

The decoder writes an indefinite singular noun; English says "a house" but
"water", "information", "research", "software".  Counted in raw English text
without a parser, in one frame where a determiner is the only thing that can
stand between a preposition and its noun:

    <preposition> a / an <word> <function word or punctuation>     countable use
    <preposition> <word> <function word or punctuation>            bare use

("of a house.", "with information,", "for research and"; not "to", which is also
the infinitive marker: "to help.").  The word after the
noun must close the phrase, so a noun used as a modifier ("of water bottles")
does not count as bare.  Writes bare_share (word -> share of bare uses, words
seen at least MIN_USES times in the frame) into ugl/dictionary/wordfreq.json.gz,
which the lexicon reads (Lexicon.is_mass).
"""
import argparse
import collections
import gzip
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ugl.corpus import documents, raw_files  # noqa: E402

OUT = os.path.join(ROOT, "ugl", "dictionary", "wordfreq.json.gz")
MIN_USES = 8
# prepositions with few bare-noun idioms: "in town", "in crisis", "in reality",
# "on time", "at school", "by car" make countable nouns look bare (the decoder
# then said "visiting little farm town"); with "of with without for about from
# into through" the UD gold score is the same (71.8% vs 72.5% at 0.5) and the
# idioms are out
PREPS = set("of with without for about from into through".split())
CLOSERS = set("and or of in on at to for with by from is are was were has have had that which "
              "as than but because when while if".split()) | set(".,;:!?)")
TOKEN = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|[.,;:!?)]")


def count(texts, preps=PREPS):
    bare, art = collections.Counter(), collections.Counter()
    for text in texts:
        toks = TOKEN.findall(text)
        low = [t.lower() for t in toks]
        n = len(toks)
        for i in range(n - 2):
            if low[i] not in preps:
                continue
            j = i + 1
            had_article = low[j] in ("a", "an")
            if had_article:
                j += 1
            if j + 1 >= n:
                continue
            w = toks[j]
            if not w.isalpha() or not w.islower() or w in PREPS or w in CLOSERS or w in ("a", "an", "the"):
                continue
            if low[j + 1] not in CLOSERS:
                continue
            (art if had_article else bare)[w] += 1
    return bare, art


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--preps", default=None, help="space-separated prepositions of the frame (default PREPS)")
    ap.add_argument("--json", default=None, help="write the shares to this JSON file instead (experiments)")
    a = ap.parse_args()
    files = []
    for p in a.paths:
        files += raw_files(p) if os.path.isdir(p) else [p]
    bare, art = count((text for _, text in documents(files)), set(a.preps.split()) if a.preps else PREPS)
    share = {}
    for w in set(bare) | set(art):
        n = bare[w] + art[w]
        if n >= MIN_USES:
            share[w] = round(bare[w] / n, 3)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(share, f)
        return
    with gzip.open(OUT, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["bare_share"] = share
    data["about_bare_share"] = ("word -> share of its indefinite singular uses said without a / an, "
                                "after a preposition (tools/build_countability.py)")
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    for w in ("water", "information", "research", "software", "house", "time", "energy", "wood",
              "art", "memory", "milk", "data", "economy", "dust", "help", "review", "printing"):
        print(f"  {w:12} bare {bare[w]:6}  a/an {art[w]:6}  share {share.get(w, '-')}")
    print(f"{len(share)} words from {len(files)} files")


if __name__ == "__main__":
    main()

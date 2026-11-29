"""Count how often English words are used, for the decoder's word choice.

    python tools/build_word_freq.py      # -> ugl/dictionary/wordfreq.json.gz

A UGL concept can be said with any of the words that mean it (girl / lass,
big / large, mom / mummy).  WordNet lists them in no particular order of use,
so the decoder picks the one English uses most (ugl/lexicon.py surface()).
Counts come from two halves weighted equally, so neither register dominates:
stories (the TinyStories text in data/raw) and general text (Wikipedia,
FineWeb-Edu, news, Gutenberg, Simple Wikipedia).  Stored: lowercase word
form -> uses per million words, for the 200,000 commonest forms.  Independent
of the dictionary version (it is about English, not about UGL numbers).

Word forms carry no class, so the file also stores, for lemmas used in more
than one class, the share of each class (from data/counts.json.gz, the
dictionary build's spaCy-tagged lemma counts): "quality" is an adjective in 2
of 1,721 uses, so its count says nothing about it as an adjective.

    python tools/build_word_freq.py --shares-only   # keep the counts, redo the shares
"""
import argparse
import glob
import gzip
import json
import os
import re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "ugl", "dictionary", "wordfreq.json.gz")
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def texts(paths, limit_words):
    n = 0
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if path.endswith(".jsonl"):
                    try:
                        line = json.loads(line).get("text", "")
                    except ValueError:
                        continue
                yield line
                n += line.count(" ")
                if n >= limit_words:
                    return


def count(paths, limit_words):
    c = Counter()
    for t in texts(paths, limit_words):
        c.update(WORD.findall(t.lower()))
    return c


COUNTS = os.path.join(ROOT, "data", "counts.json.gz")


def class_shares(min_uses=5):
    """lemma -> {class: share of its uses} for lemmas tagged in two or more of
    n / v / a / r at least min_uses times in all."""
    with gzip.open(COUNTS, "rt", encoding="utf-8") as f:
        counts = json.load(f)
    by = {}
    for k, v in counts.items():
        lemma, cls = k.split("\t")
        if cls in ("n", "v", "a", "r"):
            by.setdefault(lemma.lower(), Counter())[cls] += v
    return {l: {c: round(v / sum(cs.values()), 4) for c, v in cs.items()}
            for l, cs in by.items() if len(cs) > 1 and sum(cs.values()) >= min_uses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shares-only", action="store_true", help="keep the word counts in the file; recompute class shares")
    a = ap.parse_args()
    if a.shares_only:
        with gzip.open(OUT, "rt", encoding="utf-8") as f:
            data = json.load(f)
        data["class_share"] = class_shares()
        data["about_class_share"] = "lemma -> {class: share of its uses} (data/counts.json.gz)"
        with gzip.open(OUT, "wt", encoding="utf-8") as f:
            json.dump(data, f)
        print(f"wrote {OUT}: class shares for {len(data['class_share']):,} lemmas")
        return
    stories = sorted(glob.glob(os.path.join(RAW, "tinystories*", "*.jsonl")))
    general = sorted(glob.glob(os.path.join(RAW, "dump-*.txt")) + glob.glob(os.path.join(RAW, "api-*.jsonl"))
                     + [p for s in ("fineweb-edu", "news", "gutenberg", "simplewiki")
                        for p in glob.glob(os.path.join(RAW, s, "*.jsonl"))])
    halves = [count(stories, 20_000_000), count(general, 20_000_000)]
    per_million = Counter()
    for c in halves:
        total = sum(c.values())
        for w, k in c.items():
            per_million[w] += 0.5 * k * 1e6 / total
    top = {w: round(f, 3) for w, f in per_million.most_common(200_000)}
    data = {"about": "English word form -> uses per million words (half stories, half general text); "
                     "tools/build_word_freq.py", "words": [sum(c.values()) for c in halves], "freq": top,
            "about_class_share": "lemma -> {class: share of its uses} (data/counts.json.gz)",
            "class_share": class_shares()}
    if os.path.exists(OUT):                  # tables other tools add to this file (build_countability.py)
        with gzip.open(OUT, "rt", encoding="utf-8") as f:
            old = json.load(f)
        data.update({k: v for k, v in old.items() if k not in data})
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"wrote {OUT}: {len(top):,} forms from {sum(sum(c.values()) for c in halves):,} words")


if __name__ == "__main__":
    main()

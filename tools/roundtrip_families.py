"""Group round-trip failures by the construction where the two readings part.

    python tools/roundtrip_families.py data/build/bench-tech/roundtrip-v2.txt [--show FAMILY] [--n 8]

Reads the SRC / UGL / ENG / UGL2 blocks tools/roundtrip_report.py writes, parses
UGL and UGL2 into decoder trees and walks both together.  The first place they
differ is named by the innermost clause or relation around it plus what differs
there:

    wrap(for) > core: count comps    the "for" clause's own clause lost or gained a part
    np > rels: count                  a noun phrase lost or gained a relation
    core: tok word                    same shape, another word (a sense / word choice)

so the biggest families of decoder (or encoder) bugs come out on top.
"""
import argparse
import collections
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ugl.core import RESERVED_VERBS  # noqa: E402
from ugl.decoder import NP, Core, Group, Logic, Parser, Tok, Wrap, Bare  # noqa: E402


def reserved(t):
    if isinstance(t, Tok) and t.kind == "word" and t.cls == "v" and t.idx in RESERVED_VERBS:
        return RESERVED_VERBS[t.idx][0]
    return None


def label(x):
    if isinstance(x, Core):
        name = reserved(x.verb)
        return f"core({name})" if name else "core"
    if isinstance(x, Wrap):
        return f"wrap({reserved(x.rel)})"
    if isinstance(x, Logic):
        return f"logic({reserved(x.rel)})"
    if isinstance(x, NP):
        return "np(coord)" if x.members else "np"
    if isinstance(x, Group):
        return "group"
    if isinstance(x, Bare):
        return "bare"
    return type(x).__name__.lower()


def first_diff(a, b, path, shape=False):
    """-> (path of container labels, what differs) or None when equal.
    shape: compare the structure only (any two tokens count as equal, except
    the reserved structural verbs: a "for" clause read back as an "in" one is
    a different shape)."""
    if type(a) is not type(b):
        return path, f"{label(a)} vs {label(b)}"
    if isinstance(a, Tok):
        if shape:
            ra, rb = reserved(a), reserved(b)
            return None if ra == rb else (path, f"{ra or 'word'} vs {rb or 'word'}")
        if a.raw == b.raw:
            return None
        if a.base == b.base:
            return path, "tok mods"
        return path, "tok word"
    if isinstance(a, list):
        if len(a) != len(b):
            return path, "count"
        for x, y in zip(a, b):
            d = first_diff(x, y, path, shape)
            if d:
                return d
        return None
    if dataclasses.is_dataclass(a):
        here = path + [label(a)]
        for f in dataclasses.fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(x, list) and isinstance(y, list) and len(x) != len(y):
                return here, f"count {f.name}"
            if (x is None) != (y is None):
                return here, f"{'gained' if x is None else 'lost'} {f.name}"
            d = first_diff(x, y, here, shape)
            if d:
                return d
        return None
    return None if a == b else (path, "value")


def parse_line(line):
    return Parser(line.split()).parse()


def family(ugl, ugl2):
    a, b = [l.strip() for l in ugl.split(" / ")], [l.strip() for l in ugl2.split(" / ")] if ugl2 else []
    if len(a) != len(b):
        return "lines: count"
    for x, y in zip(a, b):
        try:
            ta, tb = parse_line(x), parse_line(y)
        except Exception:      # noqa: BLE001
            return "unparsable"
        # a structural difference anywhere outranks a word difference before it
        for shape in (True, False):
            d = first_diff(ta, tb, [], shape)
            if d:
                path, what = d
                tail = " > ".join(path[-2:]) if path else "top"
                return f"{'shape' if shape else 'word'}  {tail}: {what}"
    return "same trees"


def blocks(path):
    for chunk in open(path, encoding="utf-8").read().split("\n\n"):
        rec = {}
        for line in chunk.splitlines():
            key, _, val = line.partition(" ")
            rec[key] = val.strip()
        if "SRC" in rec:
            yield rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--all", action="store_true", help="every failure, not only round-trip-only ones")
    ap.add_argument("--show", default=None, help="print examples of the families containing this text")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    fams = collections.defaultdict(list)
    for rec in blocks(a.report):
        iss = rec.get("ISS", "")
        if "round trip" not in iss or (not a.all and "|" in iss):
            continue
        fams[family(rec["UGL"], rec.get("UGL2", ""))].append(rec)
    total = sum(len(v) for v in fams.values())
    print(f"{total} round-trip failures")
    for f, recs in sorted(fams.items(), key=lambda kv: -len(kv[1]))[:a.top]:
        print(f"  {len(recs):5}  {len(recs) / total:5.1%}  {f}")
    if a.show:
        for f, recs in fams.items():
            if a.show in f:
                print(f"\n== {f}")
                for r in recs[:a.n]:
                    print(f"SRC  {r['SRC']}\nUGL  {r['UGL']}\nENG  {r['ENG']}\nUGL2 {r.get('UGL2', '')}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

"""What changed between two round-trip reports (tools/roundtrip_report.py --out)?

    python tools/roundtrip_diff.py data/build/bench-tech/roundtrip-v6.txt data/build/bench-tech/roundtrip-v7.txt --n 12

Counts the sentences whose round trip broke and the ones it fixed from the
first report to the second, and prints examples of the newly broken ones with
their family (tools/roundtrip_families.py), so a change that helps one family
and hurts another shows before it is kept.
"""
import argparse
import collections
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from roundtrip_families import blocks, family  # noqa: E402


def failures(path):
    return {r["SRC"]: r for r in blocks(path) if "round trip" in r.get("ISS", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    old, new = failures(a.before), failures(a.after)
    broke = [s for s in new if s not in old]
    fixed = [s for s in old if s not in new]
    print(f"round-trip failures {len(old)} -> {len(new)}: {len(broke)} newly broken, {len(fixed)} fixed")
    fams = collections.Counter(family(new[s]["UGL"], new[s].get("UGL2", "")) for s in broke)
    print("newly broken by family:")
    for f, k in fams.most_common(10):
        print(f"  {k:4}  {f}")
    random.Random(a.seed).shuffle(broke)
    for s in broke[:a.n]:
        r = new[s]
        print(f"\nSRC  {s}\nENG  {r['ENG']}\nUGL  {r['UGL']}\nUGL2 {r.get('UGL2', '')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

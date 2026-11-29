"""Score the pronoun resolver (ugl/coref.py) against GUM's hand-made coreference.

    python tools/eval_coref.py data/ud/en_gum-ud-dev.conllu [--show they] [--n 20] [--genres fiction,news]

GUM (in the UD release) marks every mention with its entity in the MISC column
(CorefUD format: Entity=(12-person-...  opens entity 12, "12)" closes it).  Each
document is read on its GOLD trees (so parser mistakes are not counted here),
analyzed sentence by sentence and resolved as a whole, as the encoder does.  Then
for every third-person pronoun:

  right        its antecedent is a mention of the pronoun's own gold entity
  wrong        it points at something else
  unresolved   it points at nothing although the entity was mentioned before
  false link   it points at something, but in the gold it has no earlier mention
               (pleonastic "it", a first mention)
  other        its antecedent is not a mention in the text (the title, a pair
               made from two people)

Rows per pronoun group; --show prints the wrong ones of a group with the
pronoun's sentence, the chosen antecedent and the gold one.
"""
import argparse
import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ugl  # noqa: E402
from ugl.analyze import Analyzer  # noqa: E402
from ugl.coref import ANAPHORIC, MALE_PRONOUNS, NEUTER, PERSONAL, PLURAL, REFLEXIVE, mentions, resolve  # noqa: E402
from ugl.parser.conllu import KEEP_SUBTYPES  # noqa: E402


def group(lemma):
    if lemma in REFLEXIVE:
        return "reflexive"
    if lemma in PERSONAL:
        return "he" if lemma in MALE_PRONOUNS else "she"
    if lemma in NEUTER:
        return "it"
    if lemma in PLURAL:
        return "they"
    return None


def entity_marks(value):
    """'(7-abstract-...(3-abstract-...)' -> [("open", "7"), ("open", "3"), ("close", "3")]"""
    out, i = [], 0
    while i < len(value):
        if value[i] == "(":
            j = i + 1
            while j < len(value) and value[j] not in "()":
                j += 1
            eid = value[i + 1:j].split("-")[0]
            out.append(("open", eid))
            if j < len(value) and value[j] == ")":
                out.append(("close", eid))
                j += 1
            i = j
        else:
            m = re.match(r"(\d+)\)", value[i:])
            if not m:
                break
            out.append(("close", m.group(1)))
            i += m.end()
    return out


def read_gum(path, genres=None):
    """-> list of documents {id, sents: [tokens], mentions: [(eid, sno, start, end)]}"""
    docs, doc, sent, raw = [], None, [], []
    def flush():
        nonlocal sent
        if sent and doc is not None:
            doc["sents"].append(sent)
        sent = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# newdoc id"):
                flush()
                doc = {"id": line.split("=", 1)[1].strip(), "sents": [], "marks": []}
                docs.append(doc)
                continue
            if line.startswith("#"):
                continue
            if not line:
                flush()
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:
                continue
            sent.append({"form": cols[1], "lemma": cols[2], "upos": cols[3], "xpos": cols[4],
                         "feats": cols[5], "head": int(cols[6]),
                         "deprel": cols[7].split(":")[0] if cols[7] not in KEEP_SUBTYPES else cols[7]})
            m = re.search(r"Entity=([^|]*)", cols[9])
            if m:
                doc["marks"].append((len(doc["sents"]), len(sent) - 1, entity_marks(m.group(1))))
    flush()
    if genres:
        docs = [d for d in docs if d["id"].split("_")[1] in genres]
    for d in docs:
        d["mentions"] = spans(d["marks"])
    return docs


def spans(marks):
    open_, out = collections.defaultdict(list), []
    for sno, k, ms in marks:
        for what, eid in ms:
            if what == "open":
                open_[eid].append((sno, k))
            elif open_[eid]:
                s0, k0 = open_[eid].pop()
                if s0 == sno:
                    out.append((eid, sno, k0, k))
    return out


def mention_head(sent, start, end):
    """The token of span [start, end] whose head is outside it."""
    for k in range(start, end + 1):
        h = sent[k]["head"] - 1
        if not (start <= h <= end):
            return k
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--genres", default=None, help="comma-separated GUM genres (academic, bio, fiction, news ...)")
    ap.add_argument("--show", default=None, help="print wrong / false-link cases of this group (he she it they reflexive)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cause", default=None, help="with --show: only wrong cases whose cause contains this text")
    a = ap.parse_args()
    u = ugl.load(wsd=False)
    genres = set(a.genres.split(",")) if a.genres else None
    table = collections.defaultdict(collections.Counter)
    causes = collections.defaultdict(collections.Counter)
    shown = collections.Counter()
    for path in a.files:
        for d in read_gum(path, genres):
            sents = d["sents"]
            # gold: entity ids per mention head, and each entity's mention positions
            heads = collections.defaultdict(set)
            first = {}
            for eid, sno, s, e in d["mentions"]:
                h = mention_head(sents[sno], s, e)
                heads[(sno, h)].add(eid)
                first[eid] = min(first.get(eid, (10**9, 0)), (sno, h))
            events = []
            for s in sents:
                try:
                    events.append(Analyzer(u.lexicon).sentence(s, question=s[-1]["form"] == "?"))
                except Exception:     # noqa: BLE001
                    events.append(None)
            found = []
            for i, ev in enumerate(events):
                if ev is not None:
                    mentions(ev, i, found)
            where = {id(e): sno for e, _, sno, _ in found}
            prons = [(e, sno) for e, _, sno, _ in found
                     if e.kind == "pronoun" and e.lemma in ANAPHORIC | REFLEXIVE and e.pos is not None]
            resolve(events)
            for p, sno in prons:
                g = group(p.lemma)
                gold = heads.get((sno, p.pos), set())
                earlier = {eid for eid in gold if first[eid] < (sno, p.pos)}
                ref = p.ref.root() if p.ref is not None else None
                if ref is None:
                    verdict = "unresolved" if earlier else "left alone"
                elif id(ref) not in where:
                    verdict = "other"
                else:
                    places = [(where[id(ref)], ref.pos)] + [(where.get(id(m), -1), m.pos) for m in ref.members]
                    hit = any(heads.get(pl, set()) & gold for pl in places)
                    verdict = "right" if hit else ("wrong" if earlier else "false link")
                table[g][verdict] += 1
                if verdict in ("wrong", "unresolved"):
                    # why: the nearest earlier gold mention of the pronoun's entity
                    prev = max(((s2, k) for (s2, k), ids in heads.items()
                                if ids & earlier and (s2, k) < (sno, p.pos)), default=None)
                    tok = sents[prev[0]][prev[1]]
                    sys_ent = {(where[id(e)], e.pos) for e, *_ in found if e.pos is not None}
                    if tok["upos"] in ("VERB", "AUX", "ADJ", "ADV"):
                        why = "antecedent is a clause or predicate"
                    elif sno - prev[0] > 2:
                        why = "antecedent outside the window"
                    elif prev not in sys_ent:
                        why = "antecedent is no mention in the analysis"
                    elif tok["upos"] == "PRON":
                        why = "nearest is a pronoun (chain broken earlier)"
                    else:
                        why = "a mention in reach: agreement or ranking"
                    causes[g][why] += 1
                if a.show == g and verdict in ("wrong", "false link") and shown[g] < a.n \
                        and (a.cause is None or (verdict == "wrong" and a.cause in why)):
                    shown[g] += 1
                    words = [t["form"] for t in sents[sno]]
                    words[p.pos] = f"[{words[p.pos]}]"
                    chosen = sents[where[id(ref)]][ref.pos]["form"] if ref.pos is not None else ref.lemma
                    gold_ante = [sents[s2][k]["form"] for (s2, k), ids in heads.items()
                                 if ids & earlier and (s2, k) < (sno, p.pos)]
                    print(f"{verdict:10} {d['id']} s{sno}: {' '.join(words)}\n"
                          f"           chose {chosen!r} (s{where[id(ref)]}); gold {gold_ante[-3:] or '-'}")
    cols = ["right", "wrong", "unresolved", "false link", "other", "left alone"]
    print(f"\n{'group':10}" + "".join(f"{c:>12}" for c in cols) + f"{'accuracy':>10}")
    total = collections.Counter()
    for g in ("he", "she", "it", "they", "reflexive"):
        row = table[g]
        total.update(row)
        judged = row["right"] + row["wrong"] + row["unresolved"]
        print(f"{g:10}" + "".join(f"{row[c]:12}" for c in cols) + f"{row['right'] / max(1, judged):10.1%}")
    judged = total["right"] + total["wrong"] + total["unresolved"]
    print(f"{'all':10}" + "".join(f"{total[c]:12}" for c in cols) + f"{total['right'] / max(1, judged):10.1%}")
    print()
    print("why wrong or unresolved:")
    for g in ("he", "she", "it", "they", "reflexive"):
        print(f"  {g}: " + "; ".join(f"{w} {n}" for w, n in causes[g].most_common()))
    print("accuracy = right / (right + wrong + unresolved): of the pronouns that refer back to "
          "something mentioned, how many find it")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

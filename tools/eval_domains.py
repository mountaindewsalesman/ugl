"""How well does the parser do outside the text it was trained on?

    python tools/eval_domains.py [--model PATH] [--device cuda] [--threshold 0.9]

For each held-out set (none of these were in training): attachment scores, the
share of sentences the corpus filter calls sure (every non-punctuation word's
head probability >= threshold), how many sure sentences still have a wrong head,
and how many unsure sentences were in fact entirely right (what a better
calibrated confidence would win back).  GUM dev and GENTLE are split by genre.
"""
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ugl.parser.conllu import read_conllu  # noqa: E402
from ugl.parser.model import ParserModel  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UD = os.path.join(ROOT, "data", "ud")
BASE = os.path.join(ROOT, "data", "build", "parser-en-base.npz")
TECH_GUM = {"academic", "bio", "news", "textbook", "whow"}


def with_ids(path):
    sents = list(read_conllu(path))
    with open(path, encoding="utf-8") as f:
        ids = [l.split("=", 1)[1].strip() for l in f if l.startswith("# sent_id")]
    assert len(ids) == len(sents), (path, len(ids), len(sents))
    return list(zip(ids, sents))


def sets():
    """name -> list of sentences."""
    out = {}
    out["EWT test (in domain)"] = [s for _, s in with_ids(os.path.join(UD, "en_ewt-ud-test.conllu"))]
    gum = with_ids(os.path.join(UD, "en_gum-ud-dev.conllu"))
    out["GUM dev technical (academic bio news textbook whow)"] = [s for i, s in gum if i.split("_")[1] in TECH_GUM]
    out["GUM dev other genres"] = [s for i, s in gum if i.split("_")[1] not in TECH_GUM]
    out["PUD (Wikipedia + news)"] = [s for _, s in with_ids(os.path.join(UD, "en_pud-ud-test.conllu"))]
    out["CTeTex (telecom specifications)"] = [s for _, s in with_ids(os.path.join(UD, "en_ctetex-ud-test.conllu"))]
    gentle = with_ids(os.path.join(UD, "en_gentle-ud-test.conllu"))
    by = defaultdict(list)
    for i, s in gentle:
        by[i.split("_")[1]].append(s)
    for g in sorted(by):
        out[f"GENTLE {g}"] = by[g]
    return out


def score(m, sents, th):
    tot = ua = la = 0
    sure = sure_bad = unsure_right = 0
    for s in sents:
        out = m.parse([t["form"] for t in s])
        ok_all, conf_ok = True, True
        for g, p in zip(s, out):
            tot += 1
            ua += g["head"] == p["head"]
            la += g["head"] == p["head"] and g["deprel"].split(":")[0] == p["deprel"].split(":")[0]
            if g["upos"] == "PUNCT":
                continue
            ok_all &= g["head"] == p["head"]
            conf_ok &= p["conf"] >= th
        if conf_ok:
            sure += 1
            sure_bad += not ok_all
        else:
            unsure_right += ok_all
    n = len(sents)
    return dict(n=n, uas=ua / tot, las=la / tot, sure=sure / n, sure_bad=sure_bad / max(1, sure),
                unsure_right=unsure_right / max(1, n - sure))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--only", nargs="*", default=None, help="substrings of set names to run")
    a = ap.parse_args()
    if a.device:
        from ugl.transformer import use_device
        use_device(a.device)
    m = ParserModel(a.model)
    print(f"model {os.path.basename(a.model)}, sure = every head prob >= {a.threshold}\n")
    print(f"{'set':52} {'sents':>5} {'UAS':>6} {'LAS':>6} {'sure':>6} {'sure,wrong':>10} {'unsure,right':>12}")
    for name, sents in sets().items():
        if a.only and not any(o.lower() in name.lower() for o in a.only):
            continue
        r = score(m, sents, a.threshold)
        print(f"{name:52} {r['n']:5} {r['uas']:6.1%} {r['las']:6.1%} {r['sure']:6.1%} "
              f"{r['sure_bad']:10.1%} {r['unsure_right']:12.1%}", flush=True)


if __name__ == "__main__":
    main()

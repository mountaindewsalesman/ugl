"""Universal Dependencies tree -> Event/Entity graph (see ir.py).

Input: one sentence as a list of token dicts
    {form, upos, xpos, feats, head (1-based, 0 = root), deprel}
as produced by ugl.parser (or read from a treebank).

Each UD relation is handled in exactly one place:
  clause level  nsubj nsubj:pass csubj expl aux aux:pass cop obj iobj obl* advcl
                advmod ccomp xcomp mark conj cc parataxis
  noun level    det amod nummod nmod nmod:poss compound flat appos acl acl:relcl case
"""
import re

from .ir import Attr, Entity, Event, Rel, refer

try:
    from lemminflect import getLemma
except ImportError:  # pragma: no cover
    getLemma = None

# ------------------------------------------------------------------ tables
MODALS = {"will": "f", "shall": "f", "would": "h", "can": "c", "could": "ch", "may": "m",
          "might": "mh", "must": "u", "should": "uh", "ought": "uh",
          # semi-modals, after restructure() has turned them into auxiliaries
          "have to": "u", "have got to": "u", "be able to": "c", "be going to": "f",
          "be supposed to": "uh"}
CLITIC_LEMMA = {"n't": "not", "'m": "be", "'re": "be", "'ve": "have", "'ll": "will", "wo": "will",
                "ca": "can", "sha": "shall", "gon": "go", "na": "to", "ta": "to"}
NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUM_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
                  "ninety": 90, "hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9})
DEGREE = {"very": "w", "extremely": "w", "really": "w", "highly": "w", "so": "w", "too": "w",
          "quite": "w", "more": "r", "most": "z", "less": "l", "least": "lz", "not": "x", "n't": "x"}
QUANT = {"every": "all", "each": "all", "all": "all", "most": "most", "many": "many", "few": "few"}
# standalone quantifier words that refer back ("both are smelly", "most were sold")
QUANT_PRONOUNS = {"both": "all", "all": "all", "each": "all", "most": "most", "many": "many", "few": "few"}

# preposition (case + fixed words) -> relation name
PREP = {
    "at": "at", "in": "in", "inside": "in", "within": "in", "into": "to", "on": "on", "onto": "to",
    "upon": "on", "under": "under", "below": "under", "beneath": "under", "underneath": "under",
    "above": "above", "over": "above", "near": "near", "beside": "near", "next to": "near",
    "by": "by", "between": "between", "among": "between", "amongst": "between", "around": "around",
    "round": "around", "through": "through", "throughout": "through", "via": "through",
    "across": "across", "along": "along", "behind": "behind", "from": "from", "to": "to",
    "toward": "to", "towards": "to", "with": "with", "without": "with", "for": "for",
    "about": "about", "regarding": "about", "concerning": "about", "like": "like", "unlike": "like",
    "against": "against", "despite": "despite", "in spite of": "despite", "except": "except",
    "except for": "except", "as": "as", "of": "of", "before": "before", "after": "after",
    "during": "during", "until": "until", "till": "until", "since": "since",
    "because of": "cause", "due to": "cause", "out of": "out of", "outside": "out of",
    "in front of": "in front of", "according to": "from", "instead of": "except",
    "per": "for", "than": "against", "beyond": "out of", "past": "after", "off": "from",
    "up": "above", "down": "under", "out": "out of", "away from": "from", "upon": "on",
    # multiword prepositions (UD: first word + fixed)
    "prior to": "before", "ahead of": "before", "subsequent to": "after", "following": "after",
    "along with": "with", "together with": "with", "in addition to": "with", "plus": "with",
    "apart from": "except", "aside from": "except", "rather than": "except", "other than": "except",
    "owing to": "cause", "thanks to": "cause", "close to": "near", "near to": "near",
    "such as": "like", "as for": "about", "in terms of": "about", "with respect to": "about",
    "with regard to": "about", "in relation to": "about", "on behalf of": "for",
    "in favor of": "for", "in favour of": "for", "by means of": "with", "on top of": "on",
    "across from": "across", "amid": "during", "amidst": "during", "versus": "against",
    "vs": "against", "vs.": "against", "unto": "to",
    "–": "until", "—": "until",          # a range: "February 2025 – February 2026"
}
NEGATING = {"without", "unlike"}
TIME_SENSITIVE = {"at", "in", "on"}        # become "time" when the landmark is a time
TIME_SPAN = {"over"}                       # become "during" when the landmark is a time
# subordinator -> relation name (clause form)
SUBORD = {"because": "cause", "since": "cause", "as": "cause", "if": "if",
          "unless": "if", "when": "time", "whenever": "time", "once": "after", "while": "during",
          "before": "before", "after": "after", "until": "until", "till": "until",
          "although": "but", "though": "but", "whereas": "but", "even though": "but",
          "so that": "for", "in order to": "for", "in order for": "for", "in order that": "for",
          "so as to": "for", "to": "for", "that": "for", "where": "at",
          "wherever": "at", "like": "like", "as if": "like", "than": "against", "whether": "if"}
CC = {"and": "and", "or": "or", "but": "but", "nor": "or", "yet": "but", "&": "and", "plus": "and",
      "so": "cause"}                 # "A, so B": A causes B  (logic(cause, A, B))
DEICTIC = {"here": ("n5", "d", "at"), "there": ("n5", "e", "at"), "now": ("n6", "d", "time"),
           "then": ("n6", "e", "time"), "where": ("n5", "q", "at"), "when": ("n6", "q", "time"),
           "why": ("n8", "q", "cause"), "how": ("n7", "q", "with")}
TIME_NOUN_ADV = {"today", "yesterday", "tomorrow", "tonight", "recently", "earlier", "later",
                 "soon", "ago"}
# connective adverbs: on a joined clause ("It rained, so I stayed") they say
# how the two clauses relate.  logic(name, A, B): A is the earlier clause.
CONNECTIVE = {"so": "cause", "therefore": "cause", "thus": "cause", "hence": "cause",
              "consequently": "cause", "however": "but", "nevertheless": "but", "nonetheless": "but",
              "yet": "but", "then": "after", "afterwards": "after", "otherwise": "or"}
CLAUSE_DEPS = {"nsubj", "nsubj:pass", "csubj", "csubj:pass", "expl", "aux", "aux:pass", "cop",
               "obj", "iobj", "obl", "obl:tmod", "obl:npmod", "obl:agent", "advcl", "ccomp",
               "xcomp", "mark", "parataxis", "discourse", "vocative", "dislocated", "advmod",
               "compound:prt", "conj", "cc"}


class Tok:
    __slots__ = ("i", "form", "lower", "lemma", "upos", "xpos", "feats", "head", "deprel", "kids")

    def __init__(self, i, d):
        self.i, self.form, self.lower = i, d["form"], d["form"].lower()
        self.upos, self.xpos, self.deprel = d["upos"], d["xpos"], d["deprel"]
        self.feats = dict(kv.split("=", 1) for kv in d["feats"].split("|") if "=" in kv)
        self.head = d["head"] - 1          # -1 = root
        self.kids = []
        self.lemma = d.get("lemma") or None

    def f(self, k):
        return self.feats.get(k)

    def dep(self, *names):
        return [k for k in self.kids if k.deprel in names]

    def dep1(self, *names):
        d = self.dep(*names)
        return d[0] if d else None

    def __repr__(self):
        return f"{self.form}/{self.upos}/{self.deprel}"


def lemmatize(t, toks):
    if t.lemma:
        return t.lemma
    w = t.lower
    if w in CLITIC_LEMMA:
        return CLITIC_LEMMA[w]
    if w in ("'s", "’s") and t.upos == "AUX":
        head = toks[t.head] if t.head >= 0 else None
        return "have" if head is not None and head.xpos == "VBN" and t.deprel == "aux" else "be"
    if w in ("'d", "’d"):
        head = toks[t.head] if t.head >= 0 else None
        return "have" if head is not None and head.xpos == "VBN" else "would"
    if t.upos == "PROPN":
        return t.form
    if t.upos == "ADJ" and t.f("Degree") not in ("Cmp", "Sup"):
        return w                     # lemminflect strips adjectives like verbs: leading -> "leady"
    if getLemma and t.upos in ("NOUN", "VERB", "ADJ", "ADV", "AUX"):
        r = getLemma(t.form if t.upos != "NOUN" or not t.form.isupper() else t.form, upos=t.upos)
        if r:
            return r[0].lower()
    return w


def build_tokens(sent):
    toks = [Tok(i, d) for i, d in enumerate(sent)]
    for t in toks:
        if t.head >= 0:
            toks[t.head].kids.append(t)
    for t in toks:
        t.lemma = lemmatize(t, toks)
    restructure(toks)
    return toks


KIN_NAMES = {**dict.fromkeys("Mom Mommy Mum Mummy Mama Mamma Momma Ma Grandma Granny Nana Grandmother Mother".split(), "f"),
             **dict.fromkeys("Dad Daddy Papa Pa Pop Grandpa Grandad Granddad Grandfather Father".split(), "m")}


def once_upon_a_time(v, k, own=False):
    """Is oblique k the "upon a time" of "once upon a time"?  The phrase means
    "once" (at some time in the past), which the advmod "once" already says;
    read literally it would be "on a time".  v: the verb k hangs from, or with
    own=True the word "once" itself (the parser attaches it either way)."""
    if not (k.lower == "time" and any(c.lower == "upon" for c in k.dep("case"))):
        return False
    return v.lower == "once" if own else any(a.lower == "once" for a in v.dep("advmod"))


def date_parts(t):
    """If t heads a date ("14 February 2025", "February 14, 2025",
    "February 2025", "14 February"): (literal, tokens).  Else None."""
    # (a part with its own preposition or dash is a separate phrase: "– February 2026")
    part = lambda k: k.deprel in DATE_LINKS and not k.dep("case")
    toks = [t] + [k for k in t.kids if part(k)]
    toks += [g for k in toks[1:] for g in k.kids if part(g)]
    month = [x for x in toks if x.lower.rstrip(".") in MONTHS and x.upos in ("PROPN", "NOUN", "NUM", "X")]
    nums = [x for x in toks if x.upos == "NUM" and re.fullmatch(r"\d{1,4}(st|nd|rd|th)?", x.lower)]
    if len(month) != 1 or not nums:
        return None
    day = [x for x in nums if len(re.sub(r"\D", "", x.lower)) <= 2 and 1 <= int(re.sub(r"\D", "", x.lower)) <= 31]
    year = [x for x in nums if len(x.lower) == 4 and x.lower.isdigit()]
    if len(day) > 1 or len(year) > 1 or len(day) + len(year) != len(nums):
        return None
    m = MONTHS[month[0].lower.rstrip(".")]
    lit = date_value(re.sub(r"\D", "", day[0].lower) if day else None, m, year[0].lower if year else None)
    return lit, month + nums


# ------------------------------------------------------------------ tree normalisation
def semi_modal(v):
    """'have to X', 'is able to X', 'is going to X', 'is supposed to X':
    -> (the MODALS key, the xcomp X) when v heads such a construction, else None.
    These mean what a modal means (have to = must), so they get its letter, not a verb."""
    k = next((x for x in v.dep("xcomp") if x.upos in ("VERB", "AUX")
              and any(m.lower == "to" for m in x.dep("mark"))), None)
    if k is None or v.dep("obj", "ccomp"):
        return None
    aux = {a.lemma for a in v.dep("aux", "aux:pass", "cop")}
    if v.lemma == "have" and v.upos in ("VERB", "AUX"):
        return "have to", k
    if v.lemma == "get" and v.xpos == "VBN" and "have" in aux:
        return "have got to", k
    if v.lemma == "able" and "be" in aux:
        return "be able to", k
    if v.lemma == "go" and v.xpos == "VBG" and "be" in aux:
        return "be going to", k
    if v.lemma == "suppose" and v.xpos == "VBN" and "be" in aux:
        return "be supposed to", k
    return None


def restructure(toks):
    """Rewrite constructions into the one shape the analyzer reads, so each
    meaning has one code path.  Semi-modals become auxiliaries of their verb,
    exactly as UD already attaches real modals ("must go"):
        She has to leave  ->  leave <-aux- has(lemma "have to")"""
    for v in toks:
        sm = semi_modal(v)
        if sm is None:
            continue
        key, k = sm
        # k takes v's place in the tree
        k.head, k.deprel = v.head, v.deprel
        if v.head >= 0:
            sib = toks[v.head].kids
            sib[sib.index(v)] = k
        for c in v.kids:
            if c is k:
                continue
            c.head = k.i
            if c.deprel in ("cop", "aux:pass"):          # "is (able)": carries tense; now an aux of X
                c.deprel = "aux"
            if c.deprel == "aux" and c.lemma == "have" and key == "have got to":
                c.deprel = "fixed"                       # part of the semi-modal, not perfect aspect
            k.kids.append(c)
        if k.dep("aux:pass"):
            for c in k.dep("nsubj"):
                c.deprel = "nsubj:pass"                  # "has to be told": the subject is the patient
        for m in k.dep("mark"):
            if m.lower == "to":
                m.deprel = "fixed"
        v.kids, v.head, v.deprel, v.lemma = [], k.i, "aux", key
        k.kids.append(v)
        k.kids.sort(key=lambda x: x.i)
    headline(toks)
    wh_clauses(toks)
    not_only(toks)
    intensive_reflexives(toks)


REFLEXIVES = {"myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves"}


def intensive_reflexives(toks):
    """'The war itself had ended', 'He himself built it', 'He said so himself':
    a reflexive with no preposition that is not an object only stresses who is
    meant; it is no owner ("the war's war") and no relation ("of the president").
    It is left out (as discourse, like "well")."""
    for t in toks:
        if t.lower in REFLEXIVES and t.deprel in ("nmod", "appos", "obl", "obl:npmod", "advmod") and not t.dep("case"):
            t.deprel = "discourse"


def not_only(toks):
    """'not only X but (also) Y' is "both X and Y": the "not" negates "only", not
    the clause.  Read as the preconjunction of an "and" (like "both"), so no
    negation and no "only" are said:
        The device not only measures heat but also records it
          -> the device measures heat and also records it"""
    for t in toks:
        if t.lower != "not" or t.i + 1 >= len(toks):
            continue
        only = toks[t.i + 1]
        if only.lower not in ("only", "just", "merely", "simply") or t.head < 0:
            continue
        head = toks[t.head] if only.head == t.head or only.head == t.i else None
        if head is None:
            continue
        # the "but" of a conjunct after it (of the head, or of the head's head when
        # "not only" sits on a noun: "not only heat but also light")
        but = next((cc for c in head.dep("conj") + (toks[head.head].dep("conj") if head.head >= 0 else [])
                    for cc in c.dep("cc") if cc.lower == "but" and cc.i > only.i), None)
        if but is None:
            continue
        but.lower = "and"
        for w in (t, only):
            if w.head >= 0:
                toks[w.head].kids.remove(w)
            w.head, w.deprel = head.i, "cc"
            head.kids.append(w)
        head.kids.sort(key=lambda x: x.i)


WH_ADVERBS = {"where", "when", "why", "how"}
WH_ROLES = {"obj": "ccomp", "nsubj": "csubj", "ccomp": "ccomp", "xcomp": "ccomp"}


def subtree_start(t):
    return min([t.i] + [subtree_start(k) for k in t.kids])


def wh_clauses(toks):
    """A wh adverb and the clause right after it are one indirect question, in
    the shape UD gives it (the clause is the complement, the wh word its adverb):
        examines how the brain stores memories
          how -obj-> examines, stores -advcl-> how        (the clause under "how")
          how -obj-> know,     is -ccomp-> know           (the clause beside it)
      -> stores / is -ccomp-> the verb,  how / where -advmod-> stores / is
    Parsers often make the wh word the object, which reads as a thing called
    "how" and leaves the clause hanging."""
    for w in toks:
        if w.lower not in WH_ADVERBS or w.deprel not in WH_ROLES or w.head < 0:
            continue
        head = toks[w.head]
        clause = next((c for c in w.kids if c.deprel in ("advcl", "acl:relcl", "acl", "ccomp")
                       and subtree_start(c) == w.i + 1), None)
        if clause is None:
            clause = next((c for c in head.kids if c is not w and c.deprel in ("ccomp", "advcl", "xcomp")
                           and subtree_start(c) == w.i + 1), None)
        if clause is None:
            continue
        # the clause takes the wh word's place under the verb
        if clause in w.kids:
            w.kids.remove(clause)
            head.kids.append(clause)
        else:
            clause.kids.append(w)
            head.kids.remove(w)
        clause.head, clause.deprel = head.i, WH_ROLES[w.deprel]
        for k in list(w.kids):                   # anything else on the wh word goes with it
            k.head = clause.i
            clause.kids.append(k)
        w.kids = []
        if w not in clause.kids:
            clause.kids.append(w)
            head.kids.remove(w)
        w.head, w.deprel = clause.i, "advmod"
        clause.kids.sort(key=lambda x: x.i)
        head.kids.sort(key=lambda x: x.i)


HEADLINE_LINKS = ("parataxis", "appos", "dep", "list")


def headline(toks):
    """A date heading its own sentence is that sentence's time:
        April 29, 1991 - A cyclone kills ...  ->  kills -obl:tmod-> April 29, 1991
        August 17 1960: Gabon becomes independent.
    (parsers make the date the root and the sentence a side remark of it, which
    would say "29 April 1991 is." and then the sentence)."""
    root = next((t for t in toks if t.head < 0), None)
    if root is None or date_parts(root) is None:
        return
    pred = next((k for k in root.kids if k.deprel in HEADLINE_LINKS
                 and k.dep("nsubj", "nsubj:pass", "csubj", "csubj:pass", "expl")), None)
    if pred is None:
        return
    root.kids.remove(pred)
    pred.head, pred.deprel = -1, "root"
    root.head, root.deprel = pred.i, "obl:tmod"
    for p in [k for k in root.kids if k.deprel == "punct"]:
        root.kids.remove(p)                      # the heading's dash / colon / full stop
        p.head = pred.i
        pred.kids.append(p)
    pred.kids.append(root)
    pred.kids.sort(key=lambda x: x.i)


def name_parts(t):
    """All words of the multiword name headed by t, nested ones included:
    "United" in "United Nations Security Council" hangs off "Nations"."""
    out = []
    for c in t.kids:
        if c.deprel in ("flat", "flat:name", "compound") and c.upos == "PROPN":
            out += [c] + name_parts(c)
        elif c.deprel in ("flat", "flat:name") and c.upos == "NUM" and c.i > t.i:
            out.append(c)                        # a number inside a name: "UFC 198", "Fight Night 116"
        elif c.deprel == "amod" and c.upos in ("ADJ", "PROPN") and c.form[:1].isupper() and c.i < t.i \
                and t.deprel in ("flat", "flat:name", "compound"):
            out.append(c)                        # capitalised adjective inside the name: "United"
    # "University of Michigan", "School of American Ballet", "Bank of the West":
    # a name word, then "of" (+ "the") and another name right after it, is one
    # name; read as "Michigan's University" it would be a different thing
    end = max([t.i] + [p.i for p in out])
    for c in t.kids:
        case = c.dep("case")
        if not (c.deprel == "nmod" and c.upos == "PROPN" and t.upos == "PROPN" and c.i > end
                and t.form[:1].isupper() and c.form[:1].isupper()
                and len(case) == 1 and case[0].lower == "of" and case[0].i == end + 1):
            continue
        span = name_span(c)                      # with capitalised adjectives: "American Ballet"
        dets = [d for d in c.dep("det") if d.lower == "the" and d.i == end + 2]
        if span[0].i != end + 2 + len(dets):
            continue                             # something else between "of" and the name
        out += case + dets + span
    return out


def name_span(t):
    """Every word of the name headed by t, in order: its flat / compound name
    words and capitalised adjectives inside it ("New Testament", "Riverside High
    School", "National Collegiate Athletic Association")."""
    parts = name_parts(t)
    idx = {p.i for p in parts} | {t.i}
    for p in [t] + parts:                        # a capitalised adjective right before a name word: "United"
        for c in p.dep("amod"):
            if c.form[:1].isupper() and c.i + 1 in idx and c not in parts:
                parts.append(c)
                idx.add(c.i)
    return sorted(parts + [t], key=lambda x: x.i)


def compound_chain(c):
    """c with the compound / adjective modifiers stacked on it ("glass" in
    "glass transition temperature")."""
    out = [c]
    for k in c.kids:
        if k.deprel in ("compound", "amod") and k.upos in ("NOUN", "ADJ", "PROPN", "X"):
            out += compound_chain(k)
    return out


def subtree_start(t):
    """First word of t's phrase (punctuation not counted)."""
    return min([t.i] + [subtree_start(k) for k in t.kids if k.deprel != "punct"])


# number words that English also uses as plural nouns: "tens of kilometers"
NUM_NOUNS = {"ten": 10, "hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9,
             "dozen": 12, "score": 20}
# amount words that head a noun phrase on their own ("not as much has been done")
# ("most" is left to QUANT_PRONOUNS: "most were rotten" = most of the apples)
AMOUNT = {"much": ("much", ""), "more": ("much", "r"), "less": ("much", "l"),
          "little": ("little", ""), "enough": ("enough", "")}


MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
DATE_LINKS = ("nummod", "nmod", "compound", "appos", "flat", "nmod:tmod", "obl:tmod", "nmod:npmod", "amod")


def date_value(day=None, month=None, year=None):
    """Canonical date literal: #2025-02-14, #2025-02 (no day), #--02-14 (no year)."""
    if year and day:
        return f"#{year}-{month:02d}-{int(day):02d}"
    if year:
        return f"#{year}-{month:02d}"
    return f"#--{month:02d}-{int(day):02d}"


def number_parts(t):
    """t and the number words that build it with it ("two hundred thousand")."""
    parts = [k for k in t.kids if k.deprel in ("compound", "flat", "nummod") and
             (k.upos == "NUM" or k.lower in NUM_WORDS or k.lower in NUM_NOUNS)]
    return sorted(parts + [t], key=lambda x: x.i)


def number_value(words):
    """English number words -> int, or None: "two hundred thousand" -> 200000."""
    total = cur = 0
    seen = False
    for w in (p for x in words for p in x.replace(",", "").split("-") if p):
        if w.isdigit():
            cur += int(w)
        elif w in NUM_WORDS and NUM_WORDS[w] < 100:
            cur += NUM_WORDS[w]
        elif w in ("hundred",):
            cur = (cur or 1) * 100
        elif w in NUM_WORDS or w in NUM_NOUNS:
            v = NUM_WORDS.get(w) or NUM_NOUNS[w]
            total += (cur or 1) * v
            cur = 0
        else:
            return None
        seen = True
    return total + cur if seen else None


def number_literal(t, parts=None):
    """A number (with its number-word parts) -> literal.  Digits stay as
    written ("1,500" -> #1500, "3.5" -> #3.5); words become digits."""
    parts = parts or [t]
    v = number_value([p.lemma if p.upos == "NOUN" else p.lower for p in parts])
    if v is not None:
        return "#" + str(v)
    return "#" + "_".join(p.form for p in parts).replace(",", "")


class Analyzer:
    """lexicon is used only for semantic classes (person / time) and multiword lookup."""

    def __init__(self, lexicon):
        self.lex = lexicon

    # =============================================================== entry
    def sentence(self, sent, question=False):
        self.toks = build_tokens(sent)
        self.issues = []                         # what this sentence's UGL may have wrong (see Encoder)
        for t in self.toks:
            if t.deprel in ("dep", "orphan", "reparandum", "goeswith", "list"):
                self.issues.append(f"'{t.form}' has no clear grammatical role ({t.deprel}); left out")
        self.relheads = {}                       # token index of a relative word -> its head entity
        self.sentential = set()                  # "which" standing for a whole statement (sentential_which)
        self.lifted = set()                      # dependents that modify a whole coordination (entity())
        roots = [t for t in self.toks if t.head < 0]
        if not roots:
            return None
        ev = self.clause(roots[0])
        if question and not self.main_clause_wh():
            # a yes / no question, also when a complement holds a wh word ("Do you
            # know where the key is?")
            ev.mods += "q"
        return ev

    def _has_wh(self, ev):
        return any(t.lower in ("what", "who", "whom", "which", "where", "when", "why", "how")
                   for t in self.toks)

    # =============================================================== clause
    def clause(self, v, inherit_subj=None, patient=None):
        """Build the Event headed by token v (a verb, or a nominal/adjectival predicate).
        patient: for a passive participle, the noun it describes ("a boy named Tom":
        the boy is named), set as the object before any complement reads it."""
        cop = v.dep1("cop")
        ev = Event(pred="verb", lemma=v.lemma, pos=v.i)
        passive = bool(v.dep("aux:pass", "nsubj:pass", "csubj:pass", "obl:agent"))
        if (not passive and v.xpos == "VBN" and v.deprel in ("advcl", "acl") and inherit_subj is not None
                and not v.dep("aux", "nsubj", "expl", "csubj", "obj")):
            passive = True                       # "flows if heated": the subject is what gets heated
        if patient is not None and v.xpos == "VBN" and not v.dep("aux", "nsubj", "expl", "csubj", "obj"):
            passive = True                       # "a boy named Tom", "particles released from rain"
        if v.upos == "ADJ" and cop is None:
            # "once you are finished" with "finished" read as an adjective but its
            # subject and "are" labelled passive: an adjective has no passive, so
            # it is "you are finished", not "someone is finished you"
            passive = False
        ev.passive = passive

        # ---- predicate type
        nominal = v.upos not in ("VERB", "AUX") or cop is not None
        # a verbless phrase with nothing to predicate it of: a fragment ("The man who
        # left.", "Grateful for any help").  With an inherited subject it is a
        # predicate instead ("were joyous and optimistic", "remain committed to X").
        fragment = (nominal and cop is None and inherit_subj is None
                    and not v.dep("nsubj", "nsubj:pass", "csubj", "expl"))
        if fragment:
            ev.pred, ev.lemma = "exist", "be"
            ev.subj = self.entity(v)
        elif nominal and cop is not None and v.lower in DEICTIC and DEICTIC[v.lower][1] == "q":
            # "Where is the key?", "When is the meeting?": the wh word is the
            # predicate, a place / time / way asked for: the key is at where?
            tokn, mod, rel = DEICTIC[v.lower]
            ev.pred, ev.lemma, ev.pos = "exist", "be", cop.i
            ev.rels.append(Rel(rel, Entity("reserved", tokn + (mod if self.asks(v) else "t"))))
        elif nominal:
            ev.pred, ev.lemma, ev.pos = "be", "be", (cop.i if cop is not None else v.i)
            if v.upos in ("ADJ", "ADV") or (v.upos == "VERB" and cop is not None):
                ev.pred_attrs.append(self.attr(v, predicate=True))
            elif v.dep("case") and cop is not None:
                # "John is in the house": be + relation
                ev.pred = "exist"
                ev.rels.append(self.rel_from_case(v))
            else:
                ev.obj = self.entity(v)
        elif v.lemma == "have" and not v.dep("xcomp", "ccomp"):
            ev.pred, ev.lemma = "have", "have"
        elif v.lemma == "be":
            ev.pred = "be" if v.dep("obj", "attr") else "exist"
        loose_prt = None
        if not nominal and ev.pred == "verb":
            prt = v.dep1("compound:prt")
            if prt is not None and self.lex.senses(v.lemma + " " + prt.lower, "v"):
                ev.lemma = v.lemma + " " + prt.lower           # a real phrasal verb: "look up"
            elif prt is not None:
                loose_prt = prt                                # meaning kept below: "sat on X", "came back"

        # ---- tense / aspect / mood / negation
        ev.mods += self.verb_mods(v, cop, passive)

        # ---- subject and object (a fragment's phrase is its subject already)
        agent = None if fragment else self.arguments(v, ev, nominal, passive, inherit_subj, loose_prt, patient)
        # ---- adverbials, relations, subordinate clauses, complements, coordination
        self.dependents(v, ev, agent)
        return ev

    def arguments(self, v, ev, nominal, passive, inherit_subj, loose_prt, patient=None):
        """Subject, object, indirect object and particle of clause head v.
        -> the passive agent's token (its "by" phrase is the subject, not a relation)."""
        subj = v.dep1("nsubj", "csubj", "expl")
        psubj = v.dep1("nsubj:pass", "csubj:pass")
        if subj is None and not passive and psubj is not None and psubj.deprel == "nsubj:pass":
            subj = psubj                         # a passive label on a non-passive predicate (above)
        # the agent: "by X" where X is not a time ("by 14 February" is a deadline)
        agent = next((o for o in v.dep("obl", "obl:agent")
                      if any(c.lower == "by" for c in o.dep("case")) and not self.timeish(o)), None) if passive else None
        if passive:
            if psubj is not None and psubj.deprel == "csubj:pass":
                # "it was reported that X": someone reported [that X] (the clause is what was reported)
                ev.comps.append(self.content_clause(psubj))
            else:
                ev.obj = (self.entity(psubj) if psubj is not None
                          else refer(patient) if patient is not None
                          else refer(inherit_subj) if inherit_subj is not None else ev.obj)
            ev.subj = self.entity(agent) if agent is not None else (inherit_subj and Entity("reserved", "n4")) or Entity("reserved", "n4")
        elif subj is not None and subj.deprel == "expl":
            ev.subj = None   # "there is X": X arrives as nsubj in UD, handled below
            real = v.dep1("nsubj")
            clause = v.dep1("csubj", "csubj:pass")
            if real is not None and real is not subj:
                ev.subj = self.entity(real)
            elif clause is not None:             # "it will take me a while [to read it]": the clause is the subject
                ev.subj = Entity("reserved", "n3", det="t", restrictors=[self.content_clause(clause)])
            else:
                ev.subj = Entity("reserved", "n3", det="t")
        elif subj is not None and subj.deprel == "csubj":
            ev.subj = Entity("reserved", "n3", det="t", restrictors=[self.content_clause(subj)])
        elif subj is not None:
            ev.subj = self.entity(subj)
        elif inherit_subj is not None:
            ev.subj = refer(inherit_subj)
        elif self.imperative(v):
            ev.subj = Entity("reserved", "n2")
            ev.mods += "o"
        else:
            ev.subj = Entity("reserved", "n4")
        if ev.pred in ("verb", "have", "be") and not nominal:
            objs = v.dep("obj")
            if objs:
                # a relative word ("that he dubbed ...") is the real object wherever it stands
                first = next((o for o in objs if o.i in self.relheads), objs[0])
                ev.obj = self.entity(first)
                for o in objs:
                    if o is not first:
                        # "dubbed it styrol oxide", "elected him president": the second
                        # noun says what the object is (or is called)
                        ev.comps.append(Event(pred="be", lemma="be", subj=refer(ev.obj), obj=self.entity(o)))
        if loose_prt is not None:
            rel = PREP.get(loose_prt.lower)
            if rel and ev.obj is not None:                     # "sat on the bank": a relation over the object
                ev.rels.append(Rel(rel, ev.obj))
                ev.obj = None
            else:                                              # "came back", "gave up": an adverb
                ev.manner.append(Attr(loose_prt.lower, "adj", "", loose_prt.i, adverb=True))
        io = v.dep1("iobj")
        if io is not None:
            ev.rels.append(Rel("to", self.entity(io)))
        return agent

    @staticmethod
    def imperative(v):
        """A command: no subject, base form, and no auxiliary except the "do" of
        "Do not / Don't X"."""
        aux = v.dep("aux", "aux:pass")
        do_only = all(a.lemma == "do" and a.lower in ("do", "don't") for a in aux)
        return do_only and ("Imp" in (v.f("Mood") or "") or (v.head < 0 and v.xpos == "VB"))

    def dependents(self, v, ev, agent):
        """Clause-level dependents of v, the same for verbs, predicates and fragments."""
        for k in v.kids:
            d = k.deprel
            if d == "vocative":
                # "Hello Louise": the one spoken to is Louise (its own statement)
                ev.coord.append(("and", Event(pred="be", lemma="be", subj=Entity("reserved", "n2"),
                                              obj=self.entity(k))))
            elif d == "advmod":
                self.adverbial(k, ev)
            elif d in ("obl", "obl:tmod", "obl:npmod", "obl:agent") and k is not agent:
                if once_upon_a_time(v, k):
                    continue                    # "Once upon a time": the "once" says it all
                ev.rels.append(self.rel_from_case(k))
            elif d == "advcl" and self.unmarked(k):
                # "..., observing X": English states no relation (time? cause? manner?),
                # so UGL states none either: the two clauses are simply joined
                sub = self.clause(k, inherit_subj=ev.subj)
                if not set(sub.mods) & set("pf"):          # a participle has no tense of its own
                    sub.mods += "".join(c for c in ev.mods if c in "pf")
                ev.coord.append(("and", sub))
            elif d == "advcl" and self.marker(k) in ("instead of", "rather than"):
                # "Instead of waiting, the team tested it" = the team tested it and did
                # not wait (the relation table has no "instead"; except is not it)
                sub = self.clause(k, inherit_subj=ev.subj)
                if "x" not in sub.mods:
                    sub.mods += "x"
                if not set(sub.mods) & set("pfhcmu"):        # "waiting" has no tense: the main one's
                    sub.mods += "".join(c for c in ev.mods if c in "pfhcmu")
                ev.coord.append(("and", sub))
            elif d == "advcl" and self.marker(k).startswith("whether"):
                # "Whether or not it rains, the test will run": Y if X or not X (Y in
                # any case), not "if it rains" alone; "whether X or Y, Z" is Z if X or Y
                sub = self.clause(k)
                if not any(link == "or" for link, _ in sub.coord):
                    neg = self.clause(k)
                    neg.mods = neg.mods.replace("x", "") if "x" in neg.mods else neg.mods + "x"
                    neg.coord = []
                    sub.coord.append(("or", neg))
                ev.rels.append(Rel("if", sub))
            elif d in ("acl", "ccomp", "advcl") and v.upos in ("ADJ", "ADV") \
                    and any(a.lower == "so" for a in v.dep("advmod")) \
                    and any(m.lower == "that" for m in k.dep("mark")) and k.dep("nsubj", "nsubj:pass", "expl"):
                # "The water was so hot that the glass cracked": it was very hot, and
                # that caused the cracking ("A, so B"); the clause was dropped
                ev.coord.append(("cause", self.clause(k)))
            elif d in ("advcl", "acl:relcl", "acl") and self.sentential_which(k) is not None:
                # "The test failed, which means that the design is wrong": "which"
                # stands for the whole statement before it -> "..., and that means ..."
                self.sentential.add(self.sentential_which(k).i)
                ev.coord.append(("and", self.clause(k)))
            elif d == "advcl" and self.marker(k) == "so":
                # "A so B": A (the main clause) causes B
                ev.coord.append(("cause", self.clause(k, inherit_subj=ev.subj)))
            elif d == "advcl":
                ev.rels.append(self.subordinate(k, ev))
            elif d in ("ccomp", "xcomp"):
                ev.comps.append(self.complement(k, ev))
        # ---- coordination
        for k in v.dep("conj"):
            if k.upos in ("VERB", "AUX", "ADJ") or k.dep("nsubj", "nsubj:pass", "cop"):
                shared = not k.dep("aux", "aux:pass", "cop", "nsubj", "nsubj:pass") and k.xpos not in ("VBD", "VBZ", "VBP")
                if shared and ev.passive and k.xpos == "VBN" and ev.obj is not None:
                    # "may not be published, broadcast or rewritten": the conjuncts are
                    # passive too, of the same patient (the material is broadcast)
                    sub = self.clause(k, patient=ev.obj)
                else:
                    sub = self.clause(k, inherit_subj=ev.subj)
                link = self.link(k)
                if any(c.lower in ("rather", "instead") for c in k.dep("cc")) and "x" not in sub.mods:
                    # "repaired the pump rather than replacing it": and did not replace it
                    sub.mods += "x"
                if shared and not set(sub.mods) & set("pfhcmu"):
                    sub.mods += "".join(c for c in ev.mods if c in "pfhcmu")
                if shared and "x" in ev.mods and "x" not in sub.mods:
                    # the conjuncts share the negation ("may not be published or
                    # broadcast"); not (A or B) is not A and not B
                    sub.mods += "x"
                    if link == "or":
                        link = "and"
                ev.coord.append((link, sub))
        for k in v.dep("parataxis"):
            # a loosely attached clause or phrase is its own statement; a verbless
            # one ("..., a lesson I learned") is a fragment: there is such a thing
            if k.upos != "PUNCT":
                ev.coord.append((self.link(k), self.clause(k)))

    def verb_mods(self, v, cop, passive):
        m = ""
        auxes = v.dep("aux", "aux:pass") + ([cop] if cop is not None else [])
        # tense sits on the first word of the verb group: the auxiliary if there is one
        finite = sorted(auxes, key=lambda t: t.i)[:1] or [v]
        for a in v.dep("aux", "aux:pass"):
            l = a.lemma
            if l in MODALS:
                m += MODALS[l]
            elif l == "have" and v.xpos == "VBN":
                m += "k"
            elif l == "be" and v.xpos == "VBG" and a.deprel == "aux":
                m += "g"
        if any(a.lemma == "go" and v.xpos == "VB" for a in v.dep("aux")):
            m += "f"
        # past: the tag or the features say so (the parser's two heads can disagree:
        # "the cars left" tagged VBN but VerbForm=Fin, Tense=Past)
        if any(t.f("Tense") == "Past" and (t.xpos == "VBD" or t.f("VerbForm") == "Fin")
               and t.f("VerbForm") in (None, "Fin") for t in finite):
            m += "p"
        if any(k.lower in ("not", "n't", "never") for k in v.dep("advmod")):
            m += "x"
        return m

    def adverbial(self, k, ev):
        w = k.lower
        head = self.toks[k.head] if k.head >= 0 else None
        if w in CONNECTIVE and head is not None and head.deprel in ("conj", "parataxis"):
            return                                     # used as the clause link (see link())
        if w in ("not", "n't", "never"):
            return                                     # handled in verb_mods
        if w in DEGREE and head is not None and head.upos in ("ADJ", "ADV"):
            # "is more beautiful", "felt very happy", "looked very nice": a degree
            # letter on the adjective predicate (attr), not also an adverb of the clause
            return
        if k.i in self.relheads and w in DEICTIC:     # "the place where I live": at <the place>
            ev.rels.append(Rel(DEICTIC[w][2], refer(self.relheads[k.i])))
            return
        if w in DEICTIC:
            if k.head >= 0 and self.toks[k.head].deprel in ("advcl", "acl:relcl") and DEICTIC[w][1] == "q":
                return                                 # subordinator ("when he left"), used by parent
            tokn, mod, rel = DEICTIC[w]
            if mod == "q" and not self.asks(k):
                mod = "t"                              # "the city where X" = the place at which X
            ev.rels.append(Rel(rel, Entity("reserved", tokn + mod)))
            return
        if w in TIME_NOUN_ADV and self.lex.senses(w, "n"):
            ev.rels.append(Rel("time", Entity("lex", w, pos=k.i)))
            return
        if w == "ago" and k.dep("obl", "nmod", "obl:npmod"):
            # "closed four years ago": the time is "four years ago", one phrase; "ago"
            # is said with the amount of time, not as a separate adverb of the clause
            for o in k.dep("obl", "nmod", "obl:npmod"):
                r = self.rel_from_case(o)
                r.rel = "time"
                r.landmark.attrs.append(Attr("ago", "adj", "", k.i))
                ev.rels.append(r)
            return
        for o in k.dep("obl", "nmod", "obl:npmod"):     # "away [from the stock]"
            if not once_upon_a_time(k, o, own=True):
                ev.rels.append(self.rel_from_case(o))
        if w == "too" and head is not None and head.upos in ("VERB", "AUX"):
            # "Sam had dirty toys too": also (on an adjective it is excess: "too hot")
            ev.manner.append(Attr("also", "adj", "", k.i, adverb=True))
            return
        if w in ("all", "both", "each") and ev.subj is not None and not ev.subj.quant:
            ev.subj.quant = "all"                      # floating quantifier: "the dogs all barked"
            return
        if w == "so":
            # "So, Tim went outside": a connective (handled by link()); "so happy" is a
            # degree word on the adjective (above).  Neither is an adverb of the clause.
            return
        # "only", "still", "even", "already", "also", "just", "then" carry meaning
        # ("can only see" is not "can see"): ordinary adverbs of the clause
        ev.manner.append(self.attr(k))

    @staticmethod
    def sentential_which(k):
        """The "which" of a relative clause on a clause (not on a noun): "..., which
        means that X", "..., which made it worse".  None when k is anything else."""
        if k.dep("mark"):
            return None
        return next((c for c in k.kids if c.lower == "which" and c.deprel in ("nsubj", "nsubj:pass", "obj")
                     and c.i < k.i), None)

    def asks(self, t):
        """Is wh-word t a question word?  In the main clause it is ("Where is the
        key?"), and in a complement clause too: "I know where the key is" and
        "they asked what to do" hold an indirect question, which UGL keeps as a
        question (n5q, n3q) inside the complement.  Not in a relative or adverbial
        clause ("the house where I live", "when he left") and not at the head of a
        free relative ("do what I want" = the thing that I want)."""
        if t.dep("acl:relcl", "acl"):
            return False
        seen = set()
        while t.head >= 0 and t.i not in seen:
            seen.add(t.i)
            if t.deprel in ("ccomp", "csubj", "csubj:pass", "xcomp"):
                return True
            if t.deprel in ("advcl", "acl", "acl:relcl"):
                return False
            t = self.toks[t.head]
        return True

    def main_clause_wh(self):
        """A wh question word of the main clause itself (not of a complement)."""
        for t in self.toks:
            if t.lower in ("what", "who", "whom", "which", "where", "when", "why", "how") and self.asks(t):
                k, seen = t, set()
                while k.head >= 0 and k.i not in seen and k.deprel not in self.EMBEDDED:
                    seen.add(k.i)
                    k = self.toks[k.head]
                if k.head < 0:
                    return True
        return False

    EMBEDDED = {"ccomp", "xcomp", "advcl", "acl", "acl:relcl", "csubj", "csubj:pass"}

    def embedded(self, t):
        """Is token t inside a subordinate / complement clause?"""
        seen = set()
        while t.head >= 0 and t.i not in seen:
            seen.add(t.i)
            if t.deprel in self.EMBEDDED:
                return True
            t = self.toks[t.head]
        return False

    def rel_from_case(self, k):
        """obl / nmod with its case marker -> Rel(relation, landmark)."""
        # the case relation makes a word a preposition, whatever its tag ("prior to": prior/ADJ);
        # the possessive 's is case-marked too but is not a preposition
        case = [c for c in k.dep("case") if c.lower not in ("'s", "’s", "'")]
        words = []
        for c in case:
            words.append(c.lower)
            words += [f.lower for f in c.dep("fixed")]
        prep = " ".join(words)
        land = self.entity(k)
        if not prep:
            if k.deprel in ("obl:tmod", "nmod:tmod") or self.is_time(k, land):
                rel = "time"
            elif k.deprel == "nmod" and self.after_comma(k):
                rel = "in"                       # "Paris, France": a place inside the next one
            else:
                rel = "of"
            return Rel(rel, land)
        rel = PREP.get(prep) or PREP.get(words[0])
        if rel is None:
            self.issues.append(f"preposition '{prep}' not in the relation table; read as 'of'")
            rel = "of"
        if rel in TIME_SENSITIVE and self.is_time(k, land):
            rel = "time"
        elif prep in TIME_SPAN and land.kind != "num" and self.is_time(k, land):
            rel = "during"                       # "over the years": throughout, not above
        return Rel(rel, land, neg=prep in NEGATING)

    def date_parts(self, t):
        return date_parts(t)

    def timeish(self, t):
        """Does token t head a time expression (a number, a date, a time noun)?"""
        if t.upos == "NUM" or self.date_parts(t) is not None:
            return True
        return self.lex.in_class(t.lemma, "time") or self.lex.in_class(t.lower, "time")

    def is_time(self, k, ent):
        if ent.kind == "num":
            return True
        if ent.kind == "lex":
            return self.lex.in_class(ent.lemma, "time")
        if ent.kind == "name":
            return self.lex.in_class(ent.lemma.lower(), "time")
        return False

    @staticmethod
    def link(k):
        """How a joined clause k relates to the previous one: its connective adverb
        ("so" = cause, "then" = after), else its conjunction, else and.
        logic "after" with A = earlier clause reads "B after A" = "A, then B"."""
        for a in k.dep("advmod"):
            if a.lower in CONNECTIVE:
                return CONNECTIVE[a.lower]
        cc = k.dep1("cc")
        return CC.get(cc.lower if cc is not None else "and", "and")

    @staticmethod
    def unmarked(k):
        """An adverbial clause with no subordinator and no wh-word: a bare
        participle or verbless phrase ("Running, he fell")."""
        return (not k.dep("mark") and k.upos in ("VERB", "AUX") and k.xpos in ("VBG", "VBN")
                and not any(a.lower in ("when", "where", "while", "whenever") for a in k.dep("advmod")))

    @staticmethod
    def marker(k):
        return " ".join(w for m in k.dep("mark") for w in [m.lower] + [f.lower for f in m.dep("fixed")])

    def subordinate(self, k, main):
        """advcl -> clause-form relation: Rel(name, Event)."""
        marks = k.dep("mark")
        words = []
        for m in marks:
            words.append(m.lower)
            words += [f.lower for f in m.dep("fixed")]
        if len(words) > 1 and words[-1] == "to":
            # "in order for the system to work": the infinitive's "to" is no part
            # of the subordinator ("in order for")
            words = words[:-1]
        if not words:
            wh = next((a for a in k.dep("advmod") if a.lower in ("when", "where", "while", "whenever")), None)
            if wh is not None:
                words = [wh.lower]
        key = " ".join(words)
        finite = bool(k.dep("nsubj", "nsubj:pass", "expl", "csubj"))
        if key == "as" and not finite:
            rel = "as"                     # "shown as extending", "known as X": in the role of, not because
        elif words:
            rel = SUBORD.get(key) or SUBORD.get(words[0]) or PREP.get(key) or PREP.get(words[0])
            if rel is None:
                self.issues.append(f"subordinator '{key}' not in the relation table; read as 'of'")
                rel = "of"
        else:
            rel = "time"                               # bare participial clause: "Running, he fell"
        # the clause's understood subject is the main clause's surface subject
        # ("It was shown as extending": it extends)
        surface = main.obj if main.passive and main.obj is not None else main.subj
        if key in ("as", "than") and not finite and k.xpos == "VBN" and not k.dep("aux", "aux:pass"):
            # "as shown in the table", "better than expected": what is shown or
            # expected is the statement itself, not the main clause's subject (the
            # error is not shown): as someone shows in the table
            sub = self.clause(k)
        else:
            sub = self.clause(k, inherit_subj=surface)
        if key == "unless":
            sub.mods += "x"
        # "without paying" = with + not, as for the preposition ("without a word")
        return Rel(rel, sub, neg=bool(words) and (key in NEGATING or words[0] in NEGATING))

    def complement(self, k, main):
        if k.deprel == "xcomp":
            # "made him happy", "seems happy", "elected him president", "remain
            # committed to X": a predicate of the controller, with all its dependents
            ctrl = main.obj if main.obj is not None else main.subj
            return self.clause(k, inherit_subj=ctrl)
        return self.content_clause(k)

    def content_clause(self, k):
        """A clause that is a complement or a subject ("that X", "whether X", "to
        do X").  "asked whether the test changed anything", "it is not clear
        whether the drug works": an indirect yes / no question, the question
        letter on the clause's verb (not "asked that ...")."""
        sub = self.clause(k)
        if any(m.lower in ("whether", "if") for m in k.dep("mark")) and "q" not in sub.mods:
            sub.mods += "q"
        return sub

    # =============================================================== nouns
    def participle_only(self, c):
        """'shared', 'involved', 'searching': an -ed / -ing modifier that the
        dictionary knows only as a verb is said as a participle clause."""
        if c.upos == "VERB":
            return not self.lex.senses(c.lower, "a")
        if c.upos == "ADJ" and c.lower.endswith(("ed", "ing")) and not self.lex.senses(c.lower, "a"):
            v = getLemma(c.form, upos="VERB")[0].lower() if getLemma else c.lower
            if self.lex.senses(v, "v"):
                c.lemma, c.xpos = v, ("VBN" if c.lower.endswith("ed") else "VBG")
                return True
        return False

    def attr(self, t, predicate=False):
        """predicate: t heads its clause ("were not present"); its "not" is the
        clause's negation (verb_mods), so it must not negate the adjective too."""
        mods = ""
        deg = t.f("Degree")
        if t.lemma and t.lemma.lower() == t.lower:
            # the comparison is the word's own meaning ("later" = subsequently),
            # not an ending taken off it ("faster" = fast + r)
            deg = None
        if deg == "Cmp":
            mods += "r"
        elif deg == "Sup":
            mods += "z"
        for a in t.dep("advmod"):
            if predicate and a.lower in ("not", "n't", "never"):
                continue
            mods += DEGREE.get(a.lower, "")
        lemma = t.lemma
        if t.upos == "VERB":       # participle as adjective: try the surface form first
            lemma = t.lower if self.lex.senses(t.lower, "a") else t.lemma
        return Attr(lemma, "adj", mods, t.i, adverb=t.upos == "ADV")

    def modifiers(self, c, tags, member):
        """The modifiers c contributes to its noun.  Coordinated with "and" / "or"
        ("red and blue cars", "cell and car numbers", "two or three days") they are
        one group, so nothing is distributed and both readings survive (SPEC 5).
        Without a conjunction ("a big, shiny car") the adjectives simply stack."""
        conj = [k for k in c.dep("conj") if k.upos in tags and not k.dep("nsubj", "cop")]
        cc = next((g for k in conj for g in k.dep("cc")), None)
        if conj and cc is not None:
            return [Attr("", "coord", group=[member(c)] + [member(k) for k in conj],
                         logic="or" if CC.get(cc.lower) == "or" else "and")]
        return [a for k in [c] + conj for a in member(k)]

    @staticmethod
    def compound_attrs(c):
        """A compound modifier: a name, a number, or a noun with its own compounds
        before it (glass -> transition -> temperature)."""
        if c.upos == "PROPN":                    # the whole name: "New Testament manuscripts"
            span = name_span(c)
            return [Attr(" ".join(x.form for x in span), "name", "", c.i, parts=[x.i for x in span])]
        if c.upos == "NUM":
            return [Attr(number_literal(c), "num", "", c.i)]
        return [Attr(k.lemma, "noun" if k.upos != "ADJ" else "adj", "", k.i)
                for k in sorted(compound_chain(c), key=lambda x: x.i)]

    LIFT = ("acl:relcl", "acl", "nmod", "appos")

    def shared_modifiers(self, t):
        """Dependents of the first conjunct that come after the last one: in
        "a writer and activist who served ..." UD hangs "who served" on "writer",
        but it is said of both (SPEC rule 13)."""
        conj = [c for c in t.dep("conj") if c.upos in ("NOUN", "PROPN", "PRON", "NUM") and not c.dep("cop", "nsubj")]
        if not conj:
            return []
        last = max(c.i for c in conj)
        return [k for k in t.kids if k.i > last and k.deprel in self.LIFT]

    def entity(self, t):
        late = self.shared_modifiers(t)
        self.lifted |= {id(k) for k in late}
        e = self.coordinate(t, self.head_entity(t))
        if late:
            self.lifted -= {id(k) for k in late}
            # the group itself takes them (its re-mention is the gap of "who served")
            self.np_mods(t, e, skip={id(k) for k in t.kids if k not in late})
        return e

    def coordinate(self, t, e):
        """'X and Y': a coordination node around X; X keeps its identity, so its
        own relative clauses still refer to X alone."""
        conj = [c for c in t.dep("conj") if c.upos in ("NOUN", "PROPN", "PRON", "NUM") and not c.dep("cop", "nsubj")]
        if not conj:
            return e
        cc = next((g for c in conj for g in c.dep("cc")), None)
        members = [e] + [self.head_entity(c) for c in conj]
        for m in members[1:]:
            # "the involvement and cooperation": a conjunct with no determiner of its
            # own shares the first one's definite / demonstrative determiner
            if m.kind == "lex" and not m.det and not m.quant and e.det:
                m.det = e.det
        return Entity("coord", members=members, logic=CC.get(cc.lower if cc else "and", "and"), pos=e.pos)

    QUANT_OF = {"all": "all", "each": "all", "both": "all", "every": "all", "most": "most",
                "many": "many", "few": "few"}

    def head_entity(self, t):
        # "all/most/many of X": the quantifier ranges over X, whatever tag the parser gave the word
        of = next((c for c in t.dep("nmod", "obl") if any(k.lower == "of" for k in c.dep("case"))), None)
        dp = self.date_parts(t)
        if dp is not None:                           # one canonical time literal for a date
            lit, used = dp
            e = Entity("num", lit, pos=t.i, parts=[x.i for x in used])
            self.np_mods(t, e, skip=set(id(x) for x in used))
            return e
        if t.lower in self.QUANT_OF and of is not None:
            inner = self.entity(of)
            inner.quant = self.QUANT_OF[t.lower]
            return inner
        if t.lemma in NUM_NOUNS and t.upos == "NOUN":
            # "tens of kilometers": the counted thing, with a count in tens
            lit = number_literal(t, number_parts(t)) + ("s" if t.f("Number") == "Plur" else "")
            if of is not None:
                inner = self.entity(of)
                inner.count = lit
                inner.parts += [t.i] + [p.i for p in number_parts(t)]
                return inner
            return Entity("reserved", "n3", plural=True, count=lit, pos=t.i, parts=[p.i for p in number_parts(t)])
        # a quantity word standing as a noun phrase by itself, whatever tag it got
        alone = (t.upos in ("ADJ", "ADV", "PRON", "DET", "NOUN") and t.deprel not in ("amod", "advmod", "det")
                 and not t.dep("nsubj", "cop", "det"))
        if t.lower in QUANT_PRONOUNS and alone:      # "most were rotten", "many came"
            return self.pronoun(t)
        if t.lower in AMOUNT and alone:
            # "not as much has been done": an amount
            word, mods = AMOUNT[t.lower]
            a = self.attr(t)
            return Entity("reserved", "n9", attrs=[Attr(word, "adj", mods + a.mods, t.i)], pos=t.i)
        if t.upos == "PRON" or (t.upos == "DET" and t.deprel not in ("det",)):
            e = self.pronoun(t)
            if e.kind == "reserved":                   # "someone who can help", "something new"
                self.np_mods(t, e)
            return e
        if t.form in self.lex.symbols:                # a unit symbol: its senses come from the dictionary
            senses = self.lex.symbols[t.form]
            e = Entity("lex", senses[0].rsplit(".", 2)[0].replace("_", " "), pos=t.i, senses=list(senses))
            self.np_mods(t, e)
            return e
        if t.upos == "NUM" or (t.xpos == "CD"):
            parts = number_parts(t)
            e = Entity("num", number_literal(t, parts), pos=t.i, parts=[p.i for p in parts])
            self.np_mods(t, e, skip=set(id(p) for p in parts))
            return e
        if t.form in KIN_NAMES and not t.dep("det", "nmod:poss"):
            # "Mom said", "No, Dad": a kinship word used as the person's name means
            # that one person ("a mom" would be anyone's mother)
            e = Entity("name", t.form, pos=t.i, is_person=True, animate=True, gender=KIN_NAMES[t.form])
            self.np_mods(t, e)
            return e
        if t.upos == "PROPN":
            span = name_span(t)
            parts = [x for x in span if x is not t]
            text = " ".join(x.form for x in span)
            known = self.lex.name_is_person(text)
            e = Entity("name", text, pos=t.i, is_person=bool(known), animate=known,
                       parts=[x.i for x in span])
            self.np_mods(t, e, skip=set(id(p) for p in parts))
            return e
        if not self.lex.senses(t.lemma, "n") and not self.lex.senses(t.lower, "n") \
                and (self.lex.senses(t.lemma, "a") or self.lex.senses(t.lower, "a")) and t.upos != "VERB":
            # an adjective standing for a noun phrase ("others", "several of", "optimistic"):
            # things that are <adjective>
            word = t.lemma if self.lex.senses(t.lemma, "a") else t.lower
            if of is not None:                   # "several of his writings": those writings, several
                inner = self.entity(of)
                inner.attrs.append(Attr(word, "adj", "", t.i))
                inner.parts.append(t.i)
                return inner
            e = Entity("reserved", "n3", plural=t.f("Number") == "Plur" or t.lower.endswith("s"), pos=t.i,
                       attrs=[Attr(word, "adj", "", t.i)])
            self.np_mods(t, e)
            return e
        if t.upos == "NOUN" and not t.dep("compound") and (
                t.lower in ("thing", "things") or t.lower in ("person", "persons")
                or (t.lower == "people" and t.f("Number") != "Sing")):
            # one concept, one token: "thing" and "person" / "people" are the reserved
            # nouns n3 and n4 (the decoder says n3s "things", n4s "people"); "a people"
            # (a nation) stays the dictionary's word
            person = t.lower in ("person", "persons", "people")
            # (marked as said with the noun, which a pronoun can refer back to, unlike
            # "someone" / "something": ugl/coref.py general())
            e = Entity("reserved", "n4" if person else "n3", pos=t.i, plural=t.lower in ("things", "persons", "people"),
                       is_person=person, animate=None if person else False)
            self.np_mods(t, e)
            return e
        e = Entity("lex", t.lemma, pos=t.i)
        if t.xpos == "VBG" or t.upos == "VERB":
            e.cls = "nv"
        e.plural = t.f("Number") == "Plur"
        # multiword noun ("ice cream") before treating compounds as attributes
        comps = [c for c in t.dep("compound") if c.i < t.i and c.upos == "NOUN"]
        skip = set()
        if comps:
            joined = " ".join([c.lemma for c in comps] + [t.lemma])
            if self.lex.senses(joined, "n"):
                e.lemma, skip = joined, set(id(c) for c in comps)
                e.parts = [c.i for c in comps]
        e.is_person = self.lex.in_class(e.lemma, "person")
        self.np_mods(t, e, skip)
        return e

    def pronoun(self, t):
        e = self._pronoun(t)
        if e.pos is None and e.ref is None:
            e.pos = t.i                          # where it was said (coverage, source spans)
        return e

    def _pronoun(self, t):
        w, pt = t.lower, t.f("PronType")
        person = t.f("Person")
        plural = t.f("Number") == "Plur"
        if t.i in self.sentential:
            return Entity("reserved", "n3", det="e", pos=t.i)   # "..., which means X": that means X
        if t.i in self.relheads:
            return refer(self.relheads[t.i])       # relative pronoun = its head noun
        if w in ("what", "who", "whom", "whatever", "whoever") and t.dep("acl:relcl"):
            # a free relative: "do what I want", "what he said was true" = the thing
            # (the person) that ...; its relative clause is read by np_mods
            return Entity("reserved", "n4" if w in ("who", "whom", "whoever") else "n3", det="t", pos=t.i)
        if pt == "Rel":
            e = Entity("pronoun", w, pos=t.i)      # free relative without a head
            e.person = 3
            return e
        if person == "1":
            return Entity("reserved", "n1", plural=plural)
        if person == "2":
            return Entity("reserved", "n2")
        if pt == "Int" or w in ("what", "who", "whom", "which"):
            tokn = "n4" if w in ("who", "whom") else "n3"
            if not self.asks(t):                       # "do what I want" = the thing that I want
                return Entity("reserved", tokn, det="t", pos=t.i)
            return Entity("reserved", tokn, question=True)
        if pt == "Dem" or w in ("this", "that", "these", "those"):
            return Entity("reserved", "n3", det="d" if w in ("this", "these") else "e", plural=w in ("these", "those"))
        if w in ("something", "anything"):
            return Entity("reserved", "n3")
        if w in ("someone", "somebody", "anyone", "anybody"):
            return Entity("reserved", "n4")
        if w in ("nothing", "none"):
            return Entity("reserved", "n3", neg=True)
        if w in ("nobody", "noone", "no-one"):
            return Entity("reserved", "n4", neg=True)
        if w in QUANT_PRONOUNS:
            # "...cats and dogs because both are smelly": coreference finds what
            # "both" ranges over; unresolved, it falls back to "all things"
            return Entity("pronoun", w, pos=t.i, person=3, plural=True, quant=QUANT_PRONOUNS[w])
        if w in ("everything", "everyone", "everybody"):
            return Entity("reserved", "n4" if w.startswith("every") and w != "everything" else "n3", quant="all")
        if w in ("most", "many", "few"):               # "most of these wars": quantifier over the of-phrase
            return Entity("reserved", "n3", quant=QUANT[w])
        # third-person personal / possessive / reflexive: coreference decides
        e = Entity("pronoun", w, pos=t.i, person=3, plural=plural, gender=t.f("Gender"))
        return e

    def np_mods(self, t, e, skip=()):
        for c in t.kids:
            if id(c) in skip or (id(c) in self.lifted and e.kind != "coord"):
                continue
            d = c.deprel
            if d in ("det", "det:predet"):
                w = c.lower
                if w == "the":
                    e.det = "t"
                elif w in ("this", "these"):
                    e.det = "d"
                elif w in ("that", "those"):
                    e.det = "e"
                elif w == "no":
                    e.neg = True
                elif w in ("which", "what"):
                    e.question = True
                elif w in QUANT:
                    e.quant = QUANT[w]
                elif c.f("Poss") == "Yes" or c.upos == "PRON":
                    e.possessor = self.pronoun(c)
                    e.det = e.det or "t"               # "his book" is a definite book
                elif w in ("another", "other"):
                    e.attrs.append(Attr("other", "adj", "", c.i))
            elif d == "amod" and c.lower in ("many", "few", "most") and not e.quant and not c.dep("advmod", "conj") \
                    and not any(x.lower in ("a", "an", "the") for x in t.dep("det")):
                # "many things" is "many of the things" without "of": the quantifier,
                # whatever the tag ("a few" = some, and "the few" a known group, stay)
                e.quant = QUANT[c.lower]
                e.parts.append(c.i)                  # said (the coverage check counts it)
            elif d == "amod" and c.lower == "few" and any(x.lower == "a" for x in t.dep("det")):
                # "a few people came" = several came; "few came" = not many (the
                # opposite): "a few" is said as "several", not as "few" without its "a"
                e.attrs.append(Attr("several", "adj", "", c.i))
            elif d == "amod":
                if self.participle_only(c):
                    e.restrictors.append(self.participle(c, e))
                elif c.dep("obl", "xcomp", "ccomp", "advcl", "obj"):
                    # "issues related to your area": the adjective has its own
                    # complements, so it is a clause about the head
                    e.restrictors.append(self.clause(c, inherit_subj=e))
                else:                                # "red and blue cars": one modifier group
                    e.attrs += self.modifiers(c, ("ADJ", "VERB"), lambda k: [self.attr(k)])
            elif d == "nummod":
                for a in c.dep("advmod"):              # "about 100", "nearly 50": kept as an adverb
                    e.attrs.append(self.attr(a))
                end = self.range_end(c)
                if end is not None:                    # "40–60 days": a range is a group joined by "to"
                    num = lambda k: [Attr(number_literal(k, number_parts(k)), "num", "", k.i,
                                          parts=[p.i for p in number_parts(k)])]
                    e.attrs.append(Attr("", "coord", group=[num(c), num(end)], logic="to"))
                    continue
                group = self.modifiers(c, ("NUM",), lambda k: [Attr(number_literal(k, number_parts(k)), "num", "", k.i)])
                if group[0].kind == "coord":           # "two or three days"
                    e.attrs += group
                else:
                    e.count = number_literal(c, number_parts(c))
                    e.parts += [c.i] + [p.i for p in number_parts(c)]   # said: the coverage check sees it
            elif d == "compound" and c.upos == "NOUN" and c.dep("nummod") and not c.dep("conj"):
                # "a 2-year contract" = a contract of 2 years (one spelling for both)
                counted = self.head_entity(c)
                counted.plural = counted.count not in (None, "#1")
                if e.possessor is None:
                    e.possessor = counted
                else:
                    e.restrictors.append(Event(pred="exist", subj=refer(e), rels=[Rel("of", counted)]))
            elif d == "compound":
                if c.upos in ("PROPN", "NUM", "NOUN", "ADJ", "X"):   # "cell and car numbers"
                    e.attrs += self.modifiers(c, ("PROPN", "NUM", "NOUN", "ADJ", "X"), self.compound_attrs)
            elif d == "nmod:poss":
                e.possessor = self.entity(c)
                e.det = e.det or "t"                   # "the river's bank" is a definite bank
            elif d == "nmod" and c.i < t.i and not c.dep("case") and c.upos in ("PROPN", "NOUN"):
                # a title before a name: "Queen Mary", "Superintendent Bob Kelly" is
                # the Mary who is queen, a modifier like a compound, not "Mary of Queen"
                e.attrs += self.modifiers(c, ("PROPN", "NOUN"), self.compound_attrs)
            elif d in ("nmod", "nmod:tmod", "nmod:npmod"):
                r = self.rel_from_case(c)
                if r.rel == "of" and e.possessor is None:
                    e.possessor = r.landmark
                else:                                  # a second "of" phrase is a relation, not a 2nd owner
                    e.restrictors.append(Event(pred="exist", subj=refer(e), rels=[r]))
            elif d == "appos":
                e.restrictors.append(Event(pred="be", lemma="be", subj=refer(e), obj=self.entity(c),
                                           aside=self.after_comma(c)))
            elif d == "acl:relcl":
                e.restrictors.append(self.relative(c, e))
                e.restrictors[-1].aside = self.after_comma(c)
            elif d == "acl" and (c.dep("nsubj", "nsubj:pass", "expl")
                                 or any(m.lower in ("that", "whether", "if") for m in c.dep("mark"))):
                # content clause: "the fact that the company is overpriced".  It has its
                # own subject and no gap; in UGL a "that" clause without a re-mention
                # of the head says what the head is
                e.restrictors.append(self.content_clause(c))   # "the question whether X"
            elif d == "acl":
                e.restrictors.append(self.participle(c, e))
                e.restrictors[-1].aside = self.after_comma(c)

    @staticmethod
    def range_end(c):
        """The second number of a range hanging off number c: "40–60", "18 to 24"."""
        for k in c.kids:
            if k.upos == "NUM" and k.deprel in ("nmod", "conj", "nummod", "dep") \
                    and any(x.lower in ("–", "-", "—", "to", "through") for x in k.kids):
                return k
        return None

    def after_comma(self, c):
        """Is phrase c set off by a comma right before it ("my mother, who lives
        in Ohio," / "Paris, the capital,")?  Then it is non-restrictive: a
        separate statement about its head, not part of what picks the head out."""
        start = subtree_start(c)
        return start > 0 and self.toks[start - 1].lower in (",", ";", "(", "—", "–")

    def relative(self, c, head):
        """acl:relcl.  Relative words (who/which/that, and where/when/why) are
        registered BEFORE the clause is read, so they resolve to the head as soon
        as they are met, and anything that inherits them (the subject of "to do"
        in "someone who can manage to do X") refers to the head too."""
        relwords = [k for k in c.kids if k.f("PronType") == "Rel" or
                    (k.lower in ("who", "whom", "which", "that", "whose") and
                     k.deprel in ("nsubj", "obj", "nsubj:pass", "obl", "nmod:poss"))]
        relwords += [k for k in c.dep("advmod") if k.lower in ("where", "when", "why")]
        for k in relwords:
            self.relheads[k.i] = head
        ev = self.clause(c)
        ref = lambda: refer(head)
        if not relwords:
            # "the book I read": gap in object position (or subject if none)
            if ev.obj is None and ev.subj is not None and ev.subj.ref is not head and ev.pred == "verb":
                ev.obj = ref()
            elif ev.subj is None:
                ev.subj = ref()
        return ev

    def participle(self, c, head):
        """acl / participial amod: 'the man sitting there', 'particles released from rain'."""
        ev = self.clause(c, patient=head if c.xpos == "VBN" else None)
        r = refer(head)
        if c.xpos == "VBN":                       # passive participle: head is the object
            if ev.obj is None:
                ev.obj = r
            if ev.subj is None or (ev.subj.kind == "reserved" and ev.subj.lemma == "n3"):
                agent = next((rel for rel in ev.rels if rel.rel == "by"), None)
                if agent is not None:
                    ev.rels.remove(agent)
                    ev.subj = agent.landmark
                else:
                    ev.subj = Entity("reserved", "n4")
        else:
            ev.subj = r
        return ev

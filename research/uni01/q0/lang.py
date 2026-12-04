"""UNI01-Q0 synthetic dialogue language.

Every sentence is generated as pieces (text, role, value). Roles and values supervise
the reader; the oracle procedure supervises nothing and is used only for scoring.

Semantics shared by generator, compiler and oracle: steps apply in sentence order;
a repeat count repeats every step before it; steps after it apply once.
"""
import re

ROLES = ["O", "NEW", "REF", "MUL", "ADD", "SUB", "REP", "ARG"]
INTENTS = ["DEF", "REV", "QRY", "FORGET"]
R = {r: i for i, r in enumerate(ROLES)}
NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
NOVAL = -1


def tokenize(text):
    return re.sub(r"([(),.:?])", r" \1 ", text.lower()).split()


def P(text, role="O", value=NOVAL):
    return [(t, role, value) for t in tokenize(text)]


def num(rng, k, role, words_ok=True):
    if words_ok and k <= 10 and rng.random() < 0.5:
        return [(NUMW[k], role, k)]
    return [(str(k), role, k)]  # digit value is read by the programmed reader


# ---- step phrases (shared lexicon) ------------------------------------------------
def mul_phrase(rng, a):
    special = {2: "doubles", 3: "triples", 4: "quadruples"}
    if a in special and rng.random() < 0.5:
        return [(special[a], "MUL", a)] + P(rng.choice(["the number", "it", "a number", ""]))
    return (P(rng.choice(["multiplies the number by", "multiplies it by", "multiplies a number by"]))
            + num(rng, a, "MUL"))


def add_phrase(rng, b):
    v = rng.choice(["adds {}", "adds {} to it", "adds {} to the result"])
    pre, post = v.split("{}")
    return P(pre) + num(rng, b, "ADD") + P(post)


def sub_phrase(rng, b):
    v = rng.choice(["subtracts {}", "subtracts {} from it", "takes away {}"])
    pre, post = v.split("{}")
    return P(pre) + num(rng, b, "SUB") + P(post)


def steps_phrase(rng, steps):
    out = []
    for i, (op, v) in enumerate(steps):
        if i:
            out += P(rng.choice(["and", "and then", "then"]))
        out += {"mul": mul_phrase, "add": add_phrase, "sub": sub_phrase}[op](rng, v)
    return out


def rep_phrase(rng, n):
    if n == 2 and rng.random() < 0.6:
        return [("twice", "REP", 2)]
    return num(rng, n, "REP") + P("times")


def refs_phrase(rng, refs, joiners):
    out = [(refs[0], "REF", NOVAL)]
    for r in refs[1:]:
        out += P(rng.choice(joiners)) + [(r, "REF", NOVAL)]
    return out


# ---- sentence frames ---------------------------------------------------------------
# Each frame: (kind, split, builder). kind in def/comp/rev/qry/forget; split train/held.
FRAMES = {
    ("def", "train"): [
        lambda r, n, s: P("a") + [(n, "NEW", NOVAL)] + P("operation") + steps_phrase(r, s),
        lambda r, n, s: P("define") + [(n, "NEW", NOVAL)] + P(": it") + steps_phrase(r, s),
        lambda r, n, s: [(n, "NEW", NOVAL)] + P("is an operation that") + steps_phrase(r, s),
    ],
    ("def", "held"): [
        lambda r, n, s: P("let") + [(n, "NEW", NOVAL)] + P("be the operation which") + steps_phrase(r, s),
        lambda r, n, s: P("here is a new operation called") + [(n, "NEW", NOVAL)] + P(". it") + steps_phrase(r, s),
        lambda r, n, s: [(n, "NEW", NOVAL)] + P("takes a number and") + steps_phrase(r, s),
    ],
    ("rev", "train"): [
        lambda r, n, s: P("change") + [(n, "NEW", NOVAL)] + P("so it") + steps_phrase(r, s),
        lambda r, n, s: P("now") + [(n, "NEW", NOVAL)] + steps_phrase(r, s),
    ],
    ("rev", "held"): [
        lambda r, n, s: P("update") + [(n, "NEW", NOVAL)] + P(": from now on it") + steps_phrase(r, s),
        lambda r, n, s: P("redefine") + [(n, "NEW", NOVAL)] + P("so that it") + steps_phrase(r, s),
    ],
    ("qry", "train"): [
        lambda r, n, x: P("what is") + [(n, "REF", NOVAL)] + P("of") + x + P("?"),
        lambda r, n, x: P("what is") + [(n, "REF", NOVAL)] + P("(") + x + P(") ?"),
        lambda r, n, x: P("compute") + [(n, "REF", NOVAL)] + P("of") + x,
    ],
    ("qry", "held"): [
        lambda r, n, x: P("tell me") + [(n, "REF", NOVAL)] + P("(") + x + P(")"),
        lambda r, n, x: P("if you apply") + [(n, "REF", NOVAL)] + P("to") + x + P(", what do you get ?"),
        lambda r, n, x: [(n, "REF", NOVAL)] + P("of") + x + P("is what ?"),
    ],
    ("forget", "train"): [
        lambda r, n, _: P("forget") + [(n, "REF", NOVAL)],
        lambda r, n, _: P("delete the") + [(n, "REF", NOVAL)] + P("operation"),
    ],
    # H2: written in Amendment 1, before any intervention was run (primary amendment test)
    ("def", "held2"): [
        lambda r, n, s: P("we call") + [(n, "NEW", NOVAL)] + P("the operation that") + steps_phrase(r, s),
        lambda r, n, s: [(n, "NEW", NOVAL)] + P(": an operation that") + steps_phrase(r, s),
        lambda r, n, s: P("consider") + [(n, "NEW", NOVAL)] + P(", which") + steps_phrase(r, s),
    ],
    ("rev", "held2"): [
        lambda r, n, s: P("please change") + [(n, "NEW", NOVAL)] + P("; now it") + steps_phrase(r, s),
        lambda r, n, s: P("modify") + [(n, "NEW", NOVAL)] + P("so it") + steps_phrase(r, s),
        lambda r, n, s: [(n, "NEW", NOVAL)] + P("has changed : it now") + steps_phrase(r, s),
    ],
    ("qry", "held2"): [
        lambda r, n, x: P("give me") + [(n, "REF", NOVAL)] + P("of") + x,
        lambda r, n, x: P("evaluate") + [(n, "REF", NOVAL)] + P("at") + x,
        lambda r, n, x: [(n, "REF", NOVAL)] + P("(") + x + P(") equals what ?"),
    ],
    ("forget", "held2"): [
        lambda r, n, _: P("erase") + [(n, "REF", NOVAL)],
        lambda r, n, _: P("drop the operation") + [(n, "REF", NOVAL)],
    ],
    ("forget", "held"): [
        lambda r, n, _: P("remove") + [(n, "REF", NOVAL)] + P("from memory"),
        lambda r, n, _: [(n, "REF", NOVAL)] + P("no longer exists"),
    ],
}


def comp_sentence(rng, split, new, refs, rep, tail):
    """Composition definition. refs: callee names; rep: repeat count or None; tail: steps after."""
    if split == "train":
        frame = rng.integers(3)
        head = ([(new, "NEW", NOVAL)] + P("applies") if frame == 0 else
                [(new, "NEW", NOVAL)] + P("is") if frame == 1 else
                P("define") + [(new, "NEW", NOVAL)] + P(": it applies"))
        body = refs_phrase(rng, refs, ["then", "and then"] if frame != 1 else ["followed by"])
    elif split == "held2":
        frame = rng.integers(2)
        head = ([(new, "NEW", NOVAL)] + P("does") if frame == 0 else
                [(new, "NEW", NOVAL)] + P("means"))
        body = refs_phrase(rng, refs, ["and next", "then"])
    else:
        frame = rng.integers(3)
        head = ([(new, "NEW", NOVAL)] + P("first applies") if frame == 0 else
                P("to compute") + [(new, "NEW", NOVAL)] + P(", apply") if frame == 1 else
                [(new, "NEW", NOVAL)] + P("runs"))
        body = refs_phrase(rng, refs, ["and then", "and after that"])
    out = head + body
    if rep:
        out += rep_phrase(rng, rep)
    if tail:
        out += P("and then") + steps_phrase(rng, tail)
    return out


def finish(pieces, intent):
    toks, roles, vals = zip(*pieces)
    return {"tokens": list(toks), "roles": [R[r] for r in roles], "values": list(vals),
            "intent": INTENTS.index(intent)}


# ---- names -------------------------------------------------------------------------
_C, _V = "bdfgklmnprstvwz", "aeiou"


def name_pool(rng, n, forbid):
    out, seen = [], set(forbid)
    while len(out) < n:
        k = int(rng.integers(1, 3))
        w = "".join(rng.choice(list(_C)) + rng.choice(list(_V)) for _ in range(k)) + rng.choice(list(_C) + [""])
        if len(w) >= 3 and w not in seen:
            seen.add(w); out.append(w)
    return out

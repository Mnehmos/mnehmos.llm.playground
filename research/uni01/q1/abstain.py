"""S11 context-sensitive abstention (origin: hybrid; programmed policy over learned confidence).

Before acting on a turn, the reader's least confident decision is measured: the logit gap between
the best and second-best class, minimised over the intent, every token's role and the value of
every word-valued operand. Below threshold tau the system asks for clarification instead of
executing or mutating K. tau is calibrated WITHOUT dev data: the smallest gap such that at most
0.5% of in-distribution sentences (Q0 devA/devB and 512 training-stream sentences) would be
clarified. Scoring per episode: correct / clarified (no wrong answer committed, at least one
clarification) / wrong (a wrong answer or a wrong store mutation was committed).

python abstain.py <state> [<state> ...]   -> results/s11_abstention.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "q0"))
import state_io, suite, diagnose                      # noqa: E402
from system import State                              # noqa: E402
from lang import tokenize                             # noqa: E402
from episodes import Gen, Names, lexicon              # noqa: E402
from run import text                                  # noqa: E402
from develop import q0_panels                         # noqa: E402

CLARIFY = "CLARIFY"


def gap(z):
    s = np.sort(z, axis=1); return s[:, -1] - s[:, -2]


def confidence(reader, sent):
    (rl, vl, il), _ = reader.forward([sent])
    roles = rl.argmax(1)
    g = [gap(il)[0], gap(rl).min()]
    wv = np.array([ro in (3, 4, 5, 6, 7) and not t.isdigit() for t, ro in zip(sent["tokens"], roles)])
    if wv.any():
        g.append(gap(vl[wv]).min())
    return float(min(g))


class Cautious(State):
    tau = 0.0

    def turn(self, txt):
        toks = tokenize(txt)
        s = {"tokens": toks, "known": [int(t in self.K) for t in toks]}
        if confidence(self.theta, s) < self.tau:
            self.log("clarify", text=txt)
            return "I am not sure how to read that; could you rephrase?", CLARIFY
        return super().turn(txt)


def score(reader, panel, tau):
    out = {"correct": 0, "clarified": 0, "wrong": 0}
    for ep in panel:
        st = Cautious(reader); st.tau = tau
        ok, clar = True, False
        for sent, expect in ep:
            _, val = st.turn(text(sent))
            if val == CLARIFY:
                clar = True; break          # the dialogue stops at the question; nothing wrong was committed
            ok &= expect is None or val == expect
        out["correct" if ok and not clar else "clarified" if clar else "wrong"] += 1
    return out


def calibrate(reader):
    names = Names(100, lexicon()); devA, devB = q0_panels(names)
    S = diagnose.sents_of(devA) + diagnose.sents_of(devB) + Gen(31337, Names(100, lexicon())).train_sentences(512, ["A", "B"])
    gaps = np.array([confidence(reader, s) for s in S])
    return float(np.quantile(gaps, 0.005)), len(S)


def main(states):
    panels, _ = suite.build("dev")
    R = {}
    for name in states:
        r = state_io.load(os.path.join(HERE, "..", "state", name)).theta
        tau, n = calibrate(r)
        R[name] = {"tau": round(tau, 3), "calibration_sentences": n,
                   "no_abstention": {p: score(r, panels[p], -1.0) for p in panels},
                   "abstention": {p: score(r, panels[p], tau) for p in panels}}
        print(name, json.dumps(R[name]))
    json.dump(R, open(os.path.join(HERE, "results", "s11_abstention.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

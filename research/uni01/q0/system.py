"""The UNI01 persistent state S = (theta, K, G, Omega, M) and its transitions.

theta : Reader parameters                                   (trained)
K     : name -> procedure steps                             (persistent knowledge)
G     : reverse dependency edges + memo of computed values  (structure)
Omega : Adam moments/step + RNG state (inside Reader)       (developmental control)
M     : append-only ledger of events with state hashes      (experience)

Controls: invalidate=False (C-noinv), binding="snap" (C-snap).
"""
import copy, hashlib, json
import numpy as np
import arith
from lang import tokenize

ABSTAIN = "ABSTAIN"


class Abstain(Exception):
    pass


class State:
    def __init__(self, reader, invalidate=True, binding="late"):
        self.theta = reader
        self.K, self.deps, self.memo = {}, {}, {}
        self.M = []
        self.invalidate, self.binding = invalidate, binding
        self.relu0 = arith.Counter.relu

    # ---- hashing / transactions ------------------------------------------------------
    def digest(self):
        h = hashlib.sha256()
        r = self.theta
        for k in sorted(r.p):
            h.update(k.encode()); h.update(r.p[k].tobytes())
        h.update(str(r.opt["t"]).encode())
        for k in sorted(r.opt["m"]):
            h.update(r.opt["m"][k].tobytes()); h.update(r.opt["v"][k].tobytes())
        h.update(json.dumps(r.rng.bit_generator.state, sort_keys=True, default=str).encode())
        h.update(json.dumps([self.K, {k: sorted(v) for k, v in self.deps.items()},
                             sorted(map(str, self.memo.items()))], sort_keys=True).encode())
        return h.hexdigest()

    def snapshot(self):
        return copy.deepcopy((self.theta, self.K, self.deps, self.memo))

    def restore(self, snap):
        self.theta, self.K, self.deps, self.memo = copy.deepcopy(snap)

    def log(self, kind, **kw):
        self.M.append({"i": len(self.M), "kind": kind, **kw})

    # ---- structure (G) ---------------------------------------------------------------
    def _callees(self, steps):
        return {v for op, v in steps if op == "call"}

    def _reaches(self, src, dst):
        stack, seen = [src], set()
        while stack:
            n = stack.pop()
            if n == dst:
                return True
            if n in seen or n not in self.K:
                continue
            seen.add(n); stack += list(self._callees(self.K[n]))
        return False

    def _cone(self, name):
        """name plus every procedure that (transitively) calls it."""
        out, stack = set(), [name]
        while stack:
            n = stack.pop()
            if n not in out:
                out.add(n); stack += list(self.deps.get(n, ()))
        return out

    def _set(self, name, steps):
        if name in self.K:
            for c in self._callees(self.K[name]):
                self.deps.get(c, set()).discard(name)
        if self.invalidate:
            cone = self._cone(name)
            self.memo = {k: v for k, v in self.memo.items() if k[0] not in cone}
        if steps is None:
            self.K.pop(name, None)
        else:
            self.K[name] = steps
            for c in self._callees(steps):
                self.deps.setdefault(c, set()).add(name)

    # ---- execution (constructed arithmetic, host-scheduled calls) --------------------
    def run(self, name, x, depth=0):
        if name not in self.K or depth > 64:
            raise Abstain(name)
        key = (name, x)
        if key in self.memo:
            return self.memo[key]
        y = x
        for op, v in self.K[name]:
            if op == "call":
                y = self.run(v, y, depth + 1)
            elif op == "mul":
                y = arith.mul(y, v)
            elif op == "add":
                y = arith.add(y, v)
            elif op == "sub":
                y = arith.sub(y, v)
        self.memo[key] = y
        return y

    # ---- compilation: reader output -> transition ------------------------------------
    @staticmethod
    def compile_steps(tokens, roles, vals):
        steps, rep_at, rep = [], None, None
        for t, r, v in zip(tokens, roles, vals):
            if r == "MUL": steps.append(("mul", v))
            elif r == "ADD": steps.append(("add", v))
            elif r == "SUB": steps.append(("sub", v))
            elif r == "REF": steps.append(("call", t))
            elif r == "REP" and rep is None: rep, rep_at = v, len(steps)
        if rep:
            steps = steps[:rep_at] * rep + steps[rep_at:]
        return steps

    def turn(self, text):
        """One dialogue turn. Returns (response_text, value_or_ABSTAIN_or_None)."""
        toks = tokenize(text)
        intent, roles, vals = self.theta.read(toks, known=set(self.K))
        names = [t for t, r in zip(toks, roles) if r == "NEW"]
        refs = [t for t, r in zip(toks, roles) if r == "REF"]
        if intent == "QRY":
            args = [v for v, r in zip(vals, roles) if r == "ARG"]
            if len(refs) != 1 or len(args) != 1:
                return "I could not identify the operation and its argument.", ABSTAIN
            try:
                y = self.run(refs[0], args[0])
            except Abstain as e:
                return f"I cannot compute that: {e.args[0]} is not defined.", ABSTAIN
            return f"{refs[0]}({args[0]}) = {y}.", y
        if intent == "FORGET":
            if len(refs) != 1 or refs[0] not in self.K:
                self.log("reject", text=text, why="forget target unknown"); return "Nothing to forget.", None
            self._set(refs[0], None); self.log("forget", name=refs[0])
            return f"Forgot {refs[0]}.", None
        # DEF / REV: transactional admission
        if len(names) != 1:
            self.log("reject", text=text, why="no unique name"); return "Which operation?", None
        name = names[0]
        steps = self.compile_steps(toks, roles, vals)
        why = None
        if not steps: why = "empty procedure"
        elif intent == "DEF" and name in self.K: why = "already defined"
        elif intent == "REV" and name not in self.K: why = "revision of unknown name"
        elif any(c not in self.K for c in self._callees(steps)): why = "undefined dependency"
        elif any(c == name or self._reaches(c, name) for c in self._callees(steps)): why = "cycle"
        if why:
            self.log("reject", text=text, why=why); return f"Rejected: {why}.", None
        if self.binding == "snap":  # C-snap: inline callee bodies at definition time
            flat = []
            for op, v in steps:
                flat += self.K[v] if op == "call" else [(op, v)]
            steps = flat
        self._set(name, steps)
        self.log(intent.lower(), name=name, steps=steps)
        return f"Understood. {name} = {render(steps)}.", None


def render(steps):
    out = []
    for op, v in steps:
        out.append({"mul": f"×{v}", "add": f"+{v}", "sub": f"−{v}"}.get(op, f"{v}"))
    return " ∘ ".join(out) if out else "∅"

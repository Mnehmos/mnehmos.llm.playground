"""2E target definitions (copied verbatim from run_stage2e.py for reuse in Stage 3)."""
import math

V = lambda i: ("VAR", i); A, B, Mv = V(0), V(1), V(2); N = lambda c: ("NUM", c)
IN = [  # name, python function, supplied expression
    ("a+b", lambda a, b, m: a + b, ("ADD", A, B)),
    ("a*b", lambda a, b, m: a * b, ("MUL", A, B)),
    ("a-b", lambda a, b, m: a - b, ("SUB", A, B)),
    ("max(a,b)", lambda a, b, m: max(a, b), ("MAX", A, B)),
    ("abs(a-b)", lambda a, b, m: abs(a - b), ("ABS", ("SUB", A, B))),
    ("(a+b) mod m", lambda a, b, m: (a + b) % m, ("MOD", ("ADD", A, B), Mv)),
    ("(a*b) mod m", lambda a, b, m: (a * b) % m, ("MOD", ("MUL", A, B), Mv)),
    ("a*a+b", lambda a, b, m: a * a + b, ("ADD", ("MUL", A, A), B)),
    ("(a+1)*(b+1)", lambda a, b, m: (a + 1) * (b + 1), ("MUL", ("ADD", A, N(1)), ("ADD", B, N(1)))),
    ("min(a,b)*2", lambda a, b, m: min(a, b) * 2, ("MUL", ("MIN", A, B), N(2))),
    ("abs(a)+abs(b)", lambda a, b, m: abs(a) + abs(b), ("ADD", ("ABS", A), ("ABS", B))),
    ("max(a,b)-min(a,b)", lambda a, b, m: max(a, b) - min(a, b), ("SUB", ("MAX", A, B), ("MIN", A, B))),
    ("(a*a) mod m", lambda a, b, m: (a * a) % m, ("MOD", ("MUL", A, A), Mv)),
    ("(a-b)*(a+b)", lambda a, b, m: (a - b) * (a + b), ("MUL", ("SUB", A, B), ("ADD", A, B))),
    ("(a*b+1) mod m", lambda a, b, m: (a * b + 1) % m, ("MOD", ("ADD", ("MUL", A, B), N(1)), Mv)),
    ("max(abs a,abs b) mod m", lambda a, b, m: max(abs(a), abs(b)) % m, ("MOD", ("MAX", ("ABS", A), ("ABS", B)), Mv)),
]
OUTSIDE = [
    ("a//2", lambda a, b, m: a // 2), ("a//b", lambda a, b, m: a // b), ("gcd(|a|,|b|)", lambda a, b, m: math.gcd(abs(a), abs(b))),
    ("a xor b", lambda a, b, m: a ^ b), ("popcount(|a|)", lambda a, b, m: bin(abs(a)).count("1")),
    ("isqrt(|a|)", lambda a, b, m: math.isqrt(abs(a))), ("a and b", lambda a, b, m: a & b),
    ("collatz(a)", lambda a, b, m: a // 2 if a % 2 == 0 else 3 * a + 1),
]



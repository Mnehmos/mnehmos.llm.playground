"""Patch DeepMind mathematics_dataset 1.0.1 for Python >= 3.12, NumPy 2.x, SymPy >= 1.6.

Usage: python apply_compat.py path/to/mathematics_dataset   (the package directory)
Each replacement asserts its expected count, so a mismatched upstream fails loudly.
"""
import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])
poly = pkg / "sample" / "polynomials.py"
src = poly.read_text()

def sub(pattern, repl, text, expected, regex=False):
    n = len(re.findall(pattern, text)) if regex else text.count(pattern)
    assert n == expected, f"{pattern!r}: expected {expected}, found {n}"
    return re.sub(pattern, repl, text) if regex else text.replace(pattern, repl)

src = sub("from sympy.solvers.diophantine import base_solution_linear",
          "from sympy.solvers.diophantine.diophantine import base_solution_linear", src, 1)
src = sub("dtype=np.object)", "dtype=object)", src, 3)
src = sub(r"(\w+)\.itemset\(([^,]+), (.+)\)", r"\1[\2] = \3", src, 2, regex=True)
poly.write_text(src)

init = pkg / "__init__.py"
marker = "# --- CIE compatibility shim"
text = init.read_text()
if marker not in text:
    init.write_text(text + '''
# --- CIE compatibility shim (Python >= 3.12) ---
# Python <= 3.11 accepted integral floats (e.g. 3.0) in randrange/randint by
# converting them with int(). Restore exactly that conversion.
import random as _random
_orig_randrange = _random.Random.randrange
def _compat_randrange(self, start, stop=None, step=1):
  def _fix(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v
  return _orig_randrange(self, _fix(start), None if stop is None else _fix(stop), _fix(step))
_random.Random.randrange = _compat_randrange
''')

leftover = [str(p) for p in pkg.rglob("*.py")
            if re.search(r"np\.(object|int|float|bool)\b|\.itemset\(", p.read_text())]
assert not leftover, f"unpatched deprecated NumPy usage in {leftover}"
print("patched", pkg)

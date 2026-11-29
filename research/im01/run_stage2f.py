"""IM01 Stage 2F: competition diagnostic (registered). Problems are recorded by contest, year and number only; the text is
not stored or redistributed. The IM systems' only input language is the ROM v2 expression-token set; there is no encoder
from natural language or diagrams to tokens, so every problem is an abstention. Official answers could not be retrieved
from this environment (answer-key host blocked by the network policy) and are left for an external verifier to attach;
the score does not depend on them because no answer is produced."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from im01 import expr as EX

problems = [dict(contest=c, year=2025, number=n, official_answer=None) for c in ("AIME I", "AIME II") for n in range(1, 16)]
for p in problems:
    p.update(system_input=None, reason="no natural-language/diagram interface: problem text is not expressible in the token set "
             + "{" + ",".join(EX.CODES) + "}", answered=False, correct=False)
res = dict(n=len(problems), answered=0, correct=0, abstained=len(problems), score="0/30", problems=problems,
           models=["IM-P.v3", "IM-T.v5"], answers_note="official answers not retrieved (answer-key host not reachable here)",
           claim="none: no competition capability is claimed from synthetic tasks",
           registered_path="Stage 3: problem-to-program translation (an encoder from problem text to the expression/strategy language)")
Path(__file__).parent.joinpath("runs/stage2/stage2f.json").write_text(json.dumps(res, indent=1)); print(res["score"], res["abstained"])

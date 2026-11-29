# CDC-C37 — Exact packed acquisition and adaptive expenditure

Continuation of C36 (PR #136). 27 parent environments used for 81 calibration workloads, split 18/9 by environment. Of 100 policies, constant global specialization won fit and validation. Frozen before 21 fresh environments, alphabet sizes 2–8, three grammars each. Four workloads per environment, three randomized repetitions, five modes; 315 timed blocks. q=6,8 are finite alphabets with modular arithmetic, not finite fields.

| Mode | Semantic evaluations | Sum of median block seconds |
|---|---:|---:|
| Legacy global | 625583 | 1.047285788 |
| Packed global | 625583 | 0.348853411 |
| Packed fresh support | 615110 | 0.715720300 |
| Packed persistent support | 615110 | 0.600313041 |
| Packed adaptive | 625583 | 0.347040310 |

All 84 workload instances preserve exact minimum-cost semantic maps (566402 aggregate entries including repetitions). Packed global beats legacy 21/21, 66.69% elapsed reduction. Persistent support beats fresh in aggregate but loses to packed global 21/21. Adaptive chooses global 84/84, so the tiny timing difference is not evidence of adaptive superiority. Calibration costs 0.946356165 s and no demonstrated adaptive savings amortize it.

## Mathematical closure
For finite alphabet q and radix B >= q^2, encode equal-length semantic vectors as A=sum a_i B^i and D=sum b_i B^i. Then qA+D=sum(q a_i+b_i) B^i, without carry because each coefficient <= q^2-1. Thus packed arithmetic exactly generates lookup indices. Byte implementation works for q<=16; q=17 with a=b=16 produces a carry. Wider radix extends the mathematical identity but requires a new implementation. Exact lookup substitution preserves every downstream semantic map; elapsed performance is empirical. If a fixed acquisition action minimizes cost pointwise within a portfolio, even perfect dispatch cannot improve that portfolio's acquisition cost; positive dispatch overhead worsens total cost.

## Audit
244747 packing checks, 126 map comparisons against ordered DP or brute tree enumeration, 28377 support certificate checks including repeats and final fresh cache only. Parent integrity verified. Initial audit import name collision was corrected and audit rerun. No external replication.

## Evidence hashes (SHA-256)
- C36/run.py cce3a92d22723421fc571c647b9cd72eff7c714b9317aa6711392776eec05460
- C36/results.json 80b6a71c47265eb8dd4b43fa6ff45c93a8f586bb58b929aa2aea68e1099ff62c
- C37/run.py 5446978bd26372a96af61b3d0f6acccce1b49ede0986a969747da603019e0dc4
- C37/results.json 86c2ac1ab5fe240b77c0a3bbf5ab5ce27c7dbaf0a03de951b30d20d4af539a99
- C37/audit.json 5f61ba09d063ca470fc34427fb7965c818e86f0754623904c62610cba0326ffb
- C37/frozen.json 3f9fc34799d59f141d1998ce74dc05629942cfa717cd6985af2962cfefb38c80

Full reproducibility archive provided separately. This PR is the evidence ledger, not the complete implementation. Researcher supplied packed kernel and candidate policy family. Native neural integration, full ADS, autonomous invention and RSI remain unresolved. Next: certified semantic quotienting and orbit reconstruction against packed global DP, with all costs charged.

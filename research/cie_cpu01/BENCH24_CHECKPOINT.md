# CIE-BENCH24 — Observation-derived noncommuting computational geometry

Executed checkpoint, continuing BENCH23. The original frozen 3962-unit graph (12333 stored parameters, 10987 nonzero; SHA256 8560a23a6cd7bb1a7664d3245bdbcef6c99e99df2e6be8065c7d6988b3566593) remains unchanged.

## Results

- 60 group lineages: 10730/10730 product queries, including 2760 noncommuting products; 10730/10730 unknown-scope blocks.
- Partial/noise: 100 lineages, 32870 host candidate enumeration attempts, 168 admitted distinct hypotheses across lineages. Heldout consensus: no probes 3212/3560; fixed 3341/3560; random 3466/3560; active 3560/3560. Equal two-probe budgets for fixed, random, active.
- Native reachability-tree construction: 84 lineages including 24 fresh, 15022/15022 product tests (includes earlier 10730); 552 scan invocations.
- Native pair-disagreement ranking: 200/200 active selections reproduced, 300/300 randomized controls.
- Exploratory early stopping replay: 36 instead of 200 observations, 3560/3560 heldouts. Same population, host checks uniqueness.
- Six noninvertible monoid families, five seeds each: 30/30 previously rejected by group-only admission, all admitted by broader monoid test; 7990/7990 native products and unknown-scope blocks using the unchanged native tree and query images.
- 1000 arbitrary-map monoid controls: 578 unreachable, 349 invalid, 73 valid; admission agrees with independent exhaustive canonical product checks on reachable cases.
- 60 transitive nonregular permutation controls rejected. 60 hidden product contradictions defeat a falsely asserted scope guarantee; unknown scope blocks all.
- Fresh regression: 22884/22884 historical outputs and ticks, 1280/1280 independent transitions.

## Mechanism

Recover a word tree from observed right generator maps R_j and known identity e. Construct L_j(x)=R_(w_x)(R_j(e)). Reachability and commutation of every L_j with every R_k are sufficient for a unital associative product: any map commuting with right generators is determined by its value at e. Left generator compositions define L_x, hence L_x L_y=L_(x*y). Native query walks the first operand's parent chain backwards, applying left generators to the second operand. No requirement that the generators commute with each other. Bijection is unnecessary for monoids.

Native program images: product 141 code + 90 data + halt; discovery 156 code + 94 data + halt; ranking 108 code + 12 data + halt.

## Provenance and limitations

This PR records results and mathematical mechanism only. Full executable source, graph binary, registrations, raw results, controls, and checksums are in the separately delivered CIE-BENCH24-noncommuting-geometry.zip (SHA256 a5205885d63f1d9f064b3a24d94e01fb7b2073ea32beda3d0c16609f483361d6), not uploaded here. Parent archive separately preserved. Host supplies identity, grammar, candidate enumeration, admission, left maps, corruption contract, scope, transfers and stopping. Native modules are separate executable images. Monoid grammar was researcher-derived, not autonomously discovered. Zero neural weight edits or gradient updates. Intermediate historical developmental suites not fully replayed. No claim of general autonomous or recursive self-improvement.

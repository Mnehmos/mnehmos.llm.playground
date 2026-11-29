# CIE Supplemental-12.9 — Scale-invariant discovery and bounded library scope

Six actual 12.8 integer_eager lineages, 1128 historical records per lineage. Latest parent SHA256 300550eaa562b2e77effbbcba7d5b8c230a766c8605d7f64e8fba8a61b2944fa. Three parallel paired blocks, 2256 exact acquisitions, all independently locally replayed, 1032 dependency checks, 593 referenced parent checks.

## Mathematical closure
For supplied bijection z and SPD integer matrices A,K, rational diagonal congruence exists iff diagonal ratios A[z_i,z_i]/K_ii are rational squares, corresponding squared correlations A_ij^2/(A_ii A_jj) agree, and all nonzero-edge sign-ratio cycle products are +1. Magnitudes forced by diagonal ratios, squared correlations imply absolute cross-entry equality, spanning-tree sign propagation checks consistency. Transfer TKT=(TLT^-1)(TDT)(TLT^-1)^T. Normalize observed integer matrix before incremental integer factorization, restore original factors and solution. Dyadic canonical signatures use floor(v2(diag)/2), rational canonical entries allowed; not the same as conservative integral normalization. General rational invariant independent of invertible diagonal scale.

Modular fingerprints: for diagonals invertible modulo Python hash prime, compute n inverses and O(n^2) modular products, matching exact unsigned Fraction hashes of squared correlations. Zero residues use exact Fraction fallback. Additive leave-one-out keys require O(n^2) entry work. Exact map verification mandatory. No general polynomial discovery or CPU guarantee. First matcher inherits 1000-node per-candidate cap and may miss alternate square-compatible maps. Fast matcher integrates square ratio and exact mapping; 1000 nodes per query.

## Results
29120+i: 240 tasks/arm, 960 exact. Operational CPU s: raw Bareiss .971958; normalized fresh .868664; dyadic 2.095055 (144 matches); rational 3.149343 (192 matches). Rational recovers all 48 odd-scale cases missed by dyadic. No perturbed matches. Index setup 1.117878/2.015562s. Normalized fresh strongest baseline.

29220+i: 288 tasks/arm, 864 exact. Normalized fresh 1.272764s, full modular index 1.659324s, recent modular index 1.083126s. Both indexes 240 matches, 122 cold checks. Setup .368881/.036580s. Recent 14.90% operational savings, with full audits 16.72%; including historical load .790727s, recent total 2.430260 vs fresh 1.968633s. Second-generation task-loop .316773 vs .609208s (48.0% reduction). Recent scope indexes last 80 historical records plus new ones; planted parents selected from this scope.

29320+i: historical shift, 144 tasks/arm, 432 exact. Fresh .347098s, full .778665s (144 matches), recent .395106s (72 matches). Recent misses all 72 older-parent opportunities, recovers latest and second generation. Neither index beats fresh under shift.

Operational CPU includes setup, lookup, applicable verification, construction, residual, index insertion, record encoding/serialization, per-arm file-write CPU; separate full child audit and source loading excluded, not actual disk elapsed time or complete lifecycle accounting. Single runs, randomized arm order. Prior credit guarantee not applied.

## Replay and controls
2256 children independently locally replayed, 1032 dependencies, 593 historical checks. Exact task binding, direct multiplication, residual, identity, assumptions and parent transformed prefix. 3000 hash entries match Fraction hash (including prime-divisible denominators); 60/60 rational scale maps recovered; 60/60 frustrated cycles and 60/60 irrational ratios rejected; 60/60 corrupted parent factor fallback. Main persistent task ratios all integers; noninteger rational ratios validated only in separate controls. Replay 15.770823s. Max original diagonal 769 bits, normalized 533; appended cross links need not obey fixed-core scale theorem.

## Limits
Researcher supplied transformation families, modular arithmetic optimization, library scope, tasks and follow-ups. Import-name collision corrected before fast block. No calibrated cost/credit guarantee, full lifecycle superiority, learned superiority, autonomous algorithm discovery, native neural integration, ADS matrix, independent external replication or RSI. Recent index advantage workload-specific. Next investigate persistent authenticated index and adaptive scope investment under historical shift, with strongest normalized direct baseline and all charged costs. Archive SHA256 a257c19370c42c00f592b9caf9796a8c5a92de76f804491738db07e8286c1003; prior archives required. Report only in PR.

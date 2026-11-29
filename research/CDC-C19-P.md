# CDC-C19-P — Fixed-capacity native computational consolidation

**Coordinator review only.** Executed fresh surrogate, not a historical C18 continuation. C18 PR #93 was recovered, but its only changed file is the report; C18 Library contains only hashes/audit and C17 directory contains no files. Actual historical checkpoints, source and training-only handoff unavailable in new session. No historical reserved labels or checkpoints accessed or modified. No historical model promotion.

## Primary registered pilot
Fixed 517 stored float64 neural scalars: causal six-position two-channel state plus running mean/energy, eleven typed nodes (3 affine,4 product,2 radial,2 hard gate) and 11 task heads allocated from start. Four synthetic incumbents, seven sequential new tasks, four independent coefficient draws. Supplied operator types and coordinate topology; coefficients fitted from labels. Conditional guard coordinate supplied, threshold recovered by 32 active bisections; probe labels shared. 256 ordinary train sequences,128 calibration,256 fresh wider length32 and64 length128 stress. Exam generated only after decisions per seed. Qualification requires <=1% new truth relative RMS and <=1e-10 prior-head drift on calibration and both exam panels. Same stored parameters, not matched FLOPs. Fixed native recurrence at inference; no external graph callback. Optimizer resets per intervention.

| Arm | Qualified /28 | Capacity abstentions |
|---|---:|---:|
| Trained shared |0|0|
| Trained dedicated |0|0|
| Programmed dedicated |24|4|
| Programmed reuse |28|0|
| Hybrid reuse |28|0|

Exact reuse of product A by two readout consumers saves one slot, allowing product C. Dedicated allocator needs five product slots including incumbent; reuse needs four. No parameter or dense-bank execution reduction, only functional capacity. Programmed reuse maximum held relative RMS 1.203e-15 and stress 1.176e-15; compiled-to-fitted graph maximum relative RMS 1.289e-16. Four conditional tasks qualify; threshold bracket width 4.657e-10, no uniform discontinuity guarantee. Hybrid selected original programmed state in all 28 decisions.

## Fresh topology-matched follow-up
Original direct-trained arm did not initialize supplied coordinate support, so training comparison confounded. On four new draws, topology-informed gradient arms receive identical operator/coordinate support but no fitted coefficients or active bracket (same probe labels). Dedicated allocation.

| Arm | Qualified /28 | Calibration accepts | Capacity abstentions |
|---|---:|---:|---:|
| Topology-trained 120 steps |15|16|4|
| Topology-trained 1200 steps |16|19|4|
| Programmed dedicated |24|24|4|
| Programmed reuse |28|28|0|

Longer gradient training qualifies all 16 available affine/product contexts, but no radial or conditional tasks. Not universal optimizer inferiority: same support, different estimation method, active bracket privileged to compiler, no joint old/new objective, no FLOP match.

## Certificate
Fixed recurrence R and output y_i=b_i+sum_j W_ij h_j(s). If changed hidden nodes J have W_ij=0 for every incumbent i, and incumbent W,b unchanged, incumbent outputs invariant on all finite sequences with finite defined arithmetic. Exact arithmetic certificate, numerically audited. It does not cover arbitrary recurrent state changes, unknown consumers or arbitrary neural architectures. Product h=s_a*s_b is reused only for exact canonical support equality (including commuted order). If t lies in bracket [L,U], midpoint threshold error <=(U-L)/2 and guard classifications agree outside bracket; nonzero jump defeats uniform target guarantee without margin.

## Integrity
252 stage decisions, 36 final endpoints,167 calibration promotions,163 independent qualifications,41,760 Adam updates. Reload audit: 3,877,632 prediction scalars across 2,304 arrays bitwise replay; 252 transitions verified;224 structural certificates including no-op/rejected protected cases;492,800 accepted-transition incumbent scalars and506,880 final incumbent scalars bitwise preserved. All final endpoints preserve their own synthetic parent. CPU subtotal 46.733s including 5.866s audit, excluding recovery/packaging. No exact cost comparison. 864 manifest entries verified. PyTorch scalar conversion warning disclosed; no numerical failure.

Limitations: supplied types, supports, allocator and memory; no actual C18 graph transfer or historical optimizer continuation, no trained supervisory controller, no full ADS matrix, no Transformer, no autonomous native architecture search. No RSI claim. Next: recover C18 training handoff and C17 parents; integrate actual discovered graphs; test capacity reorganization beyond free slots and exact feature matching.

Archive locks (distributed in research conversation):
- CDC-C19-P-evidence.zip 84ad4b2fde7eff2acf9c1554db307f9c02d5ac461c763be10fdfd10477c9b578 (73885258 bytes)
- CDC-C19-P-source-results.zip f976d5bb102f67d467c5953dbb2993310bf22a9e551c7ca59ee3570fdf7fe66f
- CDC-C19-P-training-handoff.zip c1a72a2e5e0f34617361293c7c42a544af08f49e75910bc70dd2a2027ef36b65

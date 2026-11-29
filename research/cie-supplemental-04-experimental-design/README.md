# CIE Supplemental-04 — Experimental design and developmental information theory

Exploratory continuation of PRs #66 and #74, 2026-11-29. Five locally specified experimental blocks executed. The complete executable archive, raw trajectories, fitted policies, actual parent records and endpoint coefficients are attached to the research conversation. This PR is a checkpoint report, not a standalone reproduction package.

## Persistent state and qualification
Six actual Supplemental-03 small_multiscale endpoints, seeds 610–615, each with 33 stored outputs, were recovered. Every arm continues a copy and appends qualified readouts. Original files unchanged. Zero measured incumbent drift; fresh historical oracle error <=1.67e-13, new final error <=2.14e-14. Independent dev panels gate commits; fresh tests at lengths 8,16,32,64,128,256 and wider range. No false commits in these experiments. First five historical references use the original feature implementation. All blocks use researcher-supplied grammar and exact numerical observations.

## Learned selection, fresh banks 710–715
Finite catalog: 353 programs, 29 feature families, 24 probes. Teacher greedy predicted output-partition entropy divided by query cost; 29-node decision tree trained on 903 decisions from 384 tasks (2.941s CPU, 33,944 oracle tokens, 23,224,320 feature-token proxy, 20,983 teacher scores). Policy sees observed values/masks, budget and remaining hypothesis count. Held-out coefficient pair and switch targets absent from imitation examples, but known to teacher grammar. Learned policy avoids exhaustive action scoring, not finite-hypothesis elimination. Six banks, 132 representable and 12 unsupported opportunities per arm; price length+16, budget512.

|Arm|Qualified/132|Oracle price units|Whole CPU s|
|---|---:|---:|---:|
|Fixed multiscale|132|18784|0.601|
|Random|111|41496|0.627|
|Greedy|132|16136|1.547|
|Learned|132|16776|0.635|
|Hybrid|132|16360|0.727|

Whole CPU includes acquisition, verification and retention but excludes offline training. Learned reduces modeled oracle price but not total CPU vs fixed. All 12 unsupported targets abstain. Each fully successful arm consumes 59,136 verification labels.

## Fresh cache and rule controls, banks 720–725
All qualify 132/132. Warm within-lineage caching (cold start charged) lowers greedy feature-token proxy from 8,709,120 to 362,880 and CPU from 1.574 to 0.699s. Warm fixed: price18408, CPU0.528s; ascending:20552,0.530; simple count-rule:16632,0.520; greedy:16000,0.699; learned:16480,0.563; hybrid:15944,0.589. Simple rule selected after pilot, evaluated on fresh banks. No learned economic superiority demonstrated.

## Changed observation price, banks 740–745
Price length+128, budget1024. New tree fitted to 128 familiar tasks in separate banks (0.149s CPU, 11,616 oracle tokens, 213 trace examples, 7 nodes). Frozen learned 126/132 at 62480 price; refit learned 125 at 49672; refit hybrid 131 at 47040; greedy 132 at 41920; fixed 127 at 63384; count rule 131 at 57560. Supervised adaptation reduces modeled observation cost but not autonomous RSI.

## Factorized continuous inference, banks 750–755
30 supplied families including mean-only. For each family solve y=c*phi(x)+d*mean(a); numerical residual eliminates incompatible families; rank deficiency retains uncertainty; commit only if all remaining families are determined and compiled expressions agree. No explicit coefficient grid. 36 discrete, 96 continuous coefficient targets, 12 unsupported structural targets. Finite fixed and greedy both qualify 36/132 (0/96 continuous by construction). Factorized fixed 112/132 (83/96 continuous), price40408, CPU0.921s. Factorized rank-guided 129/132 (96/96 continuous), price28600, CPU1.455s. Three missed discrete tasks due to remaining ambiguity. Different expressiveness, not a parameter-matched comparison. Family enumeration remains.

## Constructed probes, banks 760–765
Generate two dense proposals at each relevant activation length (8 and surviving lag/gate thresholds+1). Score rank gain and determined-model disagreement per price, query only selected proposal. All proposal computation charged. Fixed critical-length schedule (8,65,17,33,9) is strong control.

|Arm|Qualified/132|Oracle labels|Oracle price|Whole CPU s|
|---|---:|---:|---:|---:|
|Factorized fixed bank|109|632|41080|0.958|
|Factorized rank bank|131|558|28448|1.514|
|Fixed critical lengths|130|606|27443|1.122|
|Constructed|132|504|19301|2.308|

Constructed acquires all 96 continuous and 36 discrete targets. 29.7% lower modeled price vs fixed critical, but ~2.06x CPU. Generated 4308 proposals (106148 proposed tokens; 3184440 feature-token proxy). All unsupported tasks abstain. Query construction is programmed, not learned, and thresholds supplied.

## Conclusions and next challenge
Separate learned experiment selection, uncertainty representation, and experimental construction. Factorized inference enables continuous coefficient discovery without a grid. Constructing informative observations reduces hypothetical oracle expenditure but adds local computation. Investigate open-world hypothesis expansion, cheaper targeted witness construction, noisy observations, and experience-driven improvement vs strong programmed baselines. Full parameter/FLOP matching, activation-memory profiling, ADS matrix, native neural continuation, recurrent self-modification and external replication outstanding. No unrestricted plasticity or RSI. Protocols preceded individual blocks; later controls are post-pilot fresh paired comparisons. Costs are CPU and hypothetical observation price, not measured external oracle expense. No claims of arbitrary primitive discovery or generalization beyond finite qualification.

# CIE Supplemental-03 — Developmental economics and observation scale

Exploratory checkpoint, 2026-11-29. Continuation of actual sparse programmed endpoints from Supplemental-02, PR #66. The conversation's executable package contains four scripts, local protocols, raw results, trained controller, parent feature library and all endpoint coefficients. This PR records results and limitations, not the complete executable archive.

## Learned intervention selection
Train a logistic supervisor (8 weights and bias, plus 16 normalization constants) on 216 stage-fit outcomes from 36 prior numerical tasks. Training CPU 0.2744 s, 6048 labels, 5,995,008 token-feature/label-token units. No held-out outcomes used in training. Evaluation across 36 tasks per arm/profile. Small: progressive 24 qualified, 135 fits, 0.200 deployment CPU seconds; learned 24, 86, 0.230; screened 24, 123, 0.346; hybrid 22, 84, 0.295. Large: progressive 21, 153, 0.913; learned 21, 109, 0.974; screened 19, 131, 0.822; hybrid 19, 103, 0.933. Learning reduced trials but not CPU per qualified acquisition. Offline training and separate scientific audits are excluded from deployment CPU. No screened stage independently qualified in the same-parent audit, but some lineages missed solvable tasks. Shared work-proxy cap within profiles is conservative and not exact FLOP matching.

## Preview and transfer
Fresh seeds 510–515, 72 task opportunities per arm. Small preview on 64 length-8 and 64 length-12 examples; verify fitted coefficients without refit on 512 length-128 and 128 length-64 observations. Independent qualification on lengths 8,16,128,256 and larger numerical range.

|Arm|Qualified|Deployment CPU s|Acquisition labels|
|---|---:|---:|---:|
|Progressive|42/72|2.0975|47232|
|Full dictionary|42/72|3.0591|43392|
|Learned|41/72|2.273|48320|
|Preview then refit|36/72|0.9112|41088|
|Preview transfer|54/72|0.5426|44928|
|Learned transfer|54/72|0.593|46656|
|Uncapped progressive|42/72|2.3324|47232|
|Uncapped full|42/72|3.3389|47232|
|Small only|54/72|0.5215|10368|

Transfer required zero full fits. Learned ordering saved 69 previews but added CPU; small-only matched accuracy. Removing cap did not remove gap. Three unsupported targets abstained. Max transfer fresh final error 3.91e-14, zero measured incumbent drift; old acquired functions requalified. Cached scalar feature bytes 169472 transfer vs 1043456 progressive, not full activation memory. Work proxy 17,784,832 vs 961,364,992; not exact FLOPs.

## Observation-scale stress
Continue six actual preview-transfer endpoints, seeds 610–615, eight tasks per seed. Supply additional bounded lag and length-gated primitives; they are not autonomously discovered. Short-only observations cannot identify long-range dependencies that vanish on short sequences.

|Arm|Committed|Qualified|Acq labels|Whole-run CPU s|
|---|---:|---:|---:|---:|
|Short only|48|12|3840|0.2263|
|Full multiscale|48|48|36096|0.4776|
|Small multiscale|48|48|11520|0.2883|
|Adaptive scale|48|48|21504|0.3521|

Independent test lengths 8,16,32,64,128,256. Adaptive stopped at 8/32/128 for 12/18/18 tasks; fixed small multiscale was more economical. Short-only made 36 false commits. All arms preserved parent outputs on fixed retention panel; new functions requalified at length 256. Parent prior oracle requalification not repeated in scale experiment. Actual recurrent developmental steps were not tested.

## Conclusions and remaining work
Informative observations can be more valuable than additional training or learned intervention ranking. Finite observations cannot distinguish hypotheses that agree on all observed inputs. Learn economical experimental design with uncertainty and retention, comparing to fixed multiscale sampling. All examples, grammar, thresholds, scales and seeds supplied by researcher. No native neural continuation, arbitrary primitive discovery, fully parameter/FLOP-matched ADS matrix, self-modifying supervisor or RSI demonstrated. Original checkpoints unchanged. Local protocols precede each individual run; post-pilot controls are paired diagnostic studies, not independent replication. All timings are machine-dependent.

# CDC-B15 — Persistent neural discovery and computational reuse

Coordinator review only. No promotion. Actual B14 working state and unarchived optimizer branches unavailable; actual B13 direct-fit parent and full archive recovered and verified (1,052/1,052 manifest entries). Independently reacquired B14 endpoint-distance and AND functions; this is a B13-derived fallback, not original B14 recovery. A15 actual implementation unavailable; independent restricted Gauss–Newton experiment, not A15 replication. Reviewed PR54 and 58–63. PR54 retracts the original P/H no-improvement result because conflicting outputs imposed a ceiling.

## Native acquisition and discovery

19 -> 30 callable functions, plus inherited GCD; 71,050 -> 71,114 parameters (one task embedding, no additional MLP units). Two independently reacquired functions, six shared-root programs, two conditional programs, one shifted-distance primitive. Explicit scheduler and categorical branches, no external inference-time arithmetic solver. Search over 94,774 candidate root semantics, 265,875 root-generation trials and 18,481,125 output-template previews; two source functions, each 96 train and 24 dev observations. Unique compatible root in supplied grammar: rem(absdiff(x,y),min(x,y)), equivalent to max mod min with zero guard. Held49/49. Four subsequent related tasks: cold 200,000 previews 0/4; root appended 112,053 previews 4/4; root first 333 previews 4/4, held196/196. Upfront joint discovery10.5261s plus generation1.3544s/native tables .1623s; no lifecycle advantage demonstrated. Conditional follow-up discovers two bounded programs; XOR abstains. AND bitfold skeleton supplied, four train-consistent bit op candidates, selected first. Initial unguarded division failure preserved.

Learned latent comparison three seeds: trained root73/147, hybrid68/147, random diagnostic73/147, exact discovered root49/49 single domain. No learned discovery advantage. Transfer six goals with actual discovered root: five qualify, XOR abstains; active16 vs passive30 labels on five successes, excluding dev/exam and discovery. T/H active each4/18, random3/18, false passes7/10/7. No universal claim.

## Shared machinery and long-horizon preservation

Structural zero-coordinate certificate identifies [1,17,21], selects coordinate1. Add marker to new task tag, clear QKV columns, reuse two existing hinge rows. New clipped abs(x+y-6) consumer. 269 old scalars changed (267 incumbent-inert QKV, two productive MLP coefficients), parameter norm8.62448. Shared71,114 vs dedicated71,501. Observational fit, scalar damped GN12 steps, same-chart Adam/SGD120 steps each49/49 held. Nonintervention3/49; unrestricted Adam60 9/49 and fixed replay11/49. GN1.193s vs chart Adam.1396 and SGD.1172; no optimizer superiority. Structural restriction, not unrestricted plasticity.

Locked final endpoint per precision: 181,116/181,116 full-grid cases (20 old/direct functions, valid divisors) plus1,690/1,690 raw-pair cases (10 neutralizing macros), total182,806/182,806. Separate1,280/1,280 nuisance contexts; donor3,815/3,815; GCD169/169. Raw recurrent product at1,024 passes: ordinary512/512 and initial donor512/512, each524,288 correct intermediate decisions. Shared and constrained GN/Adam/SGD/dedicated retain all512 in both modes, both precisions. B13 release9 74/512 ordinary and63/512 donor; follow ADS72/512 and60/512; unrestricted/replay0/512. Graph tests64/64,2048/2048 nodes,176/176 branches in each mode and precision, explicit schedules. Portable zip independently extracted and checked:5044/5044 neutral cases,169 GCD,64/64 raw1024 per precision. No arbitrary-horizon guarantee.

FP64 six-output root cache batch64 74.762->28.496ms, 2.62x execution speedup; no storage saving from cache. Shared/dedicated/composed shifted-distance batch64 3.285/2.652/14.616ms. Not full lifecycle cost or DRAM measurement.

## Matched controlled curricula

327 scalars, 2 original and five new tasks, three paired seeds, 54 primary (18 conditions) plus27 fixed-control curricula. P old law supplied; updates recorded as transition. Researcher-authored heuristic not live researcher. Separate heads, held49 lattice and256 continuous; per-task RMSE <=.05. No all-seven endpoint. Learned scorer225 scalars selects replay all45 stages. Results in summary.csv; fixed fitting38/63, programmed ADS34/63, learned ADS26/63. Conventional readout refit13->45/63. Main 13,500 candidate updates,14,720 backward calls,158 fits, plus pilot/initialization. Not full native matrix, no procedural/self-modifying architecture, no fully matched supervisor architecture. 148.89 measured completed-phase CPU seconds, incomplete lifecycle/interrupt cost. No custodial sealing, finite arithmetic domain previously studied; independent new splits and contexts.

## Evidence and reproduction

Full archive in conversation; includes exact runtime, prospectively registered experiments, actual weights and failed branches, measurement tables, source and GIFs. Library quota blocked major archives; four small metadata files uploaded. This Git checkpoint includes a compact measured aggregation and executable audit reading extracted evidence, not original binary weights. Verify archive before extraction, run audit.py path/to/B15/work. Read REPRODUCE.md in archive for exact reproduction. All 1,237 new manifest entries verified. Original B13 complete SHA f2491546c14c21f56f173f229c9d0406430ad41b5dd9814cddb0358310b3df98. Parent direct-fit SHA 2a4d4642654e15d8210628b1934b3f6ba2444ea6a5d3ae8a259cf4d748903cde. Locked final15.pt SHA 2b8b93206ffbb6513cb0b483f5f8f8d3a2a8116ab39a0028ddb06ab220d2e236.

```
7104cef3f60007b0f4a3726e788a214cca3f1de60503191ff1934c40e3266d7b  CDC-B15-complete.tar.zst
5c772f7cade109c2aa97ef30a0aa5515c824f9e3f4b9ed1ab86708a596b73535  CDC-B15-native-witness.zip
a4455abf15d55ee5c31e1ce977726d0611b3c57507ee69379abffb77afb7ea0a  CDC-B15-report.md
061f4f1e34f978cdfb7f80abcb53f3f1a7ff4d95940d0bc9544337168ae285d9  CDC-B15-scientific-GIFs.zip
b0586e818874214cffcc31010600f2dfe3b8215ceb482bd9612ca161fa85278c  CDC-B15-source-results.zip
6a2af9cdaf3171e645c6a9136ea2fe6047d20c1bcd78ab6e9a15a203beb9dce6  SHA256SUMS
```

## Public synthesis

We investigated whether a neural network could discover a useful calculation before learning all the mathematical problems that depend on it. Starting from an actual earlier mathematical transformer, we searched for a hidden intermediate computation, meaning a calculation that several different answers share. The search found one consistent relationship. Reusing it solved four additional problems with 333 candidate tests, compared with 200,000 unsuccessful tests without prioritizing it. Finding that relationship originally required substantial computation, so overall savings are not established.

We also found an unused internal coordinate and used it to teach the network another calculation without widening its layers. The old computation survived 1,024 repeated operations, including independently recombined operands. Ordinary unrestricted training damaged that stability. In separate small-network experiments, simple mathematical fitting outperformed active supervision, and learned hidden representations failed to reliably recover the intermediate calculation. These results demonstrate useful computational reuse and a restricted way to learn safely. They do not demonstrate unrestricted continual learning or recursive self-improvement.

Social: A neural calculation shared by four new tasks cut marginal search to 333 candidate tests, vs 200,000 unsuccessful tests cold. Reusing an unused coordinate also preserved 1,024-step computation. Initial discovery was costly; autonomous continual learning and RSI remain unproven.

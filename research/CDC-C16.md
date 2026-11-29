# CDC-C16 — Finite-step feasibility and economical verification

Coordinator review only. No promotion or RSI claim. Continues PR67 using actual C15 ordinary development environments, 803-scalar supervisors and Adam states.

## Design and mathematical result
144 fresh contexts: four architectures (tanh, ReLU, sine, diagonal recurrent tanh), T/P/H origins, six C15 follow-up task families, two paired seeds. Same families with new seeds, not wholly novel families. Six one-step intervention recipes (normfit/train/replay/projection/GN/transport), six positive chord scales .125,.25,.5,1,2,4, and no-op. Separate task heads; nonzero scaled chords reset momentum. All direction construction costs charged to each chord policy. Four-step recurrent development, 20-step wider examination, 64 inputs. Relative observed RMS gate .08 new train and calibration, .04 incumbent calibration drift. No historical sealed labels.

For smooth hidden activation with |phi'|<=1, |phi''|<=M2 and |phi'''|<=M3 and fixed diagonal recurrence r, along a finite weight chord let B_t=|x_t D_W^T|+r B_(t-1), C_t=M2 B_t^2+r C_(t-1), D_t=M3 B_t^3+3 M2 B_t r C_(t-1)+r D_(t-1). Head V+s D_V gives first-order output remainder bound C_t|V|^T/2+B_t|D_V|^T, second-order D_t|V|^T/6+C_t|D_V|^T/2. For ReLU nonrecurrent use exact scalar activation kink remainder, not a smooth Hessian. For predicted output z and bound b, actual absolute error >= max(0,|z-y|-b). Reject endpoints whose lower RMS exceeds observed threshold. These are finite chord certificates on observed inputs only, not arbitrary optimizer trajectory guarantees or certified floating-point intervals.

## Primary results
5,184 nonzero finite chords independently audited after lock. All-bank rejection counts first4,241, second4,407; zero observed-feasible or wider-qualified rejected in this panel. All pointwise inequalities satisfy numerical slack. Both screens calculate both derivative sets; no separate curvature-cost claim.

| policy | qualified /144 | false accepted | full metric evaluations | decision CPU s |
|---|---:|---:|---:|---:|
| exact first-valid |34|56|2672|.904650|
| first bound |34|56|543|1.379799|
| second bound |34|56|425|1.341102|
| incremental prefix |34|56|90|.671189|
| exhaustive best calibration |37|53|5328|1.504037|

432/432 exact selected weight+momentum matches for screened vs direct. Prefix uses nonnegative partial squared-error sums, stops once full-panel error budget impossible. Candidate time positions156928->31328; these counters exclude parent evaluations and derivative overhead. Common direction generation .908770s per chord arm. All first-valid policies accept90, abstain54; 56 false accepts,15 absolute old+new correct. Derivative screens slower despite fewer full trials.

## Fresh 72-context cache follow-up
All 288/288 selected states match,16 qualifications,30 false accepts per method. Cached parent responses and normalization, reused smooth derivative coefficients across scales (ReLU uses crossing-aware bound separately). Cached prefix checks known labels; no new active observation query claim.

| method | full/partial trials | bound skips | candidate time positions | CPU s |
|---|---:|---:|---:|---:|
| original exact |1228|0|84032|.459463|
| cached exact |1228|0|84032|.212938|
| cached first |262|966|16544|.253015|
| cached second |198|1030|11328|.219429|
| cached prefix |1228|0|13540|.155137|

No skipped bound candidate qualifies on observed or independent tests. Prefix counts all 1228 visits in this follow-up; primary counted completed metrics. Strong cached exact comparison: prefix reduces candidate positions83.9%, decision CPU27.1%, about9.9% including common .370635s direction generation. Cached second-order remains slightly slower than cached exact. Single timing order, no repeated timing confidence interval or lifecycle proof.

## Learned developmental judgment
Actual eight starting 803-scalar supervisor histories and Adam states; 84 historical ordinary contexts,3024 new chord records. 16 branches×100 Adam updates×16 examples=1600 updates,25600 exposures; updated targets max observed chord gain per recipe, replay targets original full-action gains on same six outputs. Equal update/minibatch counts, differing objective explicitly. Eight hybrid protected branches bitwise unchanged first seven rows. Development2.88216s incl training2.01376s. Same candidate repertoire, first-valid ranking:
trained frozen/replay/updated36/35/35 of144, false54/55/55, mean regret3.048871/1.506235/.898783; hybrid35/33/33, false55/57/57, regret3.387272/2.102381/1.563443. Fixed order34/144, false56, regret.897732. Reduced extreme regret not transferable improvement in qualification or economy. No RSI.

All 18 ADS control cells sampled on full original action repertoire, 48 contexts/cell. T/P/H: conventional0/0/0, fixed0/0/0, researcher12/11/11, programmed12/11/11, trained frozen11/13/11, hybrid frozen13/12/11. P-origin edits are transitions; different initial information. Researcher authored rule; programmed external. Short gradient budget, not general inferiority. No matched neural programmed supervisor or latest native transformer/procedural/self-modifying factorial. Chords exclude expansion. Fresh learners, not persistent native lineage continuation. Independent generated panels not independently custodial.

## Integrity and evidence
Initial wildcard import shadowed output directory, writing 601 new/replaced working files into C15. Recovered as C16 and restored every overlapping file from unchanged C15 archive; all2985 parent manifest entries match. Immutable archive SHA256 unchanged: 4e0513ee6d219c7cd32d1d7a9bbaf8052525e01b7363111616cef4c70a3317e0. As-executed source retained, DO NOT RUN; corrected c16.py explicitly rebinds output directory. Follow-up first launch failed on module name collision before execution; corrected. All2,066,688 saved scalar outputs reloaded bitwise,720/720 selected state+momentum matches. 216 held contexts,2808 decisions. 911 manifest-covered files. Primary45.4983s, development2.8822s, follow-up7.7609s process CPU, subtotal56.1414s, excluding independent reload/setup/archive and previous C15 development. No exact FLOP or complete lifecycle match.

Library folder C16 created; audit and archive locks uploaded. Quota rejected full report, communication, manifest and archives. No old evidence deleted. Verified downloadable artifacts in research conversation:
- CDC-C16-evidence.zip 925a8f5e9391e100ac150c0bf55e3cdb7853e9a3b4c69ee22151440565e8d250 (10,705,953 bytes)
- CDC-C16-source-results.zip 1fd78e654e748074c3b4ac61be1165a366ad307d226699d9b32fa9ed1f147741
- CDC-C16-training-handoff.zip 533bd20d99e75fbe07b8732a8657677dba117b9c213f8fb519dd4ae46818625b
- CDC-C16-scientific-GIFs.zip e8db6d373cde81f79a6d9636a9d93f850d55551390f0d2fb51e159739f60cc71

Reproduce in sibling cdc_c16, cdc_c15 and c15parents directories: c16.py, followup.py, audit.py. Do not execute original faulty script. Training-only archive excludes held contexts/exams.

## Public synthesis
We investigated whether a neural network supervisor can avoid unnecessary experiments before changing a network. A mathematical bound limits how far a proposed weight change could move the network's answers. We tested such bounds across four network architectures, including recurrent networks that feed internal state into later computations.

The bounds rejected thousands of unsuccessful proposals without changing any selected model, but calculating them cost more time than directly checking the answers. A simpler method worked better: stop checking a candidate as soon as its accumulated error exceeds the allowed total. On 72 fresh cases, this reduced evaluated candidate positions by about 84% and decision time by 27% compared with an already optimized direct check. All selected weights and optimizer states remained identical.

That does not mean the selected networks were reliably correct on new inputs. Only 16 of 72 cases qualified independently. Learned intervention ordering also failed to beat simple fixed ordering consistently. The next challenge is choosing reliable, productive changes rather than merely rejecting impossible ones cheaply.

Social: We screened nonlinear neural changes with mathematical bounds. They safely rejected thousands of candidates but were slower than direct checks. Early stopping cut candidate evaluation positions 84% and decision CPU 27% on 72 cases, with identical selected models.

No persistent promotion or merge requested.

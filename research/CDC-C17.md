# CDC-C17 — Generalization through observation support and computational accessibility

Coordinator review only. Continues C16 PR80. No promotion or RSI claim.

## Primary study

Actual historical C15/C16 supervisory checkpoints loaded (24 policy files, including C16 updated and replay branches; C16 frozen = C15 updated). All 2985 C15 and 911 C16 manifest entries verify unchanged. No new supervisor training. Fresh C15-style learners, not historical native transformer continuation.

72 contexts = tanh/ReLU/sine/diagonal recurrent tanh × T/P/H origins × six held target definitions. One paired seed per architecture/family; origin contexts related. Initial 16 fit+16 calibration sequences on v=0; 16 extra sequences per matched arm, recurrent horizon4. Common 16 broad confirmation sequences, exam96 at scale2 and horizon20 for recurrence. Six regimes ×13 actual actions, 5616 candidate outcomes,2160 decisions. Input geometry uses generic polynomial features; representation geometry uses actual hidden+candidate-bank features and regularized block leverage; fixed committee uses eight ridge fits, not sequential adaptive labels. Only selected pool labels evaluated; no teacher expressions supplied to selectors. Separate old/new heads. Qualification new RMS<=.08 and old parent-relative drift<=.04. All choices locked before fresh held labels.

| Evidence | first qualified /72 | first false accepts | confirmed qualified | confirmed false | available | confirmed CPU s |
|---|---:|---:|---:|---:|---:|---:|
| No extra |2|53|6|0|6|4.4223|
| Narrow random |2|50|7|0|7|6.9641|
| Broad random |18|29|28|5|31|5.4137|
| Input geometry |21|22|30|4|32|5.5585|
| Feature geometry |30|8|30|4|34|6.6097|
| Disagreement |18|30|24|4|26|5.5541|

Equal extra scalar slots2016, confirmed total8064 per matched arm. Broad random vs narrow +21 paired,0 lost. Feature geometry vs random +3,-1,27 both pass,41 both fail. Geometry selection CPU1.3821 vs random.0216; input.4268, disagreement.2404. Mean original/narrow/random/input/geometry/disagreement feature ranks9.931/10.083/11.847/11.917/11.917/11.736. Full bank computed for all methods; per-policy timings sum actual visited candidate costs, selection and decision overhead, not independently executed online timing. Best calibration geometry33/72,5 false,936 visits. Absolute old+new qualifications confirmed narrow1,random10,feature12. Gate and history/radial 0/12 per family for every policy; no available declared candidate passes. Bounded failure, not universal nonrepresentability.

Full18 ADS conditions on broad random. T/P/H per24: conventional0/0/0, fixed1/1/0, researcher6/5/4, programmed confirmed10/9/9, trained single-action7/5/7, hybrid single-action8/6/5. Unequal proposal and confirmation costs; short training control. Historical learned top3 confirmed ordering (same max3 visits): trained frozen/replay/updated24/24/24, false7/7/6, regret.3004/.3007/.3143; hybrid27/26/26, false4/6/4, regret.2992/.2873/.3096. Hybrid frozen27/72,4 false,162 visits,1.7016s vs full deterministic28/72,5 false,714 visits,5.4137s. No historical training-cost advantage or transfer gain from C16 updates established.

## History-access follow-up

18 fresh recurrent parent/task contexts, three origins × three target classes × two paired draws = six independent mathematical target draws. Unknown lag1..3, delayed ridge, sum current+delayed, product current+delayed. Nine ordinary sequence probes alter one lag at a time; exact dependency supports18/18; identical current input with differing past yields output differences .086872–.557807. Current-only insufficiency on these witnesses, not proof of universal native recurrent insufficiency. Generic supplied four-tap input representation; matched80-scalar adapters, current-only masks earlier input coordinates, history-aware sees current+3 lags. Programmed: greedy selection of8 from192 generic features + LS. Trained: random init +300 Adam. Hybrid: selected programmed init +300 Adam, all trainable. Same nominal adapter budget, explicit external history storage, different effective input access. Old network unchanged, separate head; no unrestricted continual-learning claim. Existing native fixed/10-scalar expansion are capacity-unmatched references. Fit64 and calibration32 sequences horizon6; fresh exam96 horizon20 scale2.

| Method | qualified/18 | median held relative RMS | false accepts | CPU s |
|---|---:|---:|---:|---:|
| Native fit |0|.858267|0|.0112|
| Native expand |0|.853783|0|.0293|
| Current programmed |0|.888460|0|.0210|
| Current trained |0|.890414|0|2.3993|
| Current hybrid |0|.919821|0|1.7154|
| History programmed |6|.109013|0|.0239|
| History trained |15|.028304|0|1.7007|
| History hybrid |18|.006582|0|1.6995|

Hybrid6/6 each family, trained6 delayed/6 sum/3 product, programmed3/3/0. Worst hybrid .079374 near .08 cutoff. Old exact parent-relative retention structural; only8 hybrid cases also absolute old correctness. Supplied history interface, not invented automatically. These delayed input targets simpler than primary lagged recurrent hidden target; no repair of all primary failures. Discontinuous gate unresolved. No timing replication.

## Integrity, accounting and scope

Primary65.68085 CPU s, follow-up8.30090, audit1.38535, sum75.36710s excluding historic development, packaging, initial checks. 44064 primary candidate updates,6912 fits,6480 Jacobians;21600 adapter Adam updates. All2937600 saved scalar outputs bitwise reloaded,90 selection hashes verify; 839 manifest-covered files. Two invalid launch requests before execution; reduced screen prospectively from planned144 to72 and deferred new supervisor training. Single paired seed groups, supplied initial knowledge differs, P-origin gradients transition to hybrid/trainable. Researcher arm authored rule. No full native/transformer, procedural/self-modifying or supplemental18-way cross; no independently custodial sealing. No historical reserved examination labels selected against. Library C17 folder created; upload quota/path errors block artifacts. Full archives in conversation. No prior evidence deleted.

## Archive locks
- CDC-C17-evidence.zip d5dc431d3c9553220006fa7f96daf06e4a13ad455c0abc853993ad8b4087bd46 (16656935 bytes)
- CDC-C17-source-results.zip f876b1c98030e69c282d04b5d3fd3c16beea3bd3c58e449ce50e9f6733bcf95d
- CDC-C17-training-handoff.zip 3ab4761a64333f1ad75faf6d054289d9cea4d4d7d89c364acf60aafebcccc1d0
- CDC-C17-scientific-GIFs.zip e52e784c587c63c969dec4ee0acc2786298794b992185c0c334b376a3c0bb1c3

Reproduce with actual C15/C16 sibling dirs: study.py tanh/relu/sin/rec, history.py, audit.py, animate.py. Training-only handoff contains ordinary panels and initial parents, no exam arrays. No merge requested.

## Public synthesis

We investigated why neural networks can appear to learn mathematics but fail on unfamiliar inputs. Generalization means using acquired knowledge correctly beyond the examples used during learning.

We tested 72 learner contexts across four neural architectures. Giving a network more examples along the same restricted input line produced only seven qualified acquisitions. The same number of examples sampled across the wider input space produced 28; choosing examples using mathematical coverage produced 30. Checking a separate set of wider examples also reduced false acceptances, changes that looked successful but failed independent tests.

Some failures persisted regardless of observation selection. We tested new tasks that depend on earlier inputs. By changing one earlier input at a time, we identified the delayed dependency in all 18 parent/task contexts. With the same 80-parameter adapter budget, current-only models solved none; history-aware trained models solved 15, and hybrid models solved all 18. The old network was left unchanged.

These results distinguish missing evidence from missing computational access. We have not demonstrated general learning of arbitrary mathematics or recursive self-improvement.

Social: More examples aren't always better. With equal label budgets, broad observations raised neural acquisition from 7/72 to 28/72. History-aware adapters solved 18/18 paired delayed-task cases versus 0/18 current-only models. Missing evidence and missing information access are distinct.

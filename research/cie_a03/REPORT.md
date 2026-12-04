# CIE-A03 / URD08 — Functional integration and generalization

Agent A; 2026-12-04. Executed from the exact A02 balanced-200 checkpoint, 97,417 parameters, age 200→250. No expansion or restart. ce03-250 selected as exploratory continuation only; no qualification promotion.

## Results

Same 32 rows per update, identical parent optimizer/RNG and batch hashes. Answer-weighted autoregressive CE compared with the same objective plus 0.25 signed actor/recipient logit-margin variance across four equivalent formats. Both arms trained 50 updates under manual supervision every 25. Held identity pairs excluded from training. Taught new phrasing and dialog explicitly educated; held prefix and reversed question order not trained. All panels developmental.

| Metric | Parent200 | CE225 | CE250 | Consistency250 |
|---|---:|---:|---:|---:|
| Old joint exact /96 |92|80|94|17|
| New question exact /96 |46|96|93|96|
| New question both roles /48 |0|48|45|48|
| Taught prefix exact /96 |42|90|93|96|
| Held prefix exact /96 |22|48|62|66|
| Held prefix both roles /48 |0|0|24|18|
| Taught dialogue correct history /96 |15|96|89|96|
| Taught dialogue both turns free running /96 |12|96|89|74|
| Reversed dialogue free running /96 |0|0|0|0|
| Arithmetic /48 |7|7|7|8|
| Definitions /16 |2|2|2|2|

Both fail registered transfer criteria; consistency breaches preservation floor. CE250 retained for continued exploration, with all rejected states preserved. Aggregate retention is not per-item preservation.

## Causal result

Registered post-training before execution. On all 96 held reversed dialogue rows with correct histories, replace only the pointer query at answer onset with a taught-format donor of the same scenario and role; generate all following tokens natively. Native first token 22/96, same-role donor 87/96, opposite-role donor 7/96, identity donor identical to native. Full exact remains 0/96 in every intervention. Taught donor native first and full exact 89/96. Example: previous recipient answer Bob, actor requested; native "bob is the recipient .", patched "alice is the recipient .", expected "alice is the actor .". Separates routing from subsequent expression failure; externally selected donor is diagnostic, not deployable. State digest unchanged. Full replay of both arms matches stored digests at 225 and 250.

## Collective transfer and limitations

Reviewed #243 role relay and cue-insertion failure, #240, #239, #238, #234, #233, #235–237, #217/219 and recent T05 summaries through 825. NEON collective README and prior A01 source recovery inform this complementary experiment; not full recovery of NEON-AR v2, Lean proofs or independent replication. #243 constructed positional role relay is not directly copied; A03 tests learned functional invariance with a strong same-pointer control. EDI's reuse-cost distinction motivates separate lifecycle accounting.

Q00 partial replay; Q01 restricted native generation; Q02/Q03 weak; Q04/Q05 restricted taught-role evidence; Q06 causal onset control; Q07/Q08 unqualified; Q09 bounded taught dialogue only; Q10 fails reversed order; Q11–14 unqualified; Q15 aggregate retention and replay only; Q16 prior insertion evidence; Q17–19 unqualified. Single seed, synthetic fixed vocabulary, no sealed test or independent replication. No general intelligence or economic claim.

100 non-replay updates (50 selected, 50 rejected), 100 full replay and four one-step verification updates. 57,040 nonpadding next-token targets non-replay, 57,040 full replay. Measured training 1.581s, boundary audits 7.387s, replay 1.329s, causal 0.544s. Full lifecycle FLOPs, engineering, supervision and initial one-step replay costs not measured.

## Recoverable implementation

Decode `source.zip.b64` with `base64 -d source.zip.b64 > source.zip`; verify SHA256 `fa22e7693ad72c7109a1fb383a1b9f468236d29cca41e785e67340ba0f559de6`, then unzip. Contains actual experiment.py, causal03.py, replay.py, registration hashes, replay results and checkpoint manifest. Inherited run.py, pointer.py, paired.py and factorial.py in ../cie_a02 verified identical Git blob hashes to local copies. Copy them into the same directory as decoded scripts; use parent balanced-200.pt, pointer-150.pt, margin-075.pt from the full A02/A03 archive. See PROTOCOL.md and SUPERVISION.md. Python/PyTorch 2.10.0 CPU, two threads, deterministic algorithms. Replay: `python replay.py`; causal: `python causal03.py`. Clean training copy: `python experiment.py 200 baseline`, `python experiment.py 200 train`, inspect boundary, `python experiment.py 225 train`.

Full local archive CIE-A03-CHK03-full.zip SHA256 18f6a71a0d2de84b1c61fa8425c3e80808d5cf9ad62f79c1cf8b8010777c4c2f. Source and raw audits archive CIE-A03-CHK03-source.zip SHA256 f9d61dd9a0ab8a0ba073eacf737ef536d90e7c1618cd75b8bbb5e96c3d580b87. Selected ce03-250.pt SHA256 c1265a48cc78289351849fcadce1081e54ef153a71005f5edefa1b938b3c73ef. Binary checkpoints and raw generation audits are not in GitHub; recover via delivered full archive. Full detailed report is inside both archives.

Next: content-conditioned persistent query carrier controlling both entity retrieval and response semantics, compared with strong conventional mixed-history training; same CE250 parent. Register independent factorial populations and a sealed evaluation. No new architecture executed in this checkpoint.

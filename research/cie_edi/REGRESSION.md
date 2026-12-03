# Regression instructions

## 1. Evidence integrity (original checkpoints are never modified)
```bash
cd research/cie_edi/handoff
sha256sum -c SHA256SUMS                 # 29 entries, all OK
sha256sum checkpoints/*.zip
# CIE-EDI01-neural-development.zip       94d6ef0f…
# CIE-EDI02-recurrent-semantic-memory.zip d81dd40e…
# CIE-EDI03-endogenous-construction.zip  35b12d49…
# CIE-EDI04-neural-controller-edit.zip   c567ac53…
```
The outer handoff archive `CIE-EDI-Lean4-handoff.zip` had SHA-256
`05fad7639408c3a6be970e9a050b533bb7ed6a5ae894cb4208a7f512b4292a14`.

## 2. Independent Python replay (Python 3 + NumPy)
Extract each original archive into its own empty directory **outside** `handoff/`, then run
the README command there:
```bash
W=$(mktemp -d)
for k in 01 02 03 04; do mkdir -p $W/EDI$k && unzip -q handoff/checkpoints/CIE-EDI$k-*.zip -d $W/EDI$k; done
# In each extracted directory (see its README): python3 run.py ; EDI01 also: python3 transfer.py
# Compare against the preserved originals:
cmp <replayed>/results.json handoff/EDI0k/results.json
```
Replays from this session reproduced all four `results.json` files and EDI01's
`transfer.json` byte for byte.

## 3. Lean build and audit
Toolchain: `leanprover/lean4:v4.24.0` (pinned in `lean/lean-toolchain`). There are no package
dependencies (`lake-manifest.json` lists none).
```bash
cd research/cie_edi/lean
lake build                                  # 25 jobs, ~43 s; must end "Build completed successfully"
lake env lean EDI/Audit.lean > logs/axioms.txt   # every theorem: ⊆ {propext, Classical.choice, Quot.sound}
lake env lean EDI/Deps.lean                 # direct dependency listing (logs/deps.txt)
grep -rnE '\bsorry\b|\badmit\b|^axiom |native_decide' EDI/   # must print nothing
```
Acceptance checks:
- `grep -c "^'" logs/axioms.txt` equals the number of `#print` lines (233).
- `grep -E "sorryAx|ofReduceBool" logs/axioms.txt` prints nothing.

## 4. Regenerating certificates from evidence
`EDI/CertData.lean` is generated from the handoff JSON. Its header records the source
SHA-256 values.
```bash
cd research/cie_edi/lean
python3 -I scripts/gen_certificates.py ../handoff
git diff --exit-code EDI/CertData.lean     # unchanged evidence ⇒ unchanged data
lake build EDI.Certificates
```
If the evidence changes, a certificate theorem fails to build rather than silently
passing.

## 5. EDI05 consolidated machine (`edi05/`)
The originals are only read: each checkpoint zip is extracted into a temporary directory.
```bash
cd research/cie_edi/edi05
python3 -I regress_originals.py ../handoff/checkpoints results/original_replay.json  # 4/4 byte identical
for e in gates edi02 edi03 controls main overflow capacity; do python3 -I run.py $e; done
python3 -I report.py          # must print "ALL PASS"; writes results/summary.json, SHA256SUMS
sha256sum -c SHA256SUMS
```
Kernel certificates about the persisted state (separate target; the store check alone takes
about 10 min of kernel evaluation):
```bash
cd ../lean
python3 -I scripts/gen_edi05_certificates.py ../edi05/results/edi05_state.npz
git diff --exit-code EDI/E05CertData.lean   # unchanged state ⇒ unchanged data
lake build EDI05Cert
lake env lean EDI/Audit05.lean > logs/axioms05.txt
```
If the persisted state changes, `edi05_store_checked` or `edi05_modules_checked` fails to
build. Each EDI01–04 regression that EDI05 reproduces is listed in `edi05/README.md`
under "Regression".

## 6. EDI06 (`edi06/`, stacked on EDI05)
```bash
cd research/cie_edi/edi06
for e in regress controls persist main sparse sketch; do python3 -I run.py $e; done
python3 -I report.py          # must print "ALL PASS" (23 checks)
sha256sum -c SHA256SUMS
cd ../lean
python3 -I scripts/gen_edi06_certificates.py ../edi06/results/edi06_n4_store.npz \
    ../edi06/results/edi06_n5_store.npz ../edi06/results/edi06_state.npz
git diff --exit-code EDI/E06CertData.lean
lake build EDI06Cert && lake env lean EDI/Audit06.lean > logs/axioms06.txt
```
`main` reads the persisted EDI05 state (`../edi05/results/edi05_state.npz`, SHA-256
`79307f21…`). It re-runs the EDI02 and EDI03 regressions through the EDI06 datapaths and
re-certifies the 488 migrated EDI05 modules (C6.b).

## 7. EDI06S (`edi06s/`, stacked on EDI06)
```bash
cd research/cie_edi/edi06s
python3 -I run.py regress; python3 -I run.py main06; python3 -I run.py controls
for n in 4 6 8 10; do python3 -I run.py geometry $n; done
python3 -I run.py persist     # n = 4, 6 S2+retain node tables for C6S
python3 -I report06s.py       # must print "ALL PASS"
sha256sum -c SHA256SUMS
cd ../lean
python3 -I scripts/gen_edi06s_certificates.py \
  ../edi06s/results/edi06s_n4_retain.npz ../edi06s/results/workload_n4.json \
  ../edi06s/results/edi06s_n6_retain.npz ../edi06s/results/workload_n6.json
git diff --exit-code EDI/E06SCertData.lean EDI/E06SCertChunks.lean
lake build EDI06SCert && lake env lean EDI/Audit06SCert.lean > logs/axioms06scert.txt
lake env lean EDI/Audit06S.lean > logs/axioms06s.txt
```
`main06` re-runs the full EDI06 `main` experiment (EDI05 migration, construction,
reorganization) through EDI06S and compares every EDI06 state field bitwise.

## 8. EDI07 (`edi07/`, stacked on EDI06S)
```bash
cd research/cie_edi/edi07
python3 -I run.py regress       # EDI06 regress+controls identical; lemma memory off == EDI06S bit for bit
for n in 6 8 10; do python3 -I run.py learn $n; done   # exports results/rules_n{6,8,10}.json (config L)
python3 -I run.py transfer      # n = 6 memory migrated into n = 8, 10
python3 -I run.py controls      # corrupted-lemma control; exports results/rules_corrupted.json
python3 -I report07.py          # must print "ALL PASS"
sha256sum -c SHA256SUMS
cd ../lean
python3 -I scripts/gen_edi07_certificates.py N6=../edi07/results/rules_n6.json \
  N8=../edi07/results/rules_n8.json N10=../edi07/results/rules_n10.json \
  Corrupt=../edi07/results/rules_corrupted.json
git diff --exit-code EDI/E07CertData.lean
lake build EDI07Cert && lake env lean EDI/Audit07Cert.lean > logs/axioms07cert.txt
lake env lean EDI/Audit07.lean > logs/axioms07.txt
```
`learn 10` takes about 45 min on one core. The other experiments take minutes to about
an hour each. The diagnostic `edi07/diagnostics/instance_only_probe.py` is post hoc and
is not part of the checked results.

## 9. EDI08 (`edi08/`, stacked on EDI07)
```bash
cd research/cie_edi/edi08
python3 -I run.py regress       # EDI06 regress+controls, EDI06S, EDI07 reproduced; mechanisms off == EDI07 bit for bit
python3 -I run.py admit         # trust boundary; exports results/admit_offered_n{6,8}_*.json
for n in 6 8 10; do for s in 0 1 2; do python3 -I run.py lazy $n $s; done; done
for s in 0 1 2; do python3 -I run.py judge 8 $s; python3 -I run.py judgeacq 8 $s; python3 -I run.py history 8 $s; done
for n in 6 8; do for s in 0 1; do python3 -I run.py acquire $n $s; done; done
python3 -I run.py knowledge
python3 -I diagnostics/const_admission_probe.py
python3 -I report08.py          # exits 1 on any integrity failure; writes TABLES.md, SHA256SUMS
sha256sum -c SHA256SUMS
cd ../lean
python3 -I scripts/gen_edi08_certificates.py \
  Admit:N6Intact=../edi08/results/admit_offered_n6_intact.json \
  Admit:N6Semantic=../edi08/results/admit_offered_n6_semantic.json \
  Admit:N6Structural=../edi08/results/admit_offered_n6_structural.json \
  Admit:N6Multi=../edi08/results/admit_offered_n6_multi.json \
  Admit:N8Intact=../edi08/results/admit_offered_n8_intact.json \
  Admit:N8Semantic=../edi08/results/admit_offered_n8_semantic.json \
  Admit:N8Structural=../edi08/results/admit_offered_n8_structural.json \
  Admit:N8Multi=../edi08/results/admit_offered_n8_multi.json \
  Rules:ConstN6=../edi08/results/rules_L_const_n6_s0.json \
  Rules:ConstN8=../edi08/results/rules_L_const_n8_s0.json
git diff --exit-code EDI/E08CertData.lean
lake build && lake env lean EDI/Audit08.lean > ../edi08/logs/axioms08.txt
lake build EDI08Cert && lake env lean EDI/Audit08Cert.lean > ../edi08/logs/axioms08cert.txt
```
Wall clock (4 cores): about 8 h for the whole set. `lazy 10` takes about 30 min per seed,
and `judge 8` about 45 min per seed.

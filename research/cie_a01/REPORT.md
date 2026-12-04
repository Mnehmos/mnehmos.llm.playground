# CIE-A01 / URD07 — Checkpoint 01: candidate access is not role binding

Agent A, new independent lineage, 2026-12-04. Initial decoder-only transformer 92,808 parameters, 73-token synthetic vocabulary; expanded persistent pointer candidate 97,417 parameters, step 150. No historical weights imported. Seed 20261204. All states retained, including optimizer and RNG. Temporary comparison arms, not additional canonical lineages.

## Recovered evidence
Read PRs 233–237, 232 and 219; inspected NEON-UNI01 EVIDENCE_LEDGER.md, GLM03 REPORT.md and transfer records, UNI01 README and ANLU REPORT.md, and GLM02 neon_mechanics.py. The latest GLM03 report identifies phrasing-specific access and preservation failures; UNI01's Q1 sealed C/D score 21/200 and 19/200 despite much better dev scores; ANLU demonstrates partial concept structure, not general grounding; NEON-UNI01 reports native ALU/transport and workspace advantages, but not full held-out language qualification; EDI08 reports dependency-local refinement benefits and negative economics for caching. GLM01–03 self-verified only. No imported checkpoint or independent Lean replay in this run. Collective recovery remains partial; no claim of independent verification of historical results. 

## Experiments
V1: identical initialization and examples, conventional full causal next-token CE vs answer-weighted CE vs answer-vs-foil margin auxiliary. Three 25-update blocks. Margin failed to improve role binding: at 75 all arms predicted the same name for 96/96 jointly held-out rows, 5/96 first-token accuracy, 0/48 opposite-role pairs. Margin and conventional 3/96 exact; weighted 2/96. Diagnostic gradient on one batch was live and positively aligned with answer CE (cos .847), suggesting that increasing the same objective alone was not an established remedy.

Amendment 01: continue exact margin-075 learner, preserving incumbent optimizer/RNG. Add zero-gated causal pointer residual (4,609 params), compare with same-size dense residual and unexpanded plain model, identical answer-weighted CE and batch stream. Exact logits at insertion on checked batch, zero causal future perturbation; repeat of first optimizer update from restored state matched within each architecture. The pointer scores all prior tokens, scatters mass to vocab, and adds g*log(1+V*p). No identity mask, answer or role tags, or external runtime execution. Both added projections became trainable after gate opened.

| joint held-out | pointer | dense | plain |
|---|---:|---:|---:|
| 100 exact | 3/96 | 3/96 | 3/96 |
| 125 exact | 31/96 | 10/96 | 10/96 |
| 150 exact | 46/96 | 7/96 | 7/96 |
| 150 both opposite-role questions correct | 1/48 | 0/48 | 0/48 |

At 150 pointer exact: training support 50/96, held pair 47/96, held syntax 48/96, joint 46/96; math 5/48, dictionary 3/16. Dictionary first token 15/16, not semantic qualification. Joint first accuracy equals exact. Registered pair-joint improvement criterion fails. No promotion as a qualified role binder.

## Causal audit
Same checkpoint gate ablation: candidate membership 96/96 -> 14/96; joint exact 46/96 -> 7/96. Both registered diagnostic thresholds met. Gate restoration exactly restores logits and state digest on tested batch. Yet intact 44/48 pairs emit the same name for both opposing questions; attention correct/foil .4803/.4783. Example: `kira was helped by finn . name the actor .` -> `kira is the actor .`; recipient query -> `kira is the recipient .`. Candidate access is established on this panel; semantic role selection is not. Near-50% exact can arise from choosing either candidate rather than understanding role. For n paired opposite-role prompts, identical predicted identity on a pair gives at most one correct response; if k pairs have distinct answers, total correct <= n+k. Thus aggregate individual accuracy is insufficient to establish role-conditioned binding. 

## Discovery / transfers
A01-D1: margin auxiliary no demonstrated benefit at horizon (negative pilot; not general impossibility). D2: zero-gated pointer insertion initially preserves logits and learns a route (constructed + learned). D3: gate ablation establishes candidate access contribution, but fails to establish role binding. Transfer from collective GLM/ANLU/NEON: distinguish identity accessibility, functional role selection, and free-running expression; asymmetric activation adopted in spirit (zero scalar, live matrices after opening); direct pointer mechanism experimentally tested, not claimed identical to prior shared pointer implementations. No formal Lean result or independent replication.

## Qualification
Q00 partial: persisted states, digest reload, one-step deterministic replay; digest lacks tensor shapes/dtype/architecture, file SHA manifest disambiguates. Q01 partial: native greedy generation on finite synthetic corpus. Q02/03 weak pilot only, math and definitions mostly wrong. Q04/05 fail role selection; Q06 candidate access causally supported on dev only. Q07–Q14 unqualified, no genuine conversational multi-turn memory. Q15 partial insertion preservation, no mature retention test; Q16 partial one expanded mechanism; Q17–19 unqualified. No sealed test, one seed, small synthetic panels, dev reused for supervision, no unseen token identity. Architecture variant gate gradients differ; parameter match not an inference FLOP match. Conventional controls use the same standard decoder and full training budget. Plain control starts same parent for architecture experiment; independent conventional original arm exists through step75. 

## Reproduction / next scientific decision
Use torch 2.10 CPU, run in a fresh directory containing scripts: `python run.py init`; `python run.py 0`; `python run.py 25`; `python run.py 50`; `python diagnose.py`; `python pointer.py init`; `python pointer.py 75`; `python pointer.py 100`; `python pointer.py 125`; `python causal.py`. Manual audits between blocks documented in SUPERVISION.md; do not overwrite existing checkpoint files. Canonical developing candidate pointer-150.pt (not qualification promoted). Next direction: role-conditioned routing independent of identity transport; first compare role-pair contrastive supervision on same parent vs matched continued CE, then require pair-joint accuracy and held-out replication. Do not restart the learner. Complete lifecycle FLOPs, RAM and supervision expenditure unmeasured, no economic superiority claim. 

## Measured expenditure
450 optimizer updates across all arms (150 along developing lineage), 212,487 nonpad next-token targets across arms, 70,829 along learner; plus 6 replay-verification updates, read-only diagnostics. Recorded training wall time 3.796s, boundary evaluation 4.812s (excludes startup, checkpoint I/O and human judgment); 24 checkpoint files, 25,824,699 bytes. Original margin annotations 1,800 foil labels; other arms derive answer targets from same corpus. No additional training data or tokens for pointer branch.

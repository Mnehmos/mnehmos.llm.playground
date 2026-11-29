# CIE-CPU01: Native neural processor — CHK01-R through CHK07

CPU-P is an executed, finite stored-program recurrent SUBLEQ neural processor, not a trained language model. The graph implements instruction fetch, address decoding, arithmetic, memory writeback, conditional branching and absorbing halt; only the same generic affine/activation graph runs on the host. Programs are assembled offline and loaded once. No gradient training. CPU-T/H, general mathematical reasoning, and autonomous graph rewrites remain open.

## Evidence

- Three-ReLU full adder: 8/8 truth cases. Two-ReLU residual and one-threshold residual variants also exact. Each passed 385 additions at widths 1–4096, including carry stress.
- 32-word 8-bit model: NAND 7,824 units, 23,472 expanded coefficients, 63,756 graph bytes; threshold 2,484 units, 8,909 coefficients, 29,799 bytes; scalar 524 units, 1,619 coefficients (1,441 nonzero), 8,126 bytes, depth 18, logical state 261 bits. Each architecture also tested at 64 words. Each arm/capacity passed 512 arbitrary transitions and 401 resident program cases (256 add, 144 multiply, 1 self-modification). Each activation family passed all 65,536 byte subtraction pairs.
- 128-word 8-bit scalar model: 1,946 units, 6,077 coefficients, 30,416 graph bytes. Resident quotient/remainder 480/480, GCD 256/256, LCM 81/81, power modulo 256 30/30, min/max 256/256, absolute magnitude 256/256.
- 256-word 24-bit scalar model: 3,956 units, 12,318 coefficients (10,975 nonzero), 78,390 graph bytes plus 769 bytes packed recurrent state. 400/400 signed addition, 400/400 signed subtraction, 400/400 signed multiplication (six-digit operand bounds and representable products; not identical to the published test set); 512/512 arbitrary transitions. Max halt ticks 8/6/323. Multiplication uses a resident 102-word program, 20-word powers-of-two table and self-modified operand address. Initial test generator stopped at out-of-range product; rejection sampling subsequently enforced registered range.
- Native finite circuit-parameter search: all 8 symmetric truth-label triples correctly classified, four feasible biases found and four infeasible patterns rejected. Candidate is stored in recurrent memory, not patched into immutable graph. No claim of autonomous topology discovery or RSI.

## Mathematical invariant (M+)
For N=2^k, B=2^W and valid state (m,p), fetch a,b,c from memory at p,p+1,p+2 modulo N, reduce addresses modulo N. On nonhalt ticks write r=(m[b]-m[a]) mod B into m[b]. Branch to c if r=0 or r>=B/2, otherwise p+3 modulo N. Last PC is absorbing halt. H denotes hard threshold at zero. Exact integer primitives: equality H(x-i)-H(x-i-1); masked value ReLU(v+(B-1)(s-1))=sv for s binary and 0<=v<B; wrapped subtraction b-a+B H(a-b-1). These imply state closure and exact recurrence by induction, with appropriate integer precision. This is signed-wrapped SUBLEQ, not unbounded integer SUBLEQ.

A fixed finite machine is not Turing universal. A family with unbounded counter resources can conditionally simulate two-counter machines using increment, zero-test, decrement and branch SUBLEQ macros; a fixed expandable-memory architecture remains open. No global CPU minimum proven.

## Reproduction
Run `python research/cie_cpu01/repo_core.py`. Standard-library-only core independently checked 512 random transitions and regenerates the exact scalar32 graph. Expected output:
```
524 8126 29dde0cc135f897042c96baa25b699f78efc3d682fec71885659f22597a69387
```
The full executed source, registrations, result JSONs, serialized graphs and resident program images are in separately delivered CIE-CPU01-CHK07.zip (SHA256 62987894b2b31cfed50e52aae876a771e1a0a2aab60f12fc61c8f9a9a48b1176). This PR contains the independently executed small-core reproducer and evidence ledger, not the entire ZIP. Full per-case traces not retained for all runs; seeded test sources in ZIP regenerate them. Registration is local, not externally timestamped. Runtime/library storage, maintenance, energy and failed development expenditure are incompletely measured. Historical CIE checkpoints not recovered in this checkpoint.

## Literature boundary
A CPU Inside an LLM, arXiv:2611.26450, reports 2.25–2.39M Qwen nonzeros, 100% BF16 ALU-prefix on its 1,200 cases; its pretrained language and normalization infrastructure is not part of our task. No direct replication or equal-system capability claim. Eight HTML full texts and one PDF accessed, not exhaustive line-by-line proof verification. CPU-T and H, autonomous circuit modification, independently replicated evidence, expandable precision, complete economics and competition-level strategy remain open.

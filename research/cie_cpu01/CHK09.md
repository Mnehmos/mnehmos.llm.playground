# CHK09 — Frozen-graph mathematical generalization

Executed 22,884/22,884 cases on the byte-identical CHK08 25-bit CPU-P graph. No training or weight/topology changes. 3,962 computational units, 12,333 stored coefficients, 10,987 nonzeros, 78,486 encoded graph bytes, 801 packed state bytes. Graph SHA256: 8560a23a6cd7bb1a7664d3245bdbcef6c99e99df2e6be8065c7d6988b3566593.

| Suite | Passed |
|---|---:|
| Expanded arithmetic/algorithms/programs | 4699/4699 |
| Advanced math | 1985/1985 |
| Observation-driven finite-difference induction | 600/600 |
| Exhaustive 3-literal variable expression assignments | 13824/13824 |
| Fresh paper-domain arithmetic and Boolean grammar analogs | 1776/1776 |
| Total | 22884/22884 |

Paper-domain analog: 400 each signed add/subtract/multiply (decimal degrees sum <=5 for multiplication), 576/576 Boolean formulas (no textual templates). Separate full signed multiplication 1025/1025 with both operands independently up to magnitude 999999, represented natively as sign and two 20-bit limbs. Division/remainder 307/307; GCD 205/205; integer square roots 126/126; Fibonacci 36/36; factorial 11/11; primality 128/128; cubic evaluation 200/200; modular powers 150/150; modular inverses 256/256; signed 2x2 determinants 256/256; binomial coefficients 91/91; sorting 256/256; triangular numbers 101/101. Random externally assembled new programs 256/256. All 256 three-bit Boolean functions evaluated on all eight assignments (2048/2048 supplied truth-table lookup cases, not synthesis). Exhaustive five-bit majority/parity 32 input vectors, 64 output checks.

Induction: 400/400 exact unseen predictions and degrees from six observations of unknown degree-0–3 polynomials; 200/200 inconsistent sequences rejected. Hypothesis family and inference procedure were supplied, not discovered. Generalization conditional on the function family and numerical range.

All inference executed the same recurrent DAG via generated C lowering, cross-checked against the original DAG evaluator on 256 random full states. Native program counter, loops, memory and absorbing halt. Host assembles programs offline, encodes inputs, decodes output limbs and verifies results. 3,631,724 recurrent ticks; nominal 14,388,890,488 logical node evaluations before compiler optimization. Measured 13.31 seconds summed evaluation time on local CPU after compilation, not a matched LLM latency benchmark. Registrations written before runs locally, not externally timestamped.

Published comparison arXiv:2611.26450v1: reference BF16 ALU-prefix Granite 99.17%, Qwen 100%, 1.33M/2.39M nonzeros; smaller automated variants ~1.07M/2.25M. Both published Boolean grammar scores 100% (576 formulas x 3 text templates) and 64/64 majority/parity. CIE computes mathematical analogs, not identical text tasks. No language understanding, pretrained behavior preservation, open-ended mathematical reasoning, independent topology discovery or recursive self-improvement demonstrated. No speed or global-minimality claim.

Complete locally executed source, graph, per-case registrations, raw results, proofs and checksums delivered in CIE-CPU01-CHK09-expanded-benchmark.zip (SHA256 1d19cf8e4f22d885f8aeb51f26cff79288dd6ad75b64eae1cd523eb0c1226354). This commit records the evidence ledger, not all archive bytes.

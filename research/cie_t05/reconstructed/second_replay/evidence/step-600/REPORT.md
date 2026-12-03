# CIE-T05 replay branch, step 600

The original step-525 binary was absent. I rebuilt the trajectory from the hash-matched step-25 archive and accepted recipes. The reconstructed step-425 through step-500 state fingerprints differ from the prior published states. Step 525 reproduced the earlier four exact fresh responses, including two held-out two-byte values. Updates 526–600 were accepted in three individually supervised 25-update sprints on the replay branch. A later clean replay from the rebuilt step 525 matched all three new weight, optimizer and RNG fingerprints exactly.

| Metric | Rebuilt 525 | 550 | 575 | 600 |
| --- | ---: | ---: | ---: | ---: |
| Original dialogue exact | 9/156 | 16/156 | 13/156 | 15/156 |
| Fresh development exact | 4/72 | 2/72 | 1/72 | 2/72 |
| Fresh complete two- or three-byte replies | 2/48 | 1/48 | 0/48 | 0/48 |
| Fresh swaps solved both ways | 0/36 | 0/36 | 0/36 | 0/36 |

The 600 endpoint was fixed before opening the new test. It scored 0/48 exact and 0/24 complete swaps, with two teacher-forced grounded bytes correct out of 96. On development it produced `y.` and `b.` for two key-pouch prompts. Independent role-switch generation scored 0/24 at 600. The duplicate- and leakage-check records show zero exact prompt overlap and zero whole multi-byte target overlap with accepted training on the new development and test panels.

The first block's source odds stayed invariant under equal-length role changes at fixed query and key positions, as predicted when Q and K see only local token and position embeddings. Contextual training made the second-block head 2 more useful when forced to the correct source. At step 550 it scored 24/144 correct grounded bytes in that diagnostic. At step 600 it scored 51/144, versus 25/144 native and 18/144 shifted-source. First-block head 2 still scored 107/144 with correct routing. Its shifted-source and value-swap controls scored 12/144 and 13/144. The model can use latent source representations under intervention. Native contextual grounding did not qualify.

The 525, 550, 575 and 600 standard eight-head audits consumed 59.05 process CPU seconds combined. The archive includes trial displacement, per-batch training prompts, loss and gradient norms, native generations, shifted-source controls and checkpoint state fingerprints. No candidate was selected from the sealed test.

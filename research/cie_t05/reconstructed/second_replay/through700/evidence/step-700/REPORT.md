# CIE-T05 replay branch, step 700

The verified step-600 binary was available and remained the parent of the accepted continuation. I selected four 25-update sprints individually after examining the preceding boundary. Clean replay reproduced the four new weight, optimizer moment, RNG, and optimizer-group states. The sealed test from step 600 was excluded from development.

| Measure | Step 600 | Step 625 | Step 650 | Step 675 | Step 700 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier dialogue exact | 15/156 | 11/156 | 12/156 | 13/156 | 14/156 |
| Fresh development exact | 2/72 | 8/72 | 7/72 | 6/72 | 2/72 |
| Fresh development entity swaps solved both ways | 0/36 | 3/36 | 2/36 | 4/36 | 0/36 |

The final frozen role test scored 8/96 exact compared with 6/96 for the step-600 reference measured after the endpoint freeze. Both scored zero of 48 full matched pairs. Step 700 generated one full two-byte answer, `wj.`, when asked to read the top line with the two candidates `wj` and `zb`. When asked for the low line with the same candidate placement, it did not give the correct complete answer. The test contains distinct templates, independently held-out multi-byte values and zero exact training prompt overlap. Its hash was frozen before the final sprint.

The late head's forced-source accuracy reached 112/144 grounded bytes at step 700, up from 51/144 at step 600. Shifted-source routing and source value swapping gave 12/144 and 11/144 at step 700. Native teacher-forced accuracy was 23/144. On unassisted free-running development it selected the right first byte on 17/72 prompts. Forcing the late route only at the first output position raised that to 59/72 first bytes but produced just 7 exact replies. Continuing the intervention across the span produced 16 exact replies. The reader acquired substantially more conditional accessibility than the native router could use.

The independent-fitting displacement guard intervened in 14 of the last 25 accepted updates. It reduced the measured positive local guard derivative to nonpositive within 1e-6. Original validation NLL was 2.746, versus 2.775 for the unmodified step-675 trial. The guard did not improve exact replay or fresh grounding relative to that matched trial. All cited intervention results distinguish oracle behavior, native generation, and first-order preservation. I retained the step-700 endpoint and made no post-test selection.

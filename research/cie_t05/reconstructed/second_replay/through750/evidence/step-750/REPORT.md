# Step 750

The step-700 evaluation boundary did not impose a training stop. I resumed from its verified binary and accepted two 25-update sprints, after inspecting the controls at each boundary. Clean replay matched both new states exactly, including optimizer tensors, RNG and parameter groups. The opened sealed test from step 700 did not inform the new decisions.

| Development measure | Step 700 | Step 725 | Step 750 |
| --- | ---: | ---: | ---: |
| Fresh exact replies | 2/72 | 5/72 | 8/72 |
| Both-sides entity hits | 0/36 | 2/36 | 3/36 |
| Complete multi-byte replies | 0/48 | 0/48 | 0/48 |
| Original dialogue exact | 14/156 | 14/156 | 15/156 |
| Contextual head ranks true first source byte first | 21/72 | 29/72 | 29/72 |
| Contextual head ranks true first source byte above present foil | 15/48 | 19/48 | 16/48 |

At step 750, forcing the contextual head onto correct bytes gave 130/144 teacher-forced correct bytes, versus 36/144 native and 10/144 for shifted routing. Swapping source values within the native route reduced it to 6/144. When the oracle intervened throughout free-running generation it produced 36 exact replies versus two with shifted routing. First-byte-only forcing gave 15 exact replies versus eight without intervention. In both oracle variants, 71/72 first bytes were correct. At native decoding the head can often put a target near the top of its ranking, 50/72 among its top three, but frequently prefers the distractor. The independent equal-length development role check still solved 0/12 pairs.

I compared penalizing the worse member of each exact-layout role pair against the same loss averaged across the pair. Both 25-update forks yielded six exact fresh replies and two pairs. The existing margin objective yielded eight exact and three pairs, with better grounded-byte loss. None yielded a complete multi-byte reply. The forks are preserved as counterfactuals. The accepted endpoint remains step 750.

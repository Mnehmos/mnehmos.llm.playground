# CIE-M01 — Mathematics capability per parameter: results

Branch evidence. The draft PR is pending review; nothing here has been merged or independently replicated.
The plan was registered in [`REGISTRATION.md`](REGISTRATION.md) (commit `42c7801`) before any training.
Every number below comes from files written by code run in this session. They are listed in the
tables, and the `results/` and `runs/` files are the primary record. `RESULTS.md` is assembled by
`build_results.py` from hand-written sections and the files produced by `frontier.py`, `analyze.py`
and `accounting.py`.

## Summary

* **Registered outcome H1 (recurrence): refuted.** The looped shared block (L) was beaten on extrapolation by the
  plain 4-layer transformer (T) at 0.1M, 0.5M and 2M parameters, and tied it at 8M. L won at no size.
* **Registered outcome H2 (Abacus-style digit-index embedding, +D): inconclusive for both base arms.**
  T+D vs T was a tie at 2M and a T+D win at 8M. L+D vs L was an L+D win at 2M and an L win at 8M.
* **Phase 3 (T, 8M, 3 seeds, 2 CPU-h training budget each, full 2,000-question files):**
  * Extrapolation mean over 15 modules: **0.0099 / 0.0132 / 0.0105** (mean 0.0112).
  * Interpolation mean over 56 modules: **0.0726 / 0.0707 / 0.0712**.
  * About half of the interpolation figure comes from four True/False modules scored at chance level (≈ 0.50).
    Without them (exploratory, post-hoc), interpolation is 0.0395 / 0.0376 / 0.0383.
* **Accuracy fell as models grew.** Under a fixed CPU budget, the best extrapolation in the study was the
  *smallest* model: T-0.1M at 0.0554 / 0.0352. That run got 15,853 updates; T-8M got 891.
  This frontier is therefore limited by compute, not by capacity. It says nothing about what 8M parameters can
  learn, only what they learn in 0.5–2 CPU-hours on this machine.
* All models are far below the paper's reported scale of results. Recalled figures are roughly 0.76 interpolation and
  0.50 extrapolation for a ~30M-parameter Transformer, but these are **unverified**: arxiv.org and
  ar5iv.labs.arxiv.org were unreachable from this session. Our training is several orders of magnitude smaller
  (see Limitations).

## Frontier (Phases 1–2)

![frontier](results/frontier.png)

Log-x plot of exact parameter count. There is one line per arm (seed means) and one point per seed. Accuracy is
exact match after greedy decoding, scored on dev items 0–999 per module with the final checkpoint.
Each run had 1,800 CPU-s of training, converted to a fixed number of updates through the pre-registered throughput table.

### Decision table (registered rule: mean_A − mean_B > spread of A's own seeds)

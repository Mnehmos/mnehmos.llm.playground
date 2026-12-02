# Reproducing the CIE-T05 reconstruction

Use Python 3.12 and PyTorch 2.8.0+cpu. Run commands from this directory. The reconstruction uses seed 77 and one CPU thread. Historical T01/T04 binaries were unavailable, so checkpoint identity refers to the fresh reconstruction.

Existing checkpoint files are immutable inputs. Run `./run audit --step 200 --head 0 1` on a copy of the evidence directory to avoid replacing original measurements. Run `python causal.py 200`, `python grounding.py 200`, and `python summarize.py 200` for the corresponding measures. Running `python corpus.py` regenerates the original split manifests. The new training-only constructions are produced by `grounding_forms()` in corpus.py. Training and fitting rows are identified by their stored prompts and source code. Native validation uses fixed greedy decoding from the model logits.

To reconstruct the accepted weight trajectory in a clean copy, generate the corpus and initialize a fresh evidence directory. Run the explicit decisions below. The active lab.py retains the same behavior for these strategies. The staged source snapshots also preserve prior experiment implementations.

```bash
python corpus.py
./run init
./run train --step 0 --strategy normalized_curriculum
./run train --step 25 --strategy focused --head 0 2
./run train --step 50 --strategy adam --head 0 2
./run train --step 75 --strategy grounding_forms --head 0 1
# Use the version of the loss present during the original step-100 sprint.
python lab-step125.py train --step 100 --strategy routing --head 0 1
./run train --step 125 --strategy grounding_forms --head 0 1
./run train --step 150 --strategy paired_polarity --head 0 1
./run train --step 175 --strategy paired_forms --head 0 1
```

`parent.pt` is the accepted boundary checkpoint before any new intervention. `trial-*.pt` files are temporary arms with recorded selection decisions in REPORT.md. The audit JSON includes conditional native generation examples and signed losses. Audit and training files record process CPU time separately from elapsed runtime. Floating-point basis tests have reported tolerances. The sealed corpus was generated up front and left unused for scoring. Reported generalization reflects the fixed validation panels. No historical retention panel could be replayed.

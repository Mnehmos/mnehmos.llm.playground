# Replaying from the checkpoint PR stack

From this directory, copy `lab-step200.py` to `lab.py` and `corpus-step100.py` to `corpus.py` in a fresh local copy. The latter adds the four additional training constructions. Use `python lab.py` wherever REPRODUCE.md shows `./run`. Compare the regenerated weight, optimizer tensor and RNG states with the replay procedure. ZIP byte hashes in trajectory_replay.json identify the original checkpoints and may differ for regenerated serialization.

The accepted trajectory used 12.94 process CPU seconds for training. The main boundary audits used 114.14 process CPU seconds. Temporary optimizer sprint training used another 57.45 process CPU seconds. Trial response generation, supplemental causal tests, replay and archive verification are outside these three totals.

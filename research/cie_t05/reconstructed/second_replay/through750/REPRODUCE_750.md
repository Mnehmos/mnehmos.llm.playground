# Replay steps 701–750

Use Python 3.12 and CPU PyTorch 2.8.0. The input is the exact step-700 restart published in PR #227. It includes weights, optimizer state, RNG and update count. The archive also contains the frozen step-400 reference used by the training objective. Regenerating that reference is covered by the earlier replay instructions.

From the archive directory, run `python verify_750.py`. It reruns both manual selections, compares model and optimizer tensors, RNG, and optimizer parameter groups, and writes the fingerprints. Run `python rank_probe.py 700 725 750` for target-versus-foil and prompt-only ranks. Run `python prefix_probe.py 750` for native and intervened free-running generation. Both probes score development only. The sealed role-switch test opened at 700 was excluded from this continuation.

The named trial checkpoint files remain temporary counterfactuals. The persistent state resides in `evidence/step-750/parent.pt`.

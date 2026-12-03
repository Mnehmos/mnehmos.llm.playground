# CIE-T05 exact continuation from step 750

Use CPU PyTorch 2.8.0. Run from the unpacked source directory. The included step-750 state matches the published fingerprint for PR #229. Step-400 is the frozen teacher actually used by this continuation and is included to avoid regenerating it.

`python verify_825.py` replays all three supervised choices from step 750 and compares model weights, optimizer tensors, optimizer groups and RNG. Reports at each boundary document trial outcomes and acceptance decisions. `python selector_eval.py 825` reruns the crossed development panel. `python query_swap.py 825` reruns the equal-layout contextual query and key swap. None of the latter probes modifies the persistent checkpoint.

The compact restart in the checkpoint PR contains the exact learner state with training history omitted and the frozen teacher's inference state. The ZIP retains full histories and original binary archives for this continuation.

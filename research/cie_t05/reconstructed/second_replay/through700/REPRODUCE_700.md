# Resume or replay steps 601–700

The binary anchor is the step-600 checkpoint from the CIE-T05 replay branch. The step-400 checkpoint provides the frozen teacher for the retention objective. Use Python 3.12 and CPU PyTorch 2.8.0. From the unpacked directory, run `python verify_700.py` to compare every accepted state with a clean replay. Scientifically selected strategies and source positions are recorded at the preceding boundaries. `python endpoint_panel.py evaluate` replays the frozen role-switch evaluation on step 700. `python endpoint_panel.py evaluate --compare-step 600` scores the reference on the same panel. Those scores are held out from the decision loop.

`python prefix_probe.py STEP` reruns prompt-only selection and autoregressive oracle diagnostics. `python causal_gate.py STEP` reruns the shifted-source and source-value controls. The main eight-head audit command is `python lab.py audit --step STEP --head 0 2`. The native model receives only prompt and generated prefix bytes.

The continuation used 25-update acceptance, loaded a single persistent learner and left earlier archived states intact. Match the tested step-700 fingerprint before proceeding.

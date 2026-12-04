# Transfer records (Directive 06 §16)

Receiving investigators should assess compatibility independently. Each record states the interfaces and the failure modes observed.

## T-ANLU-1: Open-vocabulary decoder output tied to the learner's own lexical space (ANLU-A10-1)

- **Problem:** a dense V × Hd output layer dominates parameters, and it cannot score tokens unseen in training.
- **Mechanism:** logits_v = (s Wo + bo) · e(v) + β_v. Here e(v) is the learner's existing token embedding, and must be computable for any string (hashed character n-grams here). β is initialized to the log unigram of the training targets.
- **Interfaces:**
  - decoder state s (B×Hd);
  - Wo (Hd×D_emb);
  - an embedding function e: string → D_emb;
  - β (V).

  Gradient to E through the output is optional: here E is read-only inside the decoder and is trained by the learner's own objectives.
- **Cost:** Hd·D_emb + D_emb + V parameters. V·D_emb·B·L FLOPs for logits.
- **Requirements:**
  - initialize Wo at a small scale (0.1 × Glorot), so b0 equals the prior (A10.1);
  - verify that b0 CE is within 0.05 nats of the prior's CE on the same items.
- **Failure modes:** at b0, greedy decoding emits the prior's top token (here `</s>`), so instruments must score empty output as wrong (A10.1).
- **Code:** `research/uni01/anlu/gen10.py` (`insert_decoder`, `Decoder`); tests `tests/a10_init.py`, `tests/gradcheck_a10.py`.

## T-ANLU-2: Generative-gradient norm clip for concept-conditioned recurrent decoders (ANLU-A10-3)

- **Problem:** rare spikes in BPTT through attention reach a shared trunk and destroy previously acquired knowledge in one boundary.
- **Mechanism:**
  - clip the generative objective's gradient to total norm 5 before it is combined with other objectives' gradients;
  - log the pre-clip maximum and the clip count, to verify the clip is inert for healthy runs.
- **Evidence:** a matched counterfactual from the b4 checkpoint: G2a 0.894 against 0.746.
- **Code:** `research/uni01/anlu/run_a10.py` (`CLIP`).

## T-ANLU-3: Keep the educated representation's objectives running while adding a consumer (ANLU-A10-2)

- **Problem:** a new consumer, such as a language decoder, trained through a shared representation, overwrites structure that only the original objectives maintain. An episode-level preservation panel did not detect it.
- **Mechanism:** continue the representation's own objectives at their current weights, with replay and protection, alongside the consumer. Track a representation-specific measure (here G2a) every boundary.
- **Status:** promising, one seed.

## T-ANLU-4: Information-sufficiency check before attributing a failure to the learner (ANLU-S-1)

- **Problem:** "the network cannot learn X" is confounded with "the data does not determine X".
- **Mechanism:**
  1. Build balanced contrasts that frequency, identity and type cannot solve.
  2. Measure a learner-free reference on unseen items.
  3. Vary the data per class, the context width and the source.
- **Code:** `research/uni01/anlu/s_sense.py` (10 CPU-seconds).

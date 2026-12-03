# Step 625

The accepted role-margin sprint improved fresh native exact replies from 2/72 to 8/72 and both-sides grounding from 0/36 to 3/36 swaps. The second-block prompt-only route chose the target first byte in 30/72 cases versus 20/72 at step 600. Native first-byte accuracy was also 30/72. All exact replies were single-byte. Original dialogue fell from 15 to 11 exact replies.

Forcing the contextual head at the first byte yielded 56 correct first bytes but only 9 complete replies. Forcing it throughout the entity yielded 15 complete replies. The first-block oracle yielded 18, and its shifted control yielded three. The reply still depends on source access after the first byte.

Matched model-prefix and gold-prefix training both yielded seven exact replies and two full swaps without a multi-byte hit. The dedicated stop-loss arm yielded five exact and zero swaps. Data-only supervision on the same rich stream reached seven exact and two swaps, with the lowest original validation NLL among these trials. It used 6.22 CPU seconds versus 28.08 for model-prefix training. I selected the data-only loss for updates 626–650 to keep the useful examples at lower computational cost.

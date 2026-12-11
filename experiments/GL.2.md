# GL.2: low-noise rows (low_noise)

Status: abandoned (not run: dropped from gap_loop_v1, owner 2026-12-11; low_noise barely changes the rows, see gl_noise)
Owner: Naresh
Dates: planned 2026-12-11 / started - / finished -

---

## Part A. Written BEFORE the run (do not edit after the run starts)

**Gap / phase:** gap loop on tfbench, exact and nearly noise-free series.

**Hypothesis (one sentence):** sending 25% of the rows through with no or 0.1x observation noise lowers the 5M model's
forecast spread on flat tails and its cost on clusters 0 and 12.

**Change (exact config diff against B0):**
```
generator version: v0
switches: low_noise {share: 0.25}          # configs/exp/GL.2.yaml
mix weights: unchanged
anything else: none
```

**Run id(s):** GL.2 seed 0 (`runner plan gap_loop_v1` prints it).

**What should move:**
- Probe: probe_flat median_std (spread of the median on a flat tail) down.
- Dev slice: tfbench v1.1.0 tuning, full tier: cost on clusters 0 and 12 (readout.py).
- Expected direction and rough size: small (guess). Measured before the run (gl_noise, 10k rows): the pooled median noise measure moves only
  from 0.0236 to 0.0232, and 26 of 31 families keep more than half of it with the shared noise removed, so a null result
  is likely and would say little about low noise itself.

**Win rule:** cost on clusters 0 and 12 below the range of the three E0.7 seeds, total SQL skill not below their range, and
cost on clusters 29 / 11 / 3 / 9 not above their range. A win is confirmed with 3 seeds.

**What would make this a failure:** total SQL skill or a covered cluster worse than every B0 seed; or no movement on 0 and 12.

**Cost estimate:** one 5M 100B run (about the E0.7 time per seed; estimate).

---

## Part B. Written AFTER the run

**What actually ran** (anything that differed from Part A, and why):

**Results:**

| Metric | B0 | This run | Change | Noise floor |
|---|---|---|---|---|
| Total SQL skill (full tuning) | | | | |
| probe_flat median_std | | | | |
| Cost clusters 0 / 12 | | | | |
| Cost clusters 29 / 11 / 3 / 9 | | | | |

**Verdict:** win | no effect | harmful | inconclusive

**Why (best explanation, marked as a guess where it is one):**

**Failures, surprises, bugs found:**

**Next step:**

**Counted looks at fev / TIME in this experiment:** 0

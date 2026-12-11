# GL.3: box_stair and low_noise together

Status: abandoned (not run: dropped from gap_loop_v1, owner 2026-12-11; low_noise barely changes the rows, see gl_noise)
Owner: Naresh
Dates: planned 2026-12-11 / started - / finished -

---

## Part A. Written BEFORE the run (do not edit after the run starts)

**Gap / phase:** gap loop on tfbench, clusters 0 and 12 (held levels and pulses the generator barely produces).

**Hypothesis (one sentence):** the two switches together do at least as well on clusters 0 and 12 as the better of GL.1 and GL.2.

**Change (exact config diff against B0):**
```
generator version: v0
switches: box_stair {share: 0.04}, low_noise {share: 0.25}   # configs/exp/GL.3.yaml
mix weights: add mode (the other families renormalise; rows and training points unchanged)
anything else: none
```

**Run id(s):** GL.3 seed 0 (`runner plan gap_loop_v1` prints it).

**What should move:**
- Probe: probe_flat median_std (spread of the median on a flat tail) down.
- Dev slice: tfbench v1.1.0 tuning, full tier: cost on clusters 0 and 12 (readout.py).
- Expected direction and rough size: cost on 0 and 12 down; total SQL skill flat or slightly up (guess).

**Win rule:** a combination arm, read next to GL.1 and GL.2: cost on clusters 0 and 12 below the range of the three E0.7 seeds, total SQL skill not below their range, and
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

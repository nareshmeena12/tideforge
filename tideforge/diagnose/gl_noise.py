"""low_noise measured per family (owner 2026-12-11, item 8). CPU.

    python -m tideforge.diagnose.gl_noise --out DIR [--rows 10000] [--length 2048]

Rows are generated family by family (B0's weights decide how many of each), after the whole layer stack, before groups.
Noise measure per row: MAD of the first differences / (max - min). Three runs: switch off, switch on (share 0.25, half none
and half 0.1x), and a diagnostic with the shared noise removed from EVERY row (share 1, zero_frac 1). kept = median under
the diagnostic / median off: near 1, the shared noise layer is not what makes the family jagged (built-in noise, or movement
of the signal itself, which this measure cannot tell apart; diff_ac1, the lag-1 correlation of the differences under the
diagnostic, is near or below 0 for jagged rows and near 1 for smooth ones).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SEED = 0


def measure(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    d = x.double().diff(dim=1)
    mad = (d - d.median(1, keepdim=True).values).abs().median(1).values
    rng = (x.amax(1) - x.amin(1)).double()
    c = d - d.mean(1, keepdim=True)
    ac = (c[:, 1:] * c[:, :-1]).sum(1) / (c * c).sum(1).clamp(min=1e-30)
    return (mad / rng.clamp(min=1e-30)).numpy(), ac.numpy()


def run(rows: int = 10000, length: int = 2048, log=lambda s: None) -> pd.DataFrame:
    import tideforge.gen as G
    b0 = G.b0()
    arms = {"off": b0, "on": replace(b0, switches={"low_noise": True}),
            "none": replace(b0, switches={"low_noise": {"share": 1.0, "zero_frac": 1.0}})}
    prof = G.configure(b0)
    counts = dict(G.batch._allocate(rows, G.profiles.GEN_PROFILES[prof]["weights"]))
    got: dict = {}
    for arm, gc in arms.items():
        prof = G.configure(gc)
        for k, (fam, n) in enumerate(counts.items()):
            if n <= 0:
                continue
            torch.manual_seed(SEED + k)
            got[arm, fam] = measure(G.generate_batch(n, length, "cpu", weights={fam: 1.0}, profile=prof))
        log(f"{arm}: done")
    G.configure(b0)
    out = []
    for fam, n in counts.items():
        if n <= 0:
            continue
        r = dict(family=fam, rows=n)
        for arm in arms:
            v = got[arm, fam][0]
            r.update({f"{arm}_p10": np.quantile(v, 0.1), f"{arm}_p50": np.median(v), f"{arm}_p90": np.quantile(v, 0.9)})
        r["kept"] = r["none_p50"] / r["off_p50"] if r["off_p50"] > 0 else 1.0
        r["diff_ac1"] = float(np.median(got["none", fam][1]))
        out.append(r)
    df = pd.DataFrame(out)
    pooled = dict(family="ALL", rows=int(df["rows"].sum()))
    for arm in arms:
        v = np.concatenate([got[arm, f][0] for f in df["family"]])
        pooled.update({f"{arm}_p10": np.quantile(v, 0.1), f"{arm}_p50": np.median(v), f"{arm}_p90": np.quantile(v, 0.9)})
    pooled["kept"] = pooled["none_p50"] / pooled["off_p50"]
    return pd.concat([df, pd.DataFrame([pooled])], ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--length", type=int, default=2048)
    a = ap.parse_args(argv)
    from tideforge.tfbench.report import _md
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = run(a.rows, a.length, lambda s: print(s, flush=True))
    df.to_csv(out / "gl_noise.csv", index=False)
    keeps = df[(df["family"] != "ALL") & (df["kept"] > 0.5)].sort_values("rows", ascending=False)
    text = ("# low_noise by family: MAD(first differences) / range\n\n" + _md(df.round(5))
            + f"\n\n{len(keeps)} of {len(df) - 1} families ({int(keeps['rows'].sum())} of {int(df['rows'].iloc[-1])} rows) keep "
            "more than half of the measure with the shared noise removed: " + ", ".join(keeps["family"]) + "\n")
    (out / "gl_noise.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

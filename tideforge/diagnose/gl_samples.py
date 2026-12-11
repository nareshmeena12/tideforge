"""24 samples of each new family and sub-variant, and the measured noise split (owner 2026-12-11, items 5F and 7). CPU.

    python -m tideforge.diagnose.gl_samples --out DIR [--length 2048] [--seed 0]

The rows are the family's own output, before the shared scale step and the group pass. Writes samples_<group>.png (6 x 4;
title: sub-variant, noise kind, clipped) and samples.md (share of rows per sub-variant and per noise kind).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

GROUPS = {"box_periodic": ("box", "periodic"), "box_aperiodic": ("box", "aperiodic"),
          "staircase_monotone": ("staircase", "monotone"), "staircase_walk": ("staircase", "walk"),
          "stair_count": ("stair_count", "count")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tideforge.gen.ext import gl_piecewise as PW
    from tideforge.tfbench.report import _md
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made, rows = {}, []
    for name, *_ in PW.PARTS:
        made[name] = PW.make(name, 2000, a.length, torch.Generator().manual_seed(a.seed), torch.device("cpu"))
        m = made[name][1]
        rows += [dict(family=name, sub=s.replace(" ramps", ""), noise=k, clipped=c, ramps="ramps" in s)
                 for s, k, c in zip(m["sub"], m["noise"], m["clipped"])]
    for g, (fam, key) in GROUPS.items():
        x, m = made[fam]
        idx = [i for i, s in enumerate(m["sub"]) if s.startswith(key)]
        # show every noise kind: take them in turn
        by = [[i for i in idx if m["noise"][i] == k] for k in PW.NOISE]
        pick = []
        while len(pick) < 24 and any(by):
            pick += [b.pop(0) for b in by if b]
        fig, axs = plt.subplots(6, 4, figsize=(22, 13))
        for ax, i in zip(axs.flat, pick[:24]):
            ax.plot(x[i].numpy(), lw=0.6, color="0.15")
            ax.set_title(f"{m['sub'][i]} | noise {m['noise'][i]}{' | clipped' if m['clipped'][i] else ''}", fontsize=8)
            ax.tick_params(labelsize=6)
        fig.suptitle(f"{g} (length {a.length})")
        fig.tight_layout()
        fig.savefig(out / f"samples_{g}.png", dpi=90)
        plt.close(fig)
    df = pd.DataFrame(rows)
    share = df.groupby(["family", "noise"]).size().unstack(fill_value=0)
    share = share.div(share.sum(1), axis=0)
    weights = {n: f for n, f, *_ in PW.PARTS}
    overall = {k: float(sum(weights[f] * share.loc[f].get(k, 0.0) for f in weights)) for k in PW.NOISE}
    extra = df.groupby("family")[["clipped", "ramps"]].mean()
    text = ("# box_stair rows: noise split and variants (2000 rows per family)\n\n## Noise kind per family\n\n"
            + _md(share.round(3).reset_index()) + "\n\nOver the switch's own mix (box 50%, staircase 33%, stair_count 17%): "
            + ", ".join(f"{k} {v:.1%}" for k, v in overall.items()) + ".\n\n## Clipped / ramped share\n\n"
            + _md(extra.round(3).reset_index()) + "\n")
    (out / "samples.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

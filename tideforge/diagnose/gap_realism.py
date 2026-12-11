"""D6 realism of each box_stair family against the real units of given gap clusters (owner 2026-12-11, item 5F). CPU.

    python -m tideforge.diagnose.gap_realism --gap-dir $TF_ROOT/results/gap_loop [--exp GL.1] [--clusters 0,12]

Per cluster and family: rows from the generator (with the shared scale step, no group pass), cut to the context lengths of the
cluster's real units, the gap features, and the cross-validated AUC of a logistic classifier real vs synthetic (0.5 = cannot
tell them apart). "b0" = the B0 windows assigned to that cluster, as the reference. Writes gap_realism.csv / .md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def family_rows(exp: str, family: str, lengths, n: int, seed: int = 0) -> list[np.ndarray]:
    import tideforge.gen as G
    from tideforge.expcfg import load_exp
    prof = G.configure(load_exp(exp).gen)
    torch.manual_seed(seed)
    x = G.generate_batch(n, int(max(lengths)), "cpu", weights={family: 1.0}, profile=prof).numpy()
    G.configure(G.b0())
    rng = np.random.default_rng(seed)
    out = []
    for row, L in zip(x, rng.choice(np.asarray(lengths), n)):
        a = rng.integers(0, len(row) - int(L) + 1)
        out.append(row[a:a + int(L)])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap-dir", required=True)
    ap.add_argument("--exp", default="GL.1")
    ap.add_argument("--clusters", default="0,12")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    from tideforge.diagnose import features as FE
    from tideforge.diagnose import gaps as GP
    from tideforge.diagnose import realism as RE
    from tideforge.gen.ext import gl_piecewise as PW
    from tideforge.tfbench.report import _md
    d = Path(a.gap_dir)
    real = pd.read_parquet(d / "real_units.parquet")
    b0 = pd.read_parquet(d / "b0_features.parquet")
    xs = GP.load_series(d / "real_contexts.npz")
    if len(xs) != len(real):
        raise SystemExit(f"{d}: real_contexts.npz and real_units.parquet differ in length")
    cols = list(FE.GAP_FEATURES)
    rows = []
    for c in (int(v) for v in a.clusters.split(",")):
        idx = np.flatnonzero((real["cluster"] == c).to_numpy() & ~real["dataset"].str.startswith(GP.EXCLUDE).to_numpy())
        r = real.iloc[idx].rename(columns={"dataset": "dataset_id"})
        if r["dataset_id"].nunique() < 2:
            print(f"cluster {c}: {len(r)} units from {r['dataset_id'].nunique()} dataset(s): no grouped cross-validation")
            continue
        lengths = [len(xs[i]) for i in idx]
        arms = {name: GP.features_of(family_rows(a.exp, name, lengths, a.n), a.workers) for name, *_ in PW.PARTS}
        if (b0["cluster"] == c).sum() >= 20:
            arms["b0"] = b0[b0["cluster"] == c]
        for name, s in arms.items():
            res = RE.logistic(r, s.assign(family=name), cols)
            rows.append(dict(cluster=c, synthetic=name, real_units=len(r), synthetic_rows=len(s), auc=res["auc"],
                             top_features=", ".join(f"{f} {w:+.1f}" for f, w in res["coef"].head(3).to_numpy())))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(d / "gap_realism.csv", index=False)
    text = f"# D6 realism, {a.exp} families vs gap clusters\n\nAUC 0.5 = indistinguishable, 1 = fully separable. " \
        "A positive weight means the feature is higher in the synthetic rows.\n\n" + _md(df.round(3)) + "\n"
    (d / "gap_realism.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

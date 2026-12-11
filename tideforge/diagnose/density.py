"""Hubness check and a hub-robust synthetic density, from the files gaps.py wrote (no features or windows are recomputed).

    python -m tideforge.diagnose.density --gap-dir $TF_ROOT/results/gap_loop [--k 10]

Hubness: how many distinct B0 windows are the nearest neighbour of the real units (all units, and the units in the plots),
and the most units sharing one window.
Mutual k-NN density: real and B0 units in one rank space; r and s are linked when each is among the other's k nearest
(real neighbours of the same source group excluded). A window can then support at most k real units, however central it is.
  density_mknn  = (weighted mean synthetic links per unit) / (weighted mean real links) x (real candidates / synthetic)
                  per cluster: 1 = B0 as dense as other real data around these units, 0 = no B0 window nearby
  coverage_mknn = weighted share of the cluster's units with at least one synthetic link
Real candidates are unit counts (capped per source group), the means are weighted.
Per-cluster cost without and with thermobench is recomputed from the units (gaps.py leaves thermobench out).
Writes density.csv and density.md into --gap-dir. The gap rule itself is not changed here: old and new are listed side by side.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tideforge.diagnose import coverage as CV
from tideforge.diagnose import features as FE
from tideforge.diagnose import gaps as GP

CHUNK = 1024


def knn(X: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    """(n, k) neighbour indices in X, excluding the row itself and rows with the same group (group -1 = no group)."""
    X = np.asarray(X, np.float32)
    n = len(X)
    k = min(k, n - 1)
    out = np.empty((n, k), np.int64)
    sq = (X * X).sum(1)
    for i in range(0, n, CHUNK):
        a = X[i:i + CHUNK]
        D = (a * a).sum(1)[:, None] + sq[None, :] - 2 * a @ X.T
        g = groups[i:i + CHUNK, None]
        D[(g == groups[None, :]) & (g >= 0)] = np.inf
        D[np.arange(len(a)), i + np.arange(len(a))] = np.inf
        out[i:i + CHUNK] = np.argpartition(D, k - 1, axis=1)[:, :k]
    return out


def mutual_counts(R, S, groups, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(mutual synthetic neighbours, mutual real neighbours) per real unit."""
    nR, N = len(R), len(R) + len(S)
    g = np.r_[np.unique(groups, return_inverse=True)[1], np.full(len(S), -1)]
    nb = knn(np.vstack([R, S]), g, k)
    src = np.repeat(np.arange(N), nb.shape[1])
    dst = nb.ravel()
    mutual = np.isin(src * N + dst, dst * N + src)
    real_src = (src < nR) & mutual
    syn = np.bincount(src[real_src & (dst >= nR)], minlength=nR)
    real = np.bincount(src[real_src & (dst < nR)], minlength=nR)
    return syn, real


def table(units: pd.DataFrame, R, S, k: int = 10) -> pd.DataFrame:
    grp = units["source_group"].astype(str).to_numpy()
    m_syn, m_real = mutual_counts(R, S, grp, k)
    size = units.groupby("source_group")["source_group"].transform("size").to_numpy()
    candidates = len(units) - size                                         # real units of other groups, per unit
    w, c = units["w"].to_numpy(), units["cluster"].to_numpy()
    rows = []
    for cl in np.unique(c):
        m = c == cl
        real = float((w[m] * m_real[m]).sum())
        dens = float((w[m] * m_syn[m]).sum()) / real * float((w[m] * candidates[m]).sum() / w[m].sum()) / len(S) \
            if real > 0 else np.nan
        rows.append(dict(cluster=int(cl), density_mknn=dens, coverage_mknn=float(w[m][m_syn[m] > 0].sum() / w[m].sum())))
    return pd.DataFrame(rows)


def hubness(units: pd.DataFrame, plotted: pd.DataFrame) -> dict:
    allb, plot = units["nearest_b0"].to_numpy(), plotted["nearest_b0"].to_numpy()
    return dict(units=len(allb), distinct=len(np.unique(allb)), max_shared=int(np.bincount(allb).max()),
                plot_rows=len(plot), plot_distinct=len(np.unique(plot)),
                plot_max_shared=int(np.bincount(plot).max()) if len(plot) else 0)


def costs_both_ways(units: pd.DataFrame, ref: str = "ref") -> pd.DataFrame:
    drop = (units["dataset"].str.startswith(GP.EXCLUDE) | units["task"].str.startswith(GP.EXCLUDE)).to_numpy()
    out = {}
    for name, keep in (("cost_without_thermobench", ~drop), ("cost_with_thermobench", np.ones(len(units), bool))):
        d = units[keep]
        out[name] = d.groupby("cluster")[f"k_{ref}"].sum() / GP.total_weight(d)
    out["thermobench_units"] = units[drop].groupby("cluster").size()
    return pd.DataFrame(out).fillna(0).rename_axis("cluster").reset_index()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap-dir", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--covered", default="29,11,3,9,23,10", help="covered-but-costly clusters that were plotted")
    a = ap.parse_args(argv)
    from tideforge.diagnose import gap_plots as PL
    from tideforge.tfbench.report import _md
    out = Path(a.gap_dir)
    units = pd.read_parquet(out / "real_units.parquet")
    syn = pd.read_parquet(out / "b0_features.parquet")
    R, S, _ = CV.rank_space(units, {"b0": syn}, list(FE.GAP_FEATURES))
    clusters = pd.read_csv(out / "clusters.csv")
    shown = list(pd.read_csv(out / "gaps.csv")["cluster"].head(15)) + [int(x) for x in a.covered.split(",") if x]
    plotted = pd.concat([PL.examples(*PL.members(units, R, c)) for c in shown])
    hub = hubness(units, plotted)
    t = clusters[["cluster", "share", "density", "cost_ref", "cost_ref_lo"]].merge(table(units, R, S["b0"], a.k), on="cluster") \
        .merge(costs_both_ways(units), on="cluster", how="left")
    base = (t["share"] >= GP.MIN_SHARE) & (t["cost_ref_lo"] > 0)
    t["gap_old"] = base & (t["density"] < GP.MAX_DENSITY)
    t["gap_mknn"] = base & (t["density_mknn"] < GP.MAX_DENSITY)
    t.to_csv(out / "density.csv", index=False)
    text = "\n".join([
        "# Hubness and mutual k-NN density", "",
        f"- nearest B0 window, all real units: {hub['distinct']:,} distinct windows for {hub['units']:,} units; the most shared "
        f"one serves {hub['max_shared']}",
        f"- nearest B0 window, plotted rows: {hub['plot_distinct']} distinct for {hub['plot_rows']} rows; the most shared one "
        f"serves {hub['plot_max_shared']}",
        f"- gaps by the old density: {sorted(t.loc[t['gap_old'], 'cluster'].tolist())}",
        f"- gaps by the mutual {a.k}-NN density (same threshold {GP.MAX_DENSITY}): {sorted(t.loc[t['gap_mknn'], 'cluster'].tolist())}",
        "", _md(t.sort_values("cost_ref", ascending=False).round(5)), ""])
    (out / "density.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

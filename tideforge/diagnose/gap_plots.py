"""Gap loop M1, step 3: one PNG per top gap: 6 real units near the cluster centre (distinct datasets where possible), each
with its nearest B0 window, and both models' forecasts on the first 2.

    python -m tideforge.diagnose.gap_plots --gap-dir <dir of gaps.py> --preds ft3_main=<preds dir> \
        --preds timestral_28m=<preds dir> [--top 15] [--version v1.1.0] [--tier full]
Both series of a panel are z-scored with their own mean and std (shape comparison); forecasts are in the real series' scale.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tideforge.diagnose import export as EX
from tideforge.diagnose import gaps as GP


def examples(units: pd.DataFrame, R_cluster: np.ndarray, n: int = 6) -> pd.DataFrame:
    """The n members nearest the cluster's centre, one per dataset first."""
    m = units.assign(_d=np.linalg.norm(R_cluster - R_cluster.mean(0), axis=1)).sort_values("_d", kind="stable")
    first = m.drop_duplicates("dataset")
    return pd.concat([first, m.drop(first.index)]).head(n)


def members(units: pd.DataFrame, R: np.ndarray, cluster: int, n: int = 6):
    """Arguments of examples() for one cluster, thermobench left out (as in the costs)."""
    keep = (units["cluster"] == cluster) & ~units["dataset"].str.startswith(GP.EXCLUDE)         & ~units["task"].str.startswith(GP.EXCLUDE)
    return units[keep], R[np.flatnonzero(keep.to_numpy())], n


def unit_forecasts(preds: Path, wanted: set) -> dict:
    """{(task index, row, dim): q (Q, H)} for the wanted units, reading shard by shard."""
    out = {}
    for f in sorted(Path(preds).glob("H*.npz")):
        if not EX.SHARD.fullmatch(f.name):
            continue
        z = np.load(f)
        t, r, d = z["t"], z["r"], z["d"]
        hit = [i for i in range(len(t)) if (int(t[i]), int(r[i]), int(d[i])) in wanted]
        if hit:
            q = z["q"]
            for i in hit:
                out[(int(t[i]), int(r[i]), int(d[i]))] = q[i]
    return out


def _z(x):
    v = x[np.isfinite(x)]
    return (x - v.mean()) / (v.std() + 1e-12) if len(v) else x


def plot(gap_dir: Path, preds: dict[str, Path], caches, top: int = 15, n: int = 6,
         clusters: list[int] | None = None) -> list[Path]:
    """clusters: plot these cluster ids (from clusters.csv) as covered*.png instead of the top gaps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tideforge.diagnose import coverage as CV
    from tideforge.diagnose import features as FE
    gap_dir = Path(gap_dir)
    units = pd.read_parquet(gap_dir / "real_units.parquet")
    if clusters:
        gaps = pd.read_csv(gap_dir / "clusters.csv").set_index("cluster").loc[clusters].reset_index()
        label = "covered"
    else:
        gaps = pd.read_csv(gap_dir / "gaps.csv").head(top)
        label = "gap"
    R, _, _ = CV.rank_space(units, {}, list(FE.GAP_FEATURES))
    real, b0 = GP.load_series(gap_dir / "real_contexts.npz"), GP.load_series(gap_dir / "b0_windows.npz")
    pos = {c.name: i for i, c in enumerate(caches)}
    picks = {int(g.cluster): examples(*members(units, R, int(g.cluster), n)) for g in gaps.itertuples()}
    rows = pd.concat(picks.values())
    print(f"nearest B0 windows: {rows['nearest_b0'].nunique()} distinct for {len(rows)} plotted real rows", flush=True)
    wanted = {(pos[r.task], int(r.row), int(r.dim)) for p in picks.values() for r in p.head(2).itertuples()}
    fc = {name: unit_forecasts(p, wanted) for name, p in preds.items()}
    (gap_dir / "plots").mkdir(exist_ok=True)
    out = []
    for rank, g in enumerate(gaps.itertuples(), 1):
        p = picks[int(g.cluster)]
        fig, axs = plt.subplots(len(p), 2, figsize=(18, 2.4 * len(p)), squeeze=False, gridspec_kw=dict(width_ratios=[3, 2]))
        for i, r in enumerate(p.itertuples()):
            x, s = real[r.Index], b0[int(r.nearest_b0)]
            axs[i, 0].plot(_z(x), lw=0.6, color="0.2")
            axs[i, 0].set_title(f"real: {r.task} row {r.row} dim {r.dim} (last {len(x)})", fontsize=8)
            axs[i, 1].plot(_z(s), lw=0.6, color="tab:green")
            axs[i, 1].set_title(f"nearest B0 window (length {len(s)})", fontsize=8)
            key = (pos[r.task], int(r.row), int(r.dim))
            if i < 2 and any(key in v for v in fc.values()):
                c = caches[key[0]]
                y = np.asarray(c.y_true[key[1], :, key[2]], float)
                H = len(y)
                tail = x[-min(len(x), max(4 * H, 3 * int(r.S), 200)):]
                ax = axs[i, 1]
                ax.clear()
                ax.plot(np.arange(-len(tail), 0), tail, color="0.4", lw=0.7)
                ax.plot(np.arange(H), y, color="k", lw=1.1, label="truth")
                levels = list(np.round(c.info["quantile_levels"], 6))
                for (name, v), col in zip(fc.items(), ("tab:red", "tab:blue")):
                    if key in v:
                        ax.plot(np.arange(H), v[key][levels.index(0.5)], color=col, lw=1.0, label=name)
                        ax.fill_between(np.arange(H), v[key][0], v[key][-1], color=col, alpha=0.12)
                ax.legend(fontsize=7)
                ax.set_title("forecasts (original scale)", fontsize=8)
        fig.suptitle(f"{label} {rank}: cluster {g.cluster}, share {100 * g.share:.1f}%, density {g.density:.2f}, cost "
                     f"{g.cost_ref:+.5f}\n{g.description}", fontsize=10)
        fig.tight_layout()
        f = gap_dir / "plots" / f"{label}{rank:02d}_cluster{g.cluster}.png"
        fig.savefig(f, dpi=100)
        plt.close(fig)
        out.append(f)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap-dir", required=True)
    ap.add_argument("--preds", action="append", required=True, help="name=<preds dir>")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--clusters", help="comma-separated cluster ids: plot these (covered*.png) instead of the gaps")
    ap.add_argument("--version", default="v1.1.0")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--release-root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    _, caches = EX.load_release(a.version, a.tier, a.release_root, a.workers)
    files = plot(Path(a.gap_dir), {k: Path(v) for k, v in (x.split("=", 1) for x in a.preds)}, caches, a.top,
                 clusters=[int(c) for c in a.clusters.split(",")] if a.clusters else None)
    print(f"{len(files)} plots -> {Path(a.gap_dir) / 'plots'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""What does the scorer's fill_season put into gaps? (owner 2026-12-11, cluster 14: periodic gaps)

    python -m tideforge.diagnose.fill_check --gap-dir $TF_ROOT/results/gap_loop [--cluster 14] [--n 12]

fill_season (score_twins) fills in time order with out[t - S] when t >= S, else the last observed value; out[t - S] may itself
be a filled value. So a gap that recurs at the same phase carries the value used for its FIRST occurrence through the whole
context. For each series of the cluster (its units' full past, last 8192 points, as the adapter prepares it):
  nan_share      missing share
  from_observed  share of filled points copied from an observed value one season back
  chained        share copied from a value that was itself filled
  last_value     share filled with the last observed value (first season, or S <= 1)
  age_median/max age of the observed value behind a filled point, in seasons (0 for last-value fills inside a short gap)
  stale_age      share of filled points whose source is 2 or more seasons old ("stale donor")
  level_fallback share of missing points --gap-fill fill_level fills with the last value (no donor season)
  level_stale    share of missing points whose fill_level donor is 2 or more seasons back
  level_cut_end  share of missing points with a donor whose centred season would run past the context's end
  level_slid / level_last_season / level_no_change
                 how those got their level change: window slid inside the context / last observed season / none (shift 0)
  periodic       share of missing points whose phase is missing in more than 80% of the seasons
Writes fill_check.csv, fill_check.md and fill_check.png (the last 7 seasons of 4 series, raw and filled) into --gap-dir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tideforge.score import gaps_fill as GF


def fill_origin(a, S: int) -> tuple[np.ndarray, np.ndarray]:
    """(origin, kind) of fill_season after the leading NaNs are dropped: origin[t] = index of the observed value at t;
    kind 0 observed, 1 season back from an observed point, 2 season back from a filled point, 3 last value."""
    y = np.asarray(a, np.float64)
    ok = np.isfinite(y)
    if not ok.any():
        return np.arange(len(y)), np.zeros(len(y), int)
    y, ok = y[int(np.argmax(ok)):], ok[int(np.argmax(ok)):]
    last = np.maximum.accumulate(np.where(ok, np.arange(len(y)), 0))
    origin, kind = np.arange(len(y)), np.zeros(len(y), int)
    for t in np.flatnonzero(~ok):
        if S > 1 and t >= S:                       # out[t - S] is finite: observed, or filled earlier
            origin[t], kind[t] = origin[t - S], 1 if ok[t - S] else 2
        else:
            origin[t], kind[t] = last[t], 3
    return origin, kind


def series_stats(x, S: int) -> dict:
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    if ok.any():
        x, ok = x[int(np.argmax(ok)):], ok[int(np.argmax(ok)):]
    origin, kind = fill_origin(x, S)
    miss = ~ok
    n = int(miss.sum())
    r = dict(L=len(x), S=S, nan_share=float(miss.mean()) if len(x) else 0.0)
    if not n:
        return {**r, **{k: 0.0 for k in ("from_observed", "chained", "last_value", "age_median", "age_max", "stale_age",
                                           "periodic", "level_fallback", "level_stale",
                                           "level_cut_end", "level_slid", "level_last_season", "level_no_change")}}
    age = (np.arange(len(x)) - origin)[miss] / max(S, 1)
    lag = GF.donor_lags(ok, S)[miss]
    if S <= 1:
        lag = np.full(n, GF.FALLBACK)
    info = GF.fill_level_info(x, S)
    how, cut = info["how"][miss], info["cut_end"][miss]
    donor = how > 0
    share = lambda m: float(m[donor].mean()) if donor.any() else 0.0          # noqa: E731  (of the points with a donor)
    level = dict(level_cut_end=share(cut), level_slid=share(how == GF.SLID), level_last_season=share(how == GF.LAST_SEASON),
                 level_no_change=share(how == GF.NO_CHANGE))
    per = 0.0
    if S > 1 and len(x) >= 2 * S:
        ph = np.arange(len(x)) % S
        frac = np.bincount(ph, weights=miss, minlength=S) / np.bincount(ph, minlength=S)
        per = float((frac[ph[miss]] > 0.8).mean())
    return {**r, "from_observed": float((kind[miss] == 1).mean()), "chained": float((kind[miss] == 2).mean()),
            "last_value": float((kind[miss] == 3).mean()), "age_median": float(np.median(age)), "age_max": float(age.max()),
            "stale_age": float((age >= 2).mean()), "periodic": per,
            "level_fallback": float((lag == GF.FALLBACK).mean()), "level_stale": float((lag >= 2).mean()), **level}


def stale_summary(df: pd.DataFrame) -> list[str]:
    """Series-level shares and how far back, for the head of fill_check.md."""
    g = df[df["nan_share"] > 0]
    if g.empty:
        return ["No series with gaps."]
    st = g[g["stale_age"] > 0]
    far = (f"; oldest source per such series: median {st['age_max'].median():.0f}, "
           f"90th percentile {st['age_max'].quantile(0.9):.0f}, max {st['age_max'].max():.0f} seasons") if len(st) else ""
    fb, ls = g[g["level_fallback"] > 0], g[g["level_stale"] > 0]
    return [f"- fill_season: {len(st)} of {len(g)} series with gaps ({len(st) / len(g):.0%}) hold values from a source 2 or "
            f"more seasons old{far}.",
            f"- fill_level: no donor season (last-value fallback) in {len(fb)} series ({len(fb) / len(g):.0%}), "
            f"{g['level_fallback'].mean():.0%} of their missing points on average over series with gaps; donor 2 or more "
            f"seasons back in {len(ls)} series ({len(ls) / len(g):.0%}).",
            f"- fill_level, centred season cut off by the context's end: {int((g['level_cut_end'] > 0).sum())} series "
            f"({(g['level_cut_end'] > 0).mean():.0%}). Means over series with gaps, of the points that have a donor: cut at the "
            f"end {g['level_cut_end'].mean():.1%}; window slid {g['level_slid'].mean():.1%}; last observed season used "
            f"{g['level_last_season'].mean():.1%}; no level change known (plain donor) {g['level_no_change'].mean():.1%}."]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap-dir", required=True)
    ap.add_argument("--cluster", type=int, default=14)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--version", default="v1.1.0")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--release-root")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tideforge.diagnose import export as EX
    from tideforge.eval import thirdparty
    from tideforge.tfbench.report import _md
    fill = thirdparty.score_twins().fill_season
    out = Path(a.gap_dir)
    u = pd.read_parquet(out / "real_units.parquet")
    u = u[u["cluster"] == a.cluster]
    if u.empty:
        raise SystemExit(f"cluster {a.cluster}: no units")
    _, caches = EX.load_release(a.version, a.tier, a.release_root)
    by = {c.name: c for c in caches}
    rows, kept = [], []
    for r in u.itertuples():
        x = by[r.task].past(int(r.row), int(r.dim))[-8192:]
        rows.append(dict(task=r.task, row=r.row, dim=r.dim, weight=r.w, **series_stats(x, int(r.S))))
        kept.append((x, int(r.S)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fill_check.csv", index=False)
    gappy = df[df["nan_share"] > 0]
    cols = ["nan_share", "from_observed", "chained", "last_value", "age_median", "age_max", "stale_age", "periodic",
            "level_fallback", "level_stale", "level_cut_end", "level_last_season", "level_no_change"]
    per_task = gappy.groupby(["task", "S"])[cols].mean().reset_index()
    head = [f"# fill_season on cluster {a.cluster}", "",
            f"{len(df)} units, {len(gappy)} with gaps.", "", *stale_summary(df), "",
            "Means over the units with gaps, per task:", "",
            _md(per_task.round(3).head(40)), ""]
    (out / "fill_check.md").write_text("\n".join(head), encoding="utf-8")
    print("\n".join(head), flush=True)
    pick = gappy.sort_values("chained", ascending=False).drop_duplicates("task").head(4).index
    if len(pick):
        fig, axs = plt.subplots(len(pick), 1, figsize=(16, 3 * len(pick)), squeeze=False)
        for ax, i in zip(axs[:, 0], pick):
            x, S = kept[i]
            first = int(np.argmax(np.isfinite(x)))
            x = x[first:]
            n = min(len(x), 7 * max(S, 24))
            f = fill(x, S)
            ax.plot(np.where(np.isfinite(x[-n:]), np.nan, f[-n:]), color="tab:red", lw=1.2, label="filled")
            ax.plot(x[-n:], color="0.2", lw=0.8, label="observed")
            ax.set_title(f"{df.task[i]} row {df.row[i]} (S={S}, last {n} steps)", fontsize=9)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fill_check.png", dpi=110)
    return 0


if __name__ == "__main__":
    sys.exit(main())

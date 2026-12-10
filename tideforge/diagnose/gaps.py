"""Gap loop M1, step 2: which kinds of real series does B0 not produce, and what do they cost? (tfbench v1.1.0 tuning;
diagnosis only: no generator parameter is fitted on these series.)

    python -m tideforge.diagnose.gaps --ours units_ft3_main.parquet --ref units_timestral_28m.parquet \
        --naive units_seasonal_naive.parquet --out <dir> [--n-synth 20000] [--workers 32]

Cost (owner 2026-12-11). A task's error E = sum(coef x unit error). Its log error ratio log(E_ours / E_ref) is split over its
units exactly: c_u = coef_u (e_ours - e_ref) / logmean(E_ours, E_ref), so sum c_u = the task's log ratio. A cluster's cost is
sum(task weight x c_u) / total task weight: the clusters add up to the weighted mean log ratio over tasks. Same for seasonal
naive (second column).
Sampling: at most --per-group units per source group (uniform); the group's weight is kept; a sampled unit's cost is scaled by
n / sampled (unbiased). summary.md prints the sampled total next to the exact one.
Features: features.gap_features on the unit's context cut to min(8192, max(2048, 3 S)), S = the task's season; the season in
the features is the one detected from each series, on both sides (synthetic rows have no frequency).
Space: coverage.rank_space over features.GAP_FEATURES; clusters: cluster.fit on the real units.
Per cluster: share (real weight), density (B0 windows inside the cluster's 95th-percentile radius, as a share of all B0
windows, over the real share), uncovered (share of real weight whose nearest B0 window is further than the 95th percentile of
real-to-real distances across source groups), cost with a 95% bootstrap CI over source groups.
Gap: share >= 0.5%, density < 0.3, cost CI above 0; ranked by cost x (1 - density).
Covered but costly: share >= 0.5%, density >= 0.3, cost CI above 0 (model / precision problems, not missing data).
Everything is ranked without thermobench (Timestral's quantile failure); gaps_with_thermobench.csv has it included.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tideforge.diagnose import cluster as CL
from tideforge.diagnose import coverage as CV
from tideforge.diagnose import features as FE

KEY = ["task", "row", "dim"]
MIN_SHARE, MAX_DENSITY, RADIUS_Q = 0.005, 0.3, 0.95
EXCLUDE = "thermobench"


# ------------------------------------------------------------------------------------------------------------ attribution
def logmean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(a) - np.log(b)
        return np.where(np.abs(d) > 1e-9, (a - b) / np.where(np.abs(d) > 1e-9, d, 1), 0.5 * (a + b))


def attribute(ours: pd.DataFrame, others: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """ours + columns c_<name> (the unit's part of its task's log ratio) and tw (task weight, same on all its units). Units
    without a finite error in every run are left out and coef renormalised; tasks with a zero error are left out."""
    df = ours[[*KEY, "dataset", "source_group", "domain", "band", "S", "mase", "coef", "weight"]].rename(columns={"mase": "e"})
    for n, o in others.items():
        df = df.merge(o[[*KEY, "mase"]].rename(columns={"mase": f"e_{n}"}), on=KEY, how="inner", validate="one_to_one")
        if len(df) == 0:
            raise ValueError(f"no common units with {n} (different release?)")
    tw = ours.groupby("task")["weight"].sum()
    es = ["e"] + [f"e_{n}" for n in others]
    df = df[np.isfinite(df[es]).all(axis=1) & (df["coef"] > 0)].copy()
    df["coef"] = df["coef"] / df.groupby("task")["coef"].transform("sum")
    for n in others:
        E = df.assign(a=df["coef"] * df["e"], b=df["coef"] * df[f"e_{n}"]).groupby("task")[["a", "b"]].transform("sum")
        ok = (E["a"] > 0) & (E["b"] > 0)
        df[f"c_{n}"] = np.where(ok, df["coef"] * (df["e"] - df[f"e_{n}"]) / np.where(ok, logmean(E["a"], E["b"]), 1), np.nan)
    df = df[np.isfinite(df[[f"c_{n}" for n in others]]).all(axis=1)].copy()
    df["tw"] = df["task"].map(tw)
    df["uw"] = df["tw"] / df.groupby("task")["task"].transform("size")          # unit weight: sums to the task weight
    return df.reset_index(drop=True)


def sample_units(df: pd.DataFrame, names, per_group: int = 200, seed: int = 0) -> pd.DataFrame:
    """At most per_group units per source group. w = unit weight rescaled to keep the group's weight; k_<name> = the unit's
    weighted cost (task weight x c, scaled by n / sampled)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby("source_group", sort=True):
        s = g if len(g) <= per_group else g.iloc[np.sort(rng.choice(len(g), per_group, replace=False))]
        s = s.copy()
        s["w"] = s["uw"] * (g["uw"].sum() / s["uw"].sum())
        for n in names:
            s[f"k_{n}"] = s["tw"] * s[f"c_{n}"] * (len(g) / len(s))
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def total_weight(df: pd.DataFrame) -> float:
    return float(df.groupby("task")["tw"].first().sum())


# ------------------------------------------------------------------------------------------------------------ features
def cut_length(S: int) -> int:
    return min(8192, max(2048, 3 * int(S)))


def _feat(x):
    return FE.gap_features(x)


def features_of(xs, workers: int = 1) -> pd.DataFrame:
    if workers <= 1:
        return pd.DataFrame([_feat(x) for x in xs])
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_feat, xs, chunksize=32)))


def real_contexts(units: pd.DataFrame, version: str, tier: str, release_root=None, workers: int = 8) -> list[np.ndarray]:
    from tideforge.diagnose import export as EX
    _, caches = EX.load_release(version, tier, release_root, workers)
    by = {c.name: c for c in caches}
    return [by[t].past(int(r), int(d))[-cut_length(S):].astype(np.float32)
            for t, r, d, S in units[["task", "row", "dim", "S"]].itertuples(index=False)]


def save_series(path: Path, xs) -> None:
    off = np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64)
    np.savez(path, values=np.concatenate([np.asarray(x, np.float64) for x in xs]), offsets=off)


def load_series(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    v, off = z["values"], z["offsets"]
    return [v[off[i]:off[i + 1]] for i in range(len(off) - 1)]


# ------------------------------------------------------------------------------------------------------------ clusters
def boot_cost(df: pd.DataFrame, k: int, col: str, tot: float, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """(2, k): 95% interval of each cluster's cost, resampling source groups with replacement."""
    groups, gi = np.unique(df["source_group"].astype(str), return_inverse=True)
    G = len(groups)
    C = np.zeros((G, k))
    np.add.at(C, (gi, df["cluster"].to_numpy()), df[col].to_numpy())
    W = np.zeros(G)
    for g, tw in df.drop_duplicates("task")[["source_group", "tw"]].itertuples(index=False):
        W[np.searchsorted(groups, str(g))] += tw
    cnt = np.random.default_rng(seed).multinomial(G, np.full(G, 1 / G), size=n_boot)
    b = (cnt @ C) / np.maximum(cnt @ W, 1e-300)[:, None]
    return np.quantile(b, [0.025, 0.975], axis=0)


def describe(real: pd.DataFrame, R: np.ndarray, members: np.ndarray, cols, top: int = 5) -> str:
    """The features whose median rank in the cluster is furthest from the middle, with the raw medians, plus band and domain."""
    med = np.median(R[members], 0)
    parts = []
    for j in np.argsort(-np.abs(med - 0.5))[:top]:
        v = real[cols[j]].to_numpy(float)[members]
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        parts.append(f"{'high' if med[j] > 0.5 else 'low'} {cols[j]} {np.median(v):.3g}")
    sub = real.iloc[members]
    return f"{sub['band'].mode().iloc[0]}, {sub['domain'].mode().iloc[0]}: " + ", ".join(parts)


def cluster_table(real, R, lab, C, d_syn_lab, d_syn, nn_uncovered, cols, refs, tot, n_boot, seed) -> pd.DataFrame:
    k = len(C)
    w = real["w"].to_numpy()
    _, d_real = CL.assign(R, C)
    rows = []
    cis = {n: boot_cost(real.assign(cluster=lab), k, f"k_{n}", tot, n_boot, seed) for n in refs}
    for c in range(k):
        m = np.flatnonzero(lab == c)
        share = float(w[m].sum() / w.sum()) if len(m) else 0.0
        radius = float(np.quantile(d_real[m], RADIUS_Q)) if len(m) else 0.0
        inside = float(((d_syn_lab == c) & (d_syn <= radius)).mean())
        density = inside / share if share > 0 else np.nan
        r = dict(cluster=c, units=len(m), datasets=real["dataset"].iloc[m].nunique(),
                 groups=real["source_group"].iloc[m].nunique(), share=share, density=density,
                 uncovered=float(w[m][nn_uncovered[m]].sum() / w[m].sum()) if len(m) else np.nan)
        for n in refs:
            r[f"cost_{n}"] = float(real[f"k_{n}"].iloc[m].sum() / tot)
            r[f"cost_{n}_lo"], r[f"cost_{n}_hi"] = float(cis[n][0, c]), float(cis[n][1, c])
        r["description"] = describe(real, R, m, cols) if len(m) else ""
        rows.append(r)
    return pd.DataFrame(rows)


def gap_lists(t: pd.DataFrame, ref: str = "ref") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(gaps, covered but costly)."""
    base = t[(t["share"] >= MIN_SHARE) & (t[f"cost_{ref}_lo"] > 0)]
    gaps = base[base["density"] < MAX_DENSITY].copy()
    gaps["priority"] = gaps[f"cost_{ref}"] * (1 - gaps["density"])
    covered = base[base["density"] >= MAX_DENSITY]
    return (gaps.sort_values("priority", ascending=False).reset_index(drop=True),
            covered.sort_values(f"cost_{ref}", ascending=False).reset_index(drop=True))


def analyse(real: pd.DataFrame, syn: pd.DataFrame, refs=("ref", "naive"), ks=range(30, 61, 5), seeds: int = 5,
            min_share: float = 0.003, n_boot: int = 1000, seed: int = 0, log=lambda s: None) -> dict:
    """real: sampled units with features, w, k_<ref>, tw, task, source_group, dataset, band, domain; syn: features."""
    cols = list(FE.GAP_FEATURES)
    R, S, _ = CV.rank_space(real, {"b0": syn}, cols)
    S = S["b0"]
    lab, C, info = CL.fit(R, real["w"].to_numpy(), ks, seeds, min_share, log)
    syn_lab, syn_d = CL.assign(S, C)
    grp = np.unique(real["source_group"].astype(str), return_inverse=True)[1]     # integer codes: fast to compare
    nn_real, _ = CV.nearest(R, R, grp, grp)
    thr = float(np.quantile(nn_real[np.isfinite(nn_real)], 0.95))
    nn_syn, nn_ix = CV.nearest(R, S)
    unc = nn_syn > thr
    drop = real["dataset"].str.startswith(EXCLUDE).to_numpy()
    out = dict(labels=lab, centroids=C, info={**info, "threshold": thr}, nn_syn=nn_ix, R=R, S=S, syn_labels=syn_lab, cols=cols)
    for name, keep in (("main", ~drop), ("with_thermobench", np.ones(len(real), bool))):
        r = real[keep].reset_index(drop=True)
        tab = cluster_table(r, R[keep], lab[keep], C, syn_lab, syn_d, unc[keep], cols, refs, total_weight(r), n_boot, seed)
        out[name] = (tab, *gap_lists(tab, refs[0]))
    return out


# ------------------------------------------------------------------------------------------------------------ CLI
def _md(df: pd.DataFrame) -> str:
    from tideforge.tfbench.report import _md as md
    return md(df)


def _show(df: pd.DataFrame, top: int = 30) -> str:
    if df.empty:
        return "(none)"
    cols = ["cluster", "share", "density", "uncovered", "cost_ref", "cost_ref_lo", "cost_ref_hi", "cost_naive", "datasets",
            "description"]
    t = df[cols].head(top).copy()
    for c in ("share", "uncovered"):
        t[c] = t[c].map(lambda v: f"{100 * v:.1f}%")
    t["density"] = t["density"].map(lambda v: f"{v:.2f}")
    for c in ("cost_ref", "cost_ref_lo", "cost_ref_hi", "cost_naive"):
        t[c] = t[c].map(lambda v: f"{v:+.5f}")
    return _md(t)


def summary(res: dict, n_units: int, n_all: int, exact: float, sampled: float, ref_name: str) -> str:
    tab, gaps, covered = res["main"]
    i = res["info"]
    L = [f"# Gap loop: tfbench tuning, ft3_main vs {ref_name}", "",
         f"- units: {n_all:,} (sampled {n_units:,}); clusters: k={i['k_chosen']} chosen by stability, {i['k_final']} after "
         "dissolving clusters under 0.3% of weight",
         f"- weighted mean log error ratio over tasks: {exact:+.5f} exact, {sampled:+.5f} from the sampled units "
         "(without thermobench; cluster costs add up to the latter)",
         "- stability by k: " + ", ".join(f"{k}: {v:.3f}" for k, v in i["stability"].items()),
         "- daytype_contrast is computed without timestamps: it cannot say which days are the weekend, only that two "
         "adjacent days of a seven-day cycle differ from the other five",
         "- context cut to min(8192, max(2048, 3 S)); seasons longer than a third of the cut are not detected",
         "- B0 has no NaN, so clusters defined by missing values are uncovered by construction",
         "", f"## Gaps (share >= 0.5%, density < {MAX_DENSITY}, cost CI above 0; ranked by cost x (1 - density))", _show(gaps),
         "", "## Covered but costly (density >= 0.3: model or precision problems, not missing data)", _show(covered),
         "", "## Gaps with thermobench included", _show(res["with_thermobench"][1]),
         "", "## All clusters (without thermobench), by cost", _show(tab.sort_values("cost_ref", ascending=False), 80), ""]
    return "\n".join(L)


def exact_ratio(df: pd.DataFrame, name: str = "ref") -> float:
    d = df[~df["dataset"].str.startswith(EXCLUDE)]
    return float((d["tw"] * d[f"c_{name}"]).sum() / total_weight(d))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--naive", required=True)
    ap.add_argument("--ref-name", default="timestral_28m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.1.0")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--release-root")
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--n-synth", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import tideforge.gen as G
    from tideforge.diagnose import synth
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)                                  # noqa: E731
    units = pd.read_parquet(a.ours)
    df = attribute(units, {"ref": pd.read_parquet(a.ref), "naive": pd.read_parquet(a.naive)})
    s = sample_units(df, ("ref", "naive"), a.per_group, a.seed)
    log(f"{len(df):,} units with finite errors in all three runs; {len(s):,} sampled")
    xs = real_contexts(s, a.version, a.tier, a.release_root, a.workers)
    save_series(out / "real_contexts.npz", xs)
    log("features of the real units")
    real = pd.concat([s, features_of(xs, a.workers)], axis=1)
    log(f"B0 windows: {a.n_synth:,}")
    sx = synth.windows(G.b0(), [len(x) for x in xs], a.n_synth, seed=a.seed, batch=512)
    save_series(out / "b0_windows.npz", sx)
    syn = features_of(sx, a.workers)
    log("clusters")
    res = analyse(real, syn, n_boot=a.n_boot, seed=a.seed, log=log)
    real.assign(cluster=res["labels"], nearest_b0=res["nn_syn"]).to_parquet(out / "real_units.parquet", index=False)
    syn.assign(cluster=res["syn_labels"]).to_parquet(out / "b0_features.parquet", index=False)
    tab, gaps, covered = res["main"]
    tab.to_csv(out / "clusters.csv", index=False)
    gaps.to_csv(out / "gaps.csv", index=False)
    covered.to_csv(out / "covered_costly.csv", index=False)
    res["with_thermobench"][1].to_csv(out / "gaps_with_thermobench.csv", index=False)
    (out / "info.json").write_text(json.dumps({**res["info"], "args": vars(a)}, indent=1, default=str), encoding="utf-8")
    exact = exact_ratio(df)
    keep = s[~s["dataset"].str.startswith(EXCLUDE)]
    text = summary(res, len(s), len(df), exact, float(keep["k_ref"].sum() / total_weight(keep)), a.ref_name)
    (out / "summary.md").write_text(text, encoding="utf-8")
    log(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

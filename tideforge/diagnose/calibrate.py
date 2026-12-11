"""Calibrate the box_stair hold, level and jump parameters on piecewise-constant series from OUTSIDE every benchmark (owner
2026-12-11, items 5E and 3). CPU. It reports fitted against default values; it changes no default.

    python -m tideforge.diagnose.calibrate --dev $TF_DATA/dev/<version> --bench-db $TF_DATA/audit/bench --out DIR

Pool: the dev set's TUNING datasets. A series is a candidate when >= 80% of its first differences are zero and it has >= 10
holds. Candidates are dropped, in this order, when
  name        the dataset's name or id matches a benchmark dataset (TIME, fev-bench, GIFT-Eval lists; tfbench manifest)
  value hash  >= 1 window of 64 points verifies against a benchmark series (devdata.audit: TIME, fev, GIFT db + a tfbench db
              built here from both tfbench splits; the locked split is only hashed, never scored)
  hold match  8 consecutive (level, hold length) pairs equal a benchmark series', levels z-scored within the 8: the value
              hash skips windows with < 8 distinct values or one value in most points, i.e. most piecewise-constant data
  unverifiable  fewer than 8 holds with two distinct levels, so neither check can see it
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ZERO_DIFF, MIN_HOLDS, RUNS = 0.8, 10, 8


def runs(x) -> tuple[np.ndarray, np.ndarray]:
    """(level, length) of the holds of a series (NaN dropped)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.zeros(0), np.zeros(0, int)
    start = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1]
    return x[start], np.diff(np.r_[start, len(x)])


def is_candidate(x) -> bool:
    lv, ln = runs(x)
    n = int(ln.sum())
    return len(ln) >= MIN_HOLDS and n > 1 and 1 - (len(ln) - 1) / (n - 1) >= MIN_ZERO_DIFF


def run_keys(x) -> set[bytes]:
    """One key per window of RUNS interior holds: z-scored levels (offset and scale free) and the lengths."""
    lv, ln = runs(x)
    lv, ln = lv[1:-1], ln[1:-1]                                   # the first and last hold are cut off by the series
    out = set()
    for i in range(len(ln) - RUNS + 1):
        v = lv[i:i + RUNS]
        sd = v.std()
        if sd > 0:
            out.add(np.round((v - v.mean()) / sd, 3).astype(np.float32).tobytes() + ln[i:i + RUNS].astype(np.int64).tobytes())
    return out


def smallest_step(lv: np.ndarray) -> float:
    d = np.abs(np.diff(lv))
    d = d[d > 0]
    return float(d.min()) if len(d) else float("nan")


def series_fit(x) -> dict:
    lv, ln = runs(x)
    inner = ln[1:-1]
    step = smallest_step(lv)
    jumps = np.abs(np.diff(lv)) / step
    win = np.asarray(x, np.float64)
    win = win[np.isfinite(win)]
    levels = [len(np.unique(win[i:i + 2048])) for i in range(0, max(1, len(win) - 2047), 2048)]
    return dict(hold=inner, jump=jumps, levels=float(np.median(levels)))


def fit(series: list[np.ndarray]) -> pd.DataFrame:
    """Fitted against default values; every series counts equally."""
    from tideforge.gen.ext import gl_piecewise as PW
    parts = [series_fit(x) for x in series]
    rng = np.random.default_rng(0)
    take = lambda k: np.concatenate([rng.choice(p[k], 200) for p in parts if len(p[k])])      # noqa: E731
    hold, jump = take("hold"), take("jump")
    levels = np.array([p["levels"] for p in parts])
    q = lambda v: ", ".join(f"p{int(100 * p)} {np.quantile(v, p):.3g}" for p in (0.01, 0.1, 0.5, 0.9, 0.99))   # noqa: E731
    return pd.DataFrame([
        dict(parameter="hold length (steps)", default=f"log-uniform {PW.HOLD[0]}..{PW.HOLD[1]}",
             fitted=f"log-uniform {max(1, np.quantile(hold, 0.01)):.0f}..{np.quantile(hold, 0.99):.0f}", quantiles=q(hold)),
        dict(parameter="distinct levels per 2048 points", default="box 2..5; staircase: not set (follows holds)",
             fitted=f"median {np.median(levels):.0f}", quantiles=q(levels)),
        dict(parameter="jump size (smallest steps)", default="staircase 1..3; counts 1..2",
             fitted=f"share of 1: {np.mean(np.isclose(jump, 1)):.0%}, <= 3: {np.mean(jump <= 3 + 1e-6):.0%}", quantiles=q(jump))])


def bench_dbs(bench_db: Path, tfbench_root: Path):
    """(value-hash dbs, names of benchmark datasets of tfbench)."""
    import pyarrow.parquet as pq

    from tideforge.devdata import audit as A
    base = A.DB.load(bench_db)
    tfb = A.DB()
    names = set()
    files = sorted((tfbench_root / "data").rglob("*.parquet")) + sorted((tfbench_root / "locked" / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"{tfbench_root}: no tfbench data files")
    for f in files:
        cfg = f.parent.name
        names.add(cfg.split("__")[0])
        t = pq.read_table(f)
        for col in t.column_names:
            if col in ("id", "timestamp"):
                continue
            for j, v in enumerate(t[col].to_pylist()):
                if isinstance(v, list) and v and not isinstance(v[0], str):
                    tfb.add(np.array([np.nan if y is None else y for y in v], np.float64), bench="tfbench", dataset=cfg,
                            item=f"{col}/{j}", freq="")
    return [base, tfb.build()], names


def name_hit(slug: str, dataset_id: str, tfb_names: set) -> bool:
    from tideforge.devdata import audit as A
    from tideforge.devdata import catalog as cat
    mine = A.tokens(slug)
    if slug in tfb_names or dataset_id in tfb_names:
        return True
    others = [A.tokens(r["dataset"]) | A.tokens(r["original_source"]) for _, r in cat.benchmarks().iterrows()]
    others += [A.tokens(n) for n in tfb_names]
    return any(mine and t and len(mine & t) / len(mine | t) >= 0.34 for t in others)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, help="a built dev version folder")
    ap.add_argument("--bench-db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tfbench-version", default="v1.1.0")
    ap.add_argument("--release-root")
    ap.add_argument("--max-per-dataset", type=int, default=500)
    a = ap.parse_args(argv)
    from tideforge.devdata import audit as A
    from tideforge.score import release as RL
    from tideforge.tfbench.report import _md
    dev, out = Path(a.dev), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((dev / "manifest.json").read_text(encoding="utf-8"))
    dbs, tfb_names = bench_dbs(Path(a.bench_db), Path(a.release_root or RL.default_release_root()) / a.tfbench_version)
    bench_keys = set()
    for db in dbs:
        for v in db.values:
            v = np.asarray(v, np.float64)
            if is_candidate(v):
                bench_keys |= run_keys(v)
    print(f"{len(bench_keys):,} hold keys from piecewise-constant benchmark series", flush=True)
    rows, kept = [], []
    for ds in man["datasets"]:
        if ds["role"] != "tuning":
            continue
        for freq in ds["tasks"]:
            df = pd.read_parquet(dev / "data" / ds["slug"] / f"{freq}.parquet")
            cands = [(sid, g.sort_values("timestamp")["value"].to_numpy(np.float64)) for sid, g in df.groupby("series_id")]
            n_all = len(cands)
            cands = [(s, x) for s, x in cands if is_candidate(x)][:a.max_per_dataset]
            r = dict(dataset=ds["slug"], freq=freq, series=n_all, candidates=len(cands), name=0, value_hash=0, hold_match=0,
                     unverifiable=0, kept=0)
            by_name = bool(cands) and name_hit(ds["slug"], str(ds["dataset_id"]), tfb_names)
            for sid, x in cands:
                if by_name:
                    r["name"] += 1
                elif any(A.match_series(x[np.isfinite(x)], db) for db in dbs):
                    r["value_hash"] += 1
                else:
                    keys = run_keys(x)
                    if not keys:
                        r["unverifiable"] += 1
                    elif keys & bench_keys:
                        r["hold_match"] += 1
                    else:
                        r["kept"] += 1
                        kept.append(x)
            if cands:
                rows.append(r)
                print(r, flush=True)
    drops = pd.DataFrame(rows)
    drops.to_csv(out / "calibration_drops.csv", index=False)
    if not kept:
        raise SystemExit("no calibration series left: see calibration_drops.csv")
    table = fit(kept)
    table.to_csv(out / "calibration.csv", index=False)
    total = drops[["series", "candidates", "name", "value_hash", "hold_match", "unverifiable", "kept"]].sum()
    text = (f"# box_stair calibration ({man['version']}, tuning datasets)\n\n"
            + ", ".join(f"{k} {int(v):,}" for k, v in total.items()) + "\n\n## Per dataset\n\n" + _md(drops)
            + "\n\n## Fitted vs default (defaults unchanged until the owner approves)\n\n" + _md(table) + "\n")
    (out / "calibration.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

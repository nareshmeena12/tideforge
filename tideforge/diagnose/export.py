"""Gap loop M1, step 1: per-series errors of a finished scorer run from its saved prediction shards (no model call).

    python -m tideforge.diagnose.export --preds <run dir>/preds/off/<fingerprint> --tasks-csv <run dir>/tasks.csv \
        --out <dir>/units_<name>.parquet [--column MASE] [--version v1.1.0] [--tier full]

--preds is always given by hand (a script outside the repo wrote Timestral's shards, so the folder cannot be recomputed).
Guard: the per-task MASE rebuilt from the shards (fev's own metric code, metrics.score_task) must equal <column> of
--tasks-csv; a wrong folder stops here. For seasonal naive: --tasks-csv of any model run with --column naive_MASE.

One row per unit (task, window row, target dim):
  mase   mean over the unit's finite horizon points of |y - median| / seasonal scale (fev's per-point scaled error)
  sql    the same for fev's scaled quantile loss (2 x pinball / scale, mean over quantiles)
  coef   the unit's share of the task's MASE: fev averages, per window and target, over ALL finite scaled points, then over
         targets and windows, so sum(coef * mase) over a task's units == the task's MASE
plus the task's tags, source group, and weight = (task weight) / (units of the task): 1 per source group in total.
Shard unit index t = position of the task in the release's task list (tier, tuning), as score wrote it.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SHARD = re.compile(r"H\d+_\w+_\d{5}\.npz")
TAG_COLS = ("dataset", "source_group", "domain", "band", "freq", "horizon_class", "covariates")


def read_preds(preds: Path, caches) -> list[np.ndarray]:
    """[task] -> q (R, D, Q, H) float64; every (row, dim) must be covered."""
    files = [f for f in sorted(Path(preds).glob("H*.npz")) if SHARD.fullmatch(f.name)]
    if not files:
        raise SystemExit(f"{preds}: no prediction shards")
    out: dict[int, np.ndarray] = {}
    seen: dict[int, np.ndarray] = {}
    for f in files:
        z = np.load(f)
        t_all, r_all, d_all, q_all = z["t"], z["r"], z["d"], z["q"]
        for t in np.unique(t_all):
            if t >= len(caches):
                raise SystemExit(f"{f}: task index {t} but only {len(caches)} tasks (wrong tier / version?)")
            c, m = caches[t], t_all == t
            R, D, H = c.info["n_rows"], len(c.info["target_columns"]), c.info["horizon"]
            if q_all.shape[-1] != H or r_all[m].max() >= R or d_all[m].max() >= D:
                raise SystemExit(f"{f}: shapes do not match task {c.name} (wrong run or release?)")
            if t not in out:
                out[t] = np.full((R, D, q_all.shape[1], H), np.nan)
                seen[t] = np.zeros((R, D), bool)
            out[t][r_all[m], d_all[m]] = q_all[m]
            seen[t][r_all[m], d_all[m]] = True
    missing = [caches[t].name for t in range(len(caches)) if t not in seen or not seen[t].all()]
    if missing:
        raise SystemExit(f"{preds}: predictions missing for {len(missing)} tasks: {missing[:5]}")
    return [out[t] for t in range(len(caches))]


def task_units(cache, q: np.ndarray) -> pd.DataFrame:
    """Per (row, dim) of one task: mase, sql, coef (see the module docstring)."""
    levels = np.asarray(cache.info["quantile_levels"], float)
    med = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
    y = np.asarray(cache.y_true, np.float64)                              # (R, H, D)
    scale = np.clip(np.asarray(cache.scale, np.float64), 0.0, None)       # (R, D)
    R, H, D = y.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.abs(y - q[:, :, med, :].transpose(0, 2, 1)) / scale[:, None, :]
        diff = y.transpose(0, 2, 1)[:, :, None, :] - q                    # (R, D, Q, H)
        lv = levels[None, None, :, None]
        pin = 2 * np.abs(diff * ((diff < 0) - lv)).mean(2).transpose(0, 2, 1) / scale[:, None, :]
    fin = np.isfinite(err)
    n = fin.sum(1)                                                        # (R, D)
    with np.errstate(invalid="ignore"):
        mase = np.where(n > 0, np.where(fin, err, 0).sum(1) / np.maximum(n, 1), np.nan)
        sql = np.where(n > 0, np.where(np.isfinite(pin), pin, 0).sum(1) / np.maximum(np.isfinite(pin).sum(1), 1), np.nan)
    coef = np.zeros((R, D))
    windows = [w for w in range(cache.info["n_windows"]) if (cache.r_win == w).any()]
    for w in windows:
        sel = np.flatnonzero(cache.r_win == w)
        tot = n[sel].sum(0)                                               # (D,)
        coef[sel] = n[sel] / np.maximum(tot, 1) / D / len(windows)
    rr, dd = np.meshgrid(np.arange(R), np.arange(D), indexing="ij")
    return pd.DataFrame(dict(row=rr.ravel(), dim=dd.ravel(), mase=mase.ravel(), sql=sql.ravel(), coef=coef.ravel()))


def build_units(specs, caches, preds: list[np.ndarray]) -> pd.DataFrame:
    parts = []
    for t, (s, c) in enumerate(zip(specs, caches)):
        u = task_units(c, preds[t])
        u.insert(0, "task", c.name)
        for k in TAG_COLS:
            u[k] = str(s["row"].get(k, ""))
        u["S"] = int(c.info["seasonality"])
        u["weight"] = float(s["row"].get("weight", 1.0)) / len(u)
        parts.append(u)
    return pd.concat(parts, ignore_index=True)


def check(caches, preds: list[np.ndarray], tasks_csv: Path, column: str = "MASE", rtol: float = 1e-6) -> int:
    """The rebuilt per-task MASE equals tasks.csv's column (NaN matches NaN). -> tasks compared."""
    from tideforge.score import metrics as MT
    ref = pd.read_csv(tasks_csv).set_index("task")[column]
    bad = []
    for c, q in zip(caches, preds):
        if c.name not in ref.index:
            raise SystemExit(f"{tasks_csv}: no row for task {c.name}")
        got, want = MT.score_task(c, q)["MASE"], float(ref[c.name])
        if not np.isclose(got, want, rtol=rtol, atol=1e-9, equal_nan=True):
            bad.append((c.name, got, want))
    if bad:
        raise SystemExit(f"{len(bad)} of {len(caches)} tasks do not reproduce {column} of {tasks_csv} (wrong --preds?): "
                         + "; ".join(f"{n}: {g:.6g} vs {w:.6g}" for n, g, w in bad[:5]))
    return len(caches)


def load_release(version: str, tier: str, release_root=None, workers: int = 8, ctx: int = 8192):
    """(specs, caches) of the tuning split in the scorer's task order."""
    from tideforge.score import release as RL
    from tideforge.score import windows as W
    rel = RL.Release(Path(release_root or RL.default_release_root()) / version)
    specs = rel.tasks(tier, "tuning")
    return specs, W.build(specs, rel.path / "_cache" / f"{tier}_tuning", ctx=ctx, workers=workers, log=lambda s: None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--tasks-csv", required=True)
    ap.add_argument("--column", default="MASE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.1.0")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--release-root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    specs, caches = load_release(a.version, a.tier, a.release_root, a.workers)
    preds = read_preds(Path(a.preds), caches)
    n = check(caches, preds, Path(a.tasks_csv), a.column)
    u = build_units(specs, caches, preds)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    u.to_parquet(out, index=False)
    print(f"{n} tasks reproduce {a.column}; {len(u):,} units -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

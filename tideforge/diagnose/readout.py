"""Campaign readout (owner 2026-12-11, item 5G): total SQL skill and the cost on chosen gap clusters, each arm against the B0
seeds. CPU.

    python -m tideforge.diagnose.readout --gap-dir $TF_ROOT/results/gap_loop --ref <timestral run>/groups_off \
        --b0 DIR DIR DIR --arm GL.1=DIR --arm GL.2=DIR --arm GL.3=DIR [--clusters 0,12,29,11,3,9] --out DIR

DIR is a scorer result folder (tasks.csv + preds/<mode>/<fingerprint>/, full tuning). Cluster membership is the saved one of
the gap analysis (real_units.parquet, the sampled units); a cluster's cost is the weighted sum of its units' parts of
log(error / reference error), scaled by units / sampled per source group; thermobench is left out. Lower cost is better.
An arm moves a number only if it falls outside the range of the B0 seeds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def best_preds(run: Path) -> Path:
    mode = run.name.removeprefix("groups_")
    dirs = sorted((run / "preds" / mode).glob("*"), key=lambda d: len(list(d.glob("H*.npz"))))
    if not dirs:
        raise SystemExit(f"{run}: no predictions under preds/{mode}")
    return dirs[-1]


def cluster_costs(units: pd.DataFrame, ref: pd.DataFrame, members: pd.DataFrame, clusters) -> dict:
    from tideforge.diagnose import gaps as GP
    df = GP.attribute(units, {"ref": ref})
    df = df[~df["dataset"].str.startswith(GP.EXCLUDE)]
    m = df.merge(members[[*GP.KEY, "cluster"]], on=GP.KEY, how="inner")
    factor = df.groupby("source_group").size() / m.groupby("source_group").size()
    m["k"] = m["tw"] * m["c_ref"] * m["source_group"].map(factor)
    tot = GP.total_weight(df)
    return {f"cost c{c}": float(m.loc[m["cluster"] == c, "k"].sum() / tot) for c in clusters}


def table(b0: list[dict], arms: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for key in b0[0]:
        v = np.array([r[key] for r in b0])
        row = dict(metric=key, b0_mean=v.mean(), b0_min=v.min(), b0_max=v.max())
        for name, r in arms.items():
            x = r[key]
            better = x > v.max() if key.startswith("skill") else x < v.min()
            worse = x < v.min() if key.startswith("skill") else x > v.max()
            row[name] = f"{x:.4f} ({x - v.mean():+.4f}{', better' if better else ', worse' if worse else ''})"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap-dir", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--b0", nargs="+", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=DIR")
    ap.add_argument("--clusters", default="0,12,29,11,3,9")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.1.0")
    ap.add_argument("--tier", default="full")
    ap.add_argument("--release-root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    from tideforge.diagnose import export as EX
    from tideforge.score import aggregate as AG
    from tideforge.tfbench.report import _md
    specs, caches = EX.load_release(a.version, a.tier, a.release_root, a.workers)
    members = pd.read_parquet(Path(a.gap_dir) / "real_units.parquet")
    clusters = [int(c) for c in a.clusters.split(",")]

    def units(run: Path):
        preds = EX.read_preds(best_preds(run), caches)
        EX.check(caches, preds, run / "tasks.csv")               # refuses a folder that does not reproduce tasks.csv
        return EX.build_units(specs, caches, preds)

    ref = units(Path(a.ref))

    def numbers(run: Path) -> dict:
        skill = AG.skill(pd.read_csv(run / "tasks.csv"), "SQL")[0]
        return {"skill SQL": 100 * skill, **cluster_costs(units(run), ref, members, clusters)}

    b0 = [numbers(Path(d)) for d in a.b0]
    arms = {s.split("=", 1)[0]: numbers(Path(s.split("=", 1)[1])) for s in a.arm}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = table(b0, arms)
    df.to_csv(out / "readout.csv", index=False)
    text = f"# Gap loop readout: {len(b0)} B0 seeds\n\nSkill: higher is better. Cost: lower is better. (arm - B0 mean); " \
        "better / worse only when outside the B0 range.\n\n" + _md(df.round(4)) + "\n"
    (out / "readout.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

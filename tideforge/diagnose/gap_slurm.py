"""Perlmutter jobs of the gap loop, M1. Writes $TF_ROOT/jobs/*.sbatch (edit this generator, not the files).

    python -m tideforge.diagnose.gap_slurm gaps     CPU node: export ft3_main / timestral_28m / seasonal naive, clusters and
                                                    gap list, plots -> $TF_ROOT/results/gap_loop
    python -m tideforge.diagnose.gap_slurm b0 --models id=/path/final.pt,...
                                                    one 1-GPU scoring job per B0 5M run: tfbench full tier, tuning, groups off
    python -m tideforge.diagnose.gap_slurm review   CPU node, after `gaps`: plots of the covered-but-costly clusters, hubness
                                                    and mutual k-NN density, the fill_season check of cluster 14
    python -m tideforge.diagnose.gap_slurm probe-flat [--models GL.1=/path/final.pt,...]
                                                    1 GPU: the flat-tail probe, ft3_main (or --models) vs Timestral-28M
    python -m tideforge.diagnose.gap_slurm gl-check CPU node, after `gaps`: box_stair sample plots, low_noise report, D6 AUC of
                                                    the new families against clusters 0 and 12
    python -m tideforge.diagnose.gap_slurm calibrate --dev $TF_DATA/dev/<version>
                                                    CPU node: box_stair calibration on dev tuning series outside every benchmark
    python -m tideforge.diagnose.gap_slurm b0-find  print r11's checkpoint (from its stats.json) and candidate B0 runs

Which prediction folder of a run: the one with the most shards under preds/off/ (owner 2026-12-11 for timestral_28m); the
export then refuses a folder that does not reproduce the run's tasks.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from tideforge.score import slurm as SS

VERSION = "v1.1.0"
RUNS = ("ft3_main", "timestral_28m")


BEST = ('# the prediction folder with the most finished shards\n'
        'best() { for d in "$1"/preds/off/*/; do printf "%s %s\\n" "$(ls "$d" | grep -c \'^H.*_[0-9]\\{5\\}\\.npz$\')" "${d%/}"; '
        'done | sort -rn | head -1 | cut -d" " -f2-; }')


def gaps_body() -> str:
    L = [f'R="$TF_ROOT/results/tfbench"; S="{VERSION}/full_tuning/groups_off"; O="$TF_ROOT/results/gap_loop"; mkdir -p "$O"',
         'export OMP_NUM_THREADS=1', BEST]
    for m in RUNS:
        L.append(f'P_{m}="$(best "$R/{m}/$S")"; echo "{m} predictions: $P_{m}"')
        L.append(f'run python -m tideforge.diagnose.export --preds "$P_{m}" --tasks-csv "$R/{m}/$S/tasks.csv" '
                 f'--out "$O/units_{m}.parquet" --workers 32')
    nv = f'$R/_naive/{VERSION}/full_tuning_tfbench'
    L.append(f'P_naive="$(best "{nv}")"; echo "naive predictions: $P_naive"')
    L.append('run python -m tideforge.diagnose.export --preds "$P_naive" --tasks-csv "$R/ft3_main/$S/tasks.csv" '
             '--column naive_MASE --out "$O/units_seasonal_naive.parquet" --workers 32')
    L.append('run python -m tideforge.diagnose.gaps --ours "$O/units_ft3_main.parquet" --ref "$O/units_timestral_28m.parquet" '
             '--naive "$O/units_seasonal_naive.parquet" --out "$O" --workers 32')
    L.append('run python -m tideforge.diagnose.gap_plots --gap-dir "$O" --preds ft3_main="$P_ft3_main" '
             '--preds timestral_28m="$P_timestral_28m" --workers 32')
    L.append('echo "$(date) gap_loop JOB DONE"')
    return "\n".join(L) + "\n"


COVERED = "29,11,3,9,23,10"


def review_body() -> str:
    L = [f'R="$TF_ROOT/results/tfbench"; S="{VERSION}/full_tuning/groups_off"; O="$TF_ROOT/results/gap_loop"',
         'export OMP_NUM_THREADS=8', BEST]
    for m in RUNS:
        L.append(f'P_{m}="$(best "$R/{m}/$S")"; echo "{m} predictions: $P_{m}"')
    L.append(f'run python -m tideforge.diagnose.gap_plots --gap-dir "$O" --clusters {COVERED} --preds ft3_main="$P_ft3_main" '
             '--preds timestral_28m="$P_timestral_28m" --workers 32')
    L.append(f'run python -m tideforge.diagnose.density --gap-dir "$O" --covered {COVERED}')
    L.append('run python -m tideforge.diagnose.fill_check --gap-dir "$O" --cluster 14')
    L.append('echo "$(date) gap_review JOB DONE"')
    return "\n".join(L) + "\n"


def probe_body(models: list | None = None) -> str:
    ck = " ".join(f'--ckpt "{n}={p}"' for n, p in models) if models else '--ckpt "$FT3_MAIN_CKPT"'
    sub = "probe_flat_5m" if models else "probe_flat"
    return (f'run python -m tideforge.diagnose.probe_flat {ck} --ref timestral28m '
            f'--out "$TF_ROOT/results/gap_loop/{sub}"\necho "$(date) probe_flat JOB DONE"\n')


def gl_check_body() -> str:
    O = '"$TF_ROOT/results/gap_loop"'
    return "\n".join([
        "export OMP_NUM_THREADS=8",
        'run python -m tideforge.diagnose.gl_samples --out "$TF_ROOT/results/gap_loop/gl"',
        'run python -m tideforge.diagnose.gl_noise --out "$TF_ROOT/results/gap_loop/gl"',
        f"run python -m tideforge.diagnose.gap_realism --gap-dir {O} --workers 32",
        'echo "$(date) gap_gl_check JOB DONE"']) + "\n"


def calibrate_body(dev: str) -> str:
    return (f'export OMP_NUM_THREADS=8\nrun python -m tideforge.diagnose.calibrate --dev "{dev}" --bench-db "$TF_DATA/audit/bench" '
            '--out "$TF_ROOT/results/gap_loop/calibration"\necho "$(date) gap_calibrate JOB DONE"\n')


def cpu_header(name: str, time: str, account: str) -> str:
    h = SS.header(name, time, account)
    h = h.replace("#SBATCH -C gpu", "#SBATCH -C cpu").replace("#SBATCH --gpus=1\n", "").replace("#SBATCH -c 32", "#SBATCH -c 64")
    h = h.replace("; nvidia-smi --query-gpu=name,memory.total --format=csv", "")
    return h.replace("#SBATCH -A " + account, "#SBATCH -A " + re.sub(r"_g$", "", account))


def b0_find(root: Path) -> list[str]:
    st = root / "results" / "tfbench" / "b0_5m_r11_prefix" / VERSION / "fast_tuning" / "groups_off" / "stats.json"
    lines = []
    if st.exists():
        ck = json.loads(st.read_text(encoding="utf-8"))["model"]
        lines.append(f"b0_5m_r11 checkpoint: {ck}")
        runs = Path(ck).parent.parent
    else:
        lines.append(f"{st}: not found")
        runs = root / "runs"
    found = sorted(str(p / "final.pt") for p in runs.glob("*") if p.name.startswith(("E0.7-", "R1.1-"))
                   and (p / "final.pt").exists())
    lines.append("finished B0 runs (E0.7 = the screen recipe, dropout 0.1; R1.1 = the same with dropout 0):")
    lines += [f"  {f}" for f in found] or ["  (none)"]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gaps", "review", "probe-flat", "gl-check", "calibrate", "b0", "b0-find"))
    ap.add_argument("--models", help="b0, probe-flat: id=checkpoint,...")
    ap.add_argument("--dev", help="calibrate: the built dev version folder")
    ap.add_argument("--time")
    ap.add_argument("--out", help="folder for the job files (default $TF_ROOT/jobs)")
    a = ap.parse_args(argv)
    root, account = os.environ.get("TF_ROOT"), os.environ.get("NERSC_ACCOUNT")
    if a.cmd == "b0-find":
        print("\n".join(b0_find(Path(root or "."))))
        return 0
    if not account or not (a.out or root):
        raise SystemExit("NERSC_ACCOUNT / TF_ROOT not set (source scripts/perlmutter/env.sh)")
    out = Path(a.out) if a.out else Path(root) / "jobs"
    out.mkdir(parents=True, exist_ok=True)
    jobs = {}
    if a.cmd == "gaps":
        jobs["gap_loop"] = cpu_header("gap_loop", a.time or "04:00:00", account) + gaps_body()
    elif a.cmd == "review":
        jobs["gap_review"] = cpu_header("gap_review", a.time or "01:00:00", account) + review_body()
    elif a.cmd == "probe-flat":
        models = [x.split("=", 1) for x in (a.models or "").split(",") if x]
        name = "probe_flat_5m" if models else "probe_flat"
        jobs[name] = SS.header(name, a.time or "00:30:00", account) + probe_body(models)
    elif a.cmd == "gl-check":
        jobs["gap_gl_check"] = cpu_header("gap_gl_check", a.time or "01:00:00", account) + gl_check_body()
    elif a.cmd == "calibrate":
        if not a.dev:
            raise SystemExit("calibrate needs --dev <built dev version folder>")
        jobs["gap_calibrate"] = cpu_header("gap_calibrate", a.time or "02:00:00", account) + calibrate_body(a.dev)
    else:
        models = [x.split("=", 1) for x in (a.models or "").split(",") if x]
        if not models or any(len(m) != 2 or not re.fullmatch(r"[\w.-]+", m[0]) for m in models):
            raise SystemExit("b0 needs --models id=checkpoint,...")
        for mid, ck in models:
            body = (f'run python -m tideforge.score.run score --model "{ck}" --model-id {mid} --tier full --groups off '
                    f'--version {VERSION}\necho "$(date) {mid} JOB DONE"\n')
            jobs[f"score_{mid}_full"] = SS.header(f"score_{mid}_full", a.time or "02:00:00", account) + body
    for name, text in jobs.items():
        p = out / f"{name}.sbatch"
        p.write_bytes(text.encode("utf-8"))
        print(f"wrote {p}\nsubmit: cd $TF_ROOT/logs && sbatch {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

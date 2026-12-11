"""Flat-tail probe (owner 2026-12-11): a step series followed by an exactly constant tail. The right forecast is the tail
value, flat. GPU job.

    python -m tideforge.diagnose.probe_flat --ckpt $FT3_MAIN_CKPT --ref timestral28m --out $TF_ROOT/results/gap_loop/probe_flat
    python -m tideforge.diagnose.probe_flat --ckpt GL.1=/path/final.pt --ckpt GL.2=/path/final.pt --out DIR     # several, 5M too

Series: a head of 2048 points (levels uniform on [0, 100], holds uniform 20..200), then one more level held for exactly
`tail` points (64, 256, 1024, 2048); H = 48 and 720; --n series per cell, the same series for both models. ft3 runs as in
the scorer (score.adapters.ft3, rescale on); the reference through eval.public_models with its defaults.
Per cell and model, means over series of (all in units of the head's std of levels):
  median_std   std of the median forecast over the horizon (0 = flat)
  mae          |median - tail value|
  first        |first forecast step - tail value|
  mase         mae in the usual scale: mean |y_t - y_(t-1)| of the context (tiny here: these series barely move)
probe_flat_norm.csv / a second table: the normalisation on these contexts (ft3 models). The scorer maps the series by median
and MAD, the model then divides by the running std of all observed points and applies asinh; all horizon steps share that one
mean and std and the output map back is one shift and scale, so wiggle along the horizon comes from the head. Columns:
  running_std  std (after the scorer's map) the model uses at the last context step
  tail_asinh   asinh((tail value - running mean) / running std): the input value of every tail point
  head_std     std over the horizon of the median in the model's output space (before sinh and the rescale)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HEAD, TAILS, HORIZONS = 2048, (64, 256, 1024, 2048), (48, 720)


def series(n: int, tail: int, seed: int = 0) -> list[np.ndarray]:
    """n series; the head and the final level of series i do not depend on the tail length."""
    out = []
    for i in range(n):
        rng = np.random.default_rng((seed, i))
        parts, total = [], 0
        while total < HEAD:
            h = int(rng.integers(20, 201))
            parts.append(np.full(h, rng.uniform(0, 100)))
            total += h
        out.append(np.concatenate([np.concatenate(parts)[:HEAD], np.full(tail, rng.uniform(0, 100))]).astype(np.float32))
    return out


def score(x: np.ndarray, median: np.ndarray) -> dict:
    flat = float(x[-1])
    unit = float(x[:HEAD].std())
    naive = float(np.abs(np.diff(x.astype(np.float64))).mean())
    err = np.abs(np.asarray(median, np.float64) - flat)
    return dict(median_std=float(np.std(median)) / unit, mae=float(err.mean()) / unit, first=float(err[0]) / unit,
                mase=float(err.mean()) / naive)


def normalised(x: np.ndarray, median: np.ndarray) -> dict:
    from tideforge.score.adapters.ft3 import affine
    z, c, s = affine(x)
    z = z.astype(np.float32).astype(np.float64)
    mu, sd = float(z.mean()), max(float(z.std()), 1e-3)
    out = np.arcsinh(((np.asarray(median, np.float64) - c) / s - mu) / sd)
    return dict(running_std=sd, tail_asinh=float(np.arcsinh((z[-1] - mu) / sd)), head_std=float(np.std(out)))


def run(models: dict, n: int = 32, seed: int = 0, log=print) -> tuple[pd.DataFrame, dict]:
    """models: name -> f(list of series, H) -> (n, H) medians. -> (table, medians {(name, tail, H): array})."""
    rows, med = [], {}
    for tail in TAILS:
        xs = series(n, tail, seed)
        for H in HORIZONS:
            for name, f in models.items():
                m = np.asarray(f(xs, H), np.float64)
                med[(name, tail, H)] = m
                s = pd.DataFrame([score(x, q) for x, q in zip(xs, m)]).mean()
                rows.append(dict(tail=tail, H=H, model=name, **s.to_dict()))
                log(f"tail {tail} H {H} {name}: " + ", ".join(f"{k} {v:.4g}" for k, v in s.items()))
    return pd.DataFrame(rows), med


def ft3_fn(ckpt, device=None):
    from tideforge.score.adapters.ft3 import Ft3
    pred = Ft3(ckpt, device=device)
    mid = int(np.argmin(np.abs(np.asarray(pred.quantile_levels) - 0.5)))
    return lambda xs, H: pred.predict(xs, H)[:, mid]


def public_fn(name: str, device="cuda", batch: int = 16):
    from tideforge.eval import public_models as PM
    ad = PM.make(name, device)

    def f(xs, H):
        out = []
        for i in range(0, len(xs), batch):
            items = [dict(targets=np.asarray(x, np.float64)[None], past=[], known=[]) for x in xs[i:i + batch]]
            q = ad.forecast(items, H)                                       # per item (1, n_levels, H)
            mid = int(np.argmin(np.abs(np.asarray(ad.levels) - 0.5)))
            out += [np.asarray(v)[0, mid] for v in q]
        return np.stack(out)
    return f


def plot(med: dict, n_series: int, out: Path, seed: int = 0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(TAILS), len(HORIZONS), figsize=(18, 11), squeeze=False)
    names = list(dict.fromkeys(k[0] for k in med))
    for i, tail in enumerate(TAILS):
        x = series(1, tail, seed)[0]
        for j, H in enumerate(HORIZONS):
            ax = axs[i, j]
            ax.plot(np.arange(-min(len(x), 3 * H + 128), 0), x[-min(len(x), 3 * H + 128):], color="0.4", lw=0.8)
            ax.plot(np.arange(H), np.full(H, x[-1]), color="k", lw=1.0, label="flat truth")
            for k, name in enumerate(names):
                col = f"C{k}"
                ax.plot(np.arange(H), med[(name, tail, H)][0], color=col, lw=1.0, label=name)
            ax.set_title(f"series 0, tail {tail}, H {H}", fontsize=9)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "probe_flat.png", dpi=100)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, action="append", help="path, or name=path; repeatable")
    ap.add_argument("--ref", default="timestral28m")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from tideforge.tfbench.report import _md
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = dict(c.split("=", 1) if "=" in c else ("ft3_main", c) for c in a.ckpt)
    models = {n: ft3_fn(p, a.device) for n, p in ckpts.items()}
    df, med = run({**models, a.ref: public_fn(a.ref, a.device)}, a.n)
    df.to_csv(out / "probe_flat.csv", index=False)
    text = "# Flat-tail probe\n\nErrors and spread in units of the head's std; 0 = a flat forecast at the tail value.\n\n" \
        + _md(df.round(5)) + "\n"
    norm = pd.DataFrame([dict(tail=tail, H=H, model=m, **pd.DataFrame(
        [normalised(x, q) for x, q in zip(series(a.n, tail), med[(m, tail, H)])]).mean().to_dict())
        for tail in TAILS for H in HORIZONS for m in ckpts])
    norm.to_csv(out / "probe_flat_norm.csv", index=False)
    text += "\n## Normalisation on these contexts\n\n" + _md(norm.round(5)) + "\n"
    (out / "probe_flat.md").write_text(text, encoding="utf-8")
    plot(med, a.n, out)
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

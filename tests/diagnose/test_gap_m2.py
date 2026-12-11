"""Calibration keys and drops, readout table, probe normalisation (owner 2026-12-11)."""
import numpy as np
import pandas as pd

from tideforge.diagnose import calibrate as CA
from tideforge.diagnose import gap_slurm
from tideforge.diagnose import probe_flat as PF
from tideforge.diagnose import readout as RD


def steps(seed, n=40):
    r = np.random.default_rng(seed)
    return np.repeat(r.integers(0, 6, n).astype(float) + np.arange(n) * 7, r.integers(3, 40, n))


def test_hold_keys_find_copies_and_ignore_scale():
    a, b = steps(0), steps(1)
    assert CA.is_candidate(a) and not CA.is_candidate(np.random.default_rng(0).normal(size=500))
    assert CA.run_keys(a) & CA.run_keys(3.5 * a[20:] - 100)
    assert not CA.run_keys(a) & CA.run_keys(b)
    assert not CA.run_keys(np.repeat([0.0, 1.0], 100))          # too few holds: unverifiable


def test_fit_reports_defaults_next_to_fitted():
    t = CA.fit([steps(i, 200) for i in range(5)])
    assert list(t["parameter"]) and {"default", "fitted", "quantiles"} <= set(t.columns)


def test_readout_marks_only_moves_outside_the_seed_range():
    b0 = [{"skill SQL": v, "cost c0": c} for v, c in ((10.0, 0.5), (10.4, 0.6), (10.2, 0.55))]
    df = RD.table(b0, {"in": {"skill SQL": 10.1, "cost c0": 0.52}, "out": {"skill SQL": 11.0, "cost c0": 0.7}})
    df = df.set_index("metric")
    assert "better" not in df.loc["skill SQL", "in"] and "worse" not in df.loc["cost c0", "in"]
    assert df.loc["skill SQL", "out"].endswith("better)") and df.loc["cost c0", "out"].endswith("worse)")


def test_probe_normalisation_of_a_flat_forecast():
    x = PF.series(1, 256)[0]
    flat = PF.normalised(x, np.full(48, x[-1]))
    assert flat["head_std"] < 1e-9 and flat["running_std"] > 0.1
    assert PF.normalised(x, x[-1] + np.sin(np.arange(48)))["head_std"] > 0


def test_new_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("NERSC_ACCOUNT", "m1_g")
    assert gap_slurm.main(["gl-check", "--out", str(tmp_path)]) == 0
    assert gap_slurm.main(["calibrate", "--dev", "$TF_DATA/dev/v1", "--out", str(tmp_path)]) == 0
    assert gap_slurm.main(["probe-flat", "--models", "GL.1=/a/final.pt", "--out", str(tmp_path)]) == 0
    assert "--gpus" not in (tmp_path / "gap_gl_check.sbatch").read_text()
    assert '--ckpt "GL.1=/a/final.pt"' in (tmp_path / "probe_flat_5m.sbatch").read_text()
    assert b"\r" not in (tmp_path / "gap_calibrate.sbatch").read_bytes()


def conftest_of_score():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("score_conftest", Path(__file__).parents[1] / "score" / "conftest.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_calibrate_end_to_end_drops_copies(tmp_path):
    import json

    from tideforge.devdata import audit as A
    sc = conftest_of_score()
    release = sc.make_release(tmp_path)
    copy = steps(5, 60)
    db = A.DB()
    db.add(2.0 * copy + 7, bench="fev", dataset="x", item="0", freq="")
    db.build().save(tmp_path / "bench")
    dev = tmp_path / "dev"
    (dev / "data" / "zzqq_meter").mkdir(parents=True)
    frames = []
    for sid, x in (("copy", copy), ("own", steps(11, 60)), ("own2", steps(12, 60))):
        frames.append(pd.DataFrame(dict(series_id=sid, timestamp=pd.date_range("2000-01-01", periods=len(x), freq="h"), value=x)))
    pd.concat(frames).to_parquet(dev / "data" / "zzqq_meter" / "h.parquet", index=False)
    (dev / "manifest.json").write_text(json.dumps(dict(version="t", datasets=[
        dict(dataset_id="zzqq", slug="zzqq_meter", role="tuning", tasks={"h": {}})])), encoding="utf-8")
    assert CA.main(["--dev", str(dev), "--bench-db", str(tmp_path / "bench"), "--out", str(tmp_path / "cal"),
                    "--tfbench-version", release.name, "--release-root", str(release.parent)]) == 0
    d = pd.read_csv(tmp_path / "cal" / "calibration_drops.csv").iloc[0]
    assert d["candidates"] == 3 and d["kept"] == 2 and d["value_hash"] + d["hold_match"] == 1
    assert "log-uniform" in (tmp_path / "cal" / "calibration.md").read_text()


def test_gap_realism_end_to_end(tmp_path):
    from tideforge.diagnose import gap_realism as GR
    from tideforge.diagnose import gaps as GP
    xs = [steps(i, 80)[:600] for i in range(40)]
    real = pd.concat([pd.DataFrame(dict(dataset=[f"d{i % 4}" for i in range(40)], cluster=[0] * 40)), GP.features_of(xs)], axis=1)
    real.to_parquet(tmp_path / "real_units.parquet", index=False)
    GP.features_of(xs).assign(cluster=0).to_parquet(tmp_path / "b0_features.parquet", index=False)
    GP.save_series(tmp_path / "real_contexts.npz", xs)
    assert GR.main(["--gap-dir", str(tmp_path), "--clusters", "0", "--n", "60", "--workers", "1"]) == 0
    t = pd.read_csv(tmp_path / "gap_realism.csv")
    assert set(t["synthetic"]) == {"box", "staircase", "stair_count", "b0"} and t["auc"].between(0, 1).all()


def test_readout_end_to_end(tmp_path):
    from tideforge.diagnose import export as EX
    from tideforge.score import run as RN
    release = conftest_of_score().make_release(tmp_path)
    assert RN.main(["score", "--release-root", str(release.parent), "--version", release.name, "--tier", "full", "--workers", "1",
                    "--out", str(tmp_path / "res"), "--n-boot", "10", "--model", "seasonal_naive"]) == 0
    run = tmp_path / "res" / "seasonal_naive" / release.name / "full_tuning" / "groups_off"
    specs, caches = EX.load_release(release.name, "full", str(release.parent), 1)
    u = EX.build_units(specs, caches, EX.read_preds(RD.best_preds(run), caches))
    (tmp_path / "gap").mkdir()
    u[["task", "row", "dim"]].assign(cluster=0).to_parquet(tmp_path / "gap" / "real_units.parquet", index=False)
    assert RD.main(["--gap-dir", str(tmp_path / "gap"), "--ref", str(run), "--b0", str(run), str(run), "--arm", f"a={run}",
                    "--clusters", "0", "--out", str(tmp_path / "ro"), "--version", release.name, "--workers", "1",
                    "--release-root", str(release.parent)]) == 0
    t = pd.read_csv(tmp_path / "ro" / "readout.csv").set_index("metric")
    assert set(t.index) == {"skill SQL", "cost c0"} and abs(t.loc["cost c0", "b0_mean"]) < 1e-9

"""Gap loop M1: failure features on constructed series; attribution adds up to the task's log ratio; sampling keeps group
weight; k-means recovers planted clusters and dissolves tiny ones; the gap rule; export on the fake release reproduces
tasks.csv and refuses wrong predictions; the end-to-end analysis and plots on a small fixture; the Slurm jobs."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tideforge.diagnose import cluster as CL
from tideforge.diagnose import export as EX
from tideforge.diagnose import features as FE
from tideforge.diagnose import gap_slurm as GS
from tideforge.diagnose import gaps as GP

# the scorer tests' fixtures (fake tfbench release, tiny checkpoint), loaded by path: tests/score is not on sys.path here
_spec = importlib.util.spec_from_file_location("score_conftest", Path(__file__).parents[1] / "score" / "conftest.py")
_score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_score)
release, tiny_ckpt = _score.release, _score.tiny_ckpt

RNG = np.random.default_rng(0)


def sine(n, p, noise=0.0, seed=0):
    return 10 + 3 * np.sin(2 * np.pi * np.arange(n) / p) + noise * np.random.default_rng(seed).normal(size=n)


# ------------------------------------------------------------------------------------------------------------ features
def test_hold_and_step_features():
    y = np.repeat([1.0, 5.0, 2.0, 8.0], 50)
    f = FE.failure_features(y, 1)
    assert f["hold_share"] > 0.95 and np.isclose(f["longest_hold_frac"], 0.25) and f["n_steps"] == 3
    g = FE.failure_features(sine(200, 24, 0.3), 24)
    assert g["hold_share"] == 0 and g["n_steps"] == 0


def test_missing_and_end_outage():
    y = sine(240, 24)
    y[50:55] = np.nan
    y[-3:] = np.nan
    f = FE.failure_features(y, 24)
    assert np.isclose(f["nan_share"], 8 / 240) and f["nan_runs"] == 2 and f["nan_at_end"] == 1 and f["zero_runs_end"] == 3
    z = sine(240, 24)
    z[-30:] = 0.0
    assert FE.failure_features(z, 24)["zero_runs_end"] == 30
    assert FE.failure_features(sine(240, 24), 24)["nan_at_end"] == 0


def test_end_anomaly_repeat_snr():
    y = sine(480, 24, 0.05)
    clean = FE.failure_features(y, 24)
    bad = y.copy()
    bad[-24:] += 8
    assert clean["end_anomaly"] < 3 < FE.failure_features(bad, 24)["end_anomaly"]
    assert clean["repeat_strength"] > 0.98 and clean["snr"] > 2
    noise = FE.failure_features(RNG.normal(size=480), 24)
    assert abs(noise["repeat_strength"]) < 0.6 and noise["snr"] < 0


def test_daytype_contrast_needs_no_timestamps():
    days = [sine(24, 24) * (1.0 if d % 7 < 5 else 0.4) for d in range(35)]
    y = np.concatenate(days)
    for shift in (0, 24 * 3):                                        # wherever the "weekend" falls in the window
        assert FE.daytype_contrast(y[shift:], 24) > 0.5
        assert FE.daytype_contrast(y[shift:], 168) > 0.5             # a weekly detected period means 24-step days
    assert FE.daytype_contrast(sine(24 * 35, 24), 24) < 0.05
    assert np.isnan(FE.daytype_contrast(sine(24 * 10, 24), 24)) and np.isnan(FE.daytype_contrast(y, 50))


def test_onoff():
    y = np.tile(np.r_[np.zeros(18), np.ones(6) * 5], 10)
    f = FE.failure_features(y, 24)
    assert np.isclose(f["onoff_duty"], 0.25) and np.isclose(f["onoff_switches"], 2, atol=0.2)


def test_gap_features_keys_and_flat():
    f = FE.gap_features(np.r_[np.ones(100), np.nan, np.ones(20)])
    assert set(FE.FAILURE) <= set(f) and f["nan_runs"] == 1
    assert set(FE.GAP_FEATURES) >= set(FE.SYNTH_COMPARABLE)


# ------------------------------------------------------------------------------------------------------------ attribution
def units_frame(err, task="t1", group="g", w=1.0):
    n = len(err)
    return pd.DataFrame(dict(task=task, row=np.arange(n), dim=0, dataset=group, source_group=group, domain="x", band="hourly",
                             S=24, mase=err, coef=1 / n, weight=w / n))


def test_attribution_sums_to_log_ratio_and_sampling():
    a = pd.concat([units_frame([0.5, 2.0, 1.0], "t1", "g", 0.5), units_frame([0.001, 0.003], "t2", "g", 0.5),
                   units_frame(list(RNG.uniform(1, 2, 500)), "t3", "h", 1.0)], ignore_index=True)
    b = a.assign(mase=a["mase"] * RNG.uniform(0.5, 1.5, len(a)))
    df = GP.attribute(a, {"ref": b})
    for t, g in df.groupby("task"):
        Ea = (g["coef"] * g["e"]).sum()
        Eb = (g["coef"] * g["e_ref"]).sum()
        assert np.isclose(g["c_ref"].sum(), np.log(Ea / Eb))
    s = GP.sample_units(df, ["ref"], per_group=100)
    assert s.groupby("source_group").size().to_dict() == {"g": 5, "h": 100}
    np.testing.assert_allclose(s.groupby("source_group")["w"].sum(), df.groupby("source_group")["uw"].sum())
    assert np.isclose(s[s["source_group"] == "g"]["k_ref"].sum(), (df["tw"] * df["c_ref"])[df["source_group"] == "g"].sum())


# ------------------------------------------------------------------------------------------------------------ clusters
def test_kmeans_recovers_clusters_and_dissolves_tiny():
    centres = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    X = np.vstack([c + 0.03 * RNG.normal(size=(100, 2)) for c in centres])
    X = np.vstack([X, [[3.0, 3.0]]])                                  # one far unit: under the minimum share
    w = np.ones(len(X))
    lab, C, info = CL.fit(X, w, ks=[4, 5, 8], seeds=3, min_share=0.01)
    assert info["k_chosen"] in (4, 5) and info["k_final"] == len(C)
    assert (np.bincount(lab, weights=w) / w.sum()).min() >= 0.01
    assert CL.adjusted_rand(lab[:400], np.repeat(np.arange(4), 100)) > 0.95
    assert CL.adjusted_rand(lab, lab) == 1.0


def test_gap_rule():
    t = pd.DataFrame(dict(cluster=range(5), share=[0.1, 0.1, 0.001, 0.1, 0.1], density=[0.1, 0.8, 0.1, 0.2, 0.0],
                          cost_ref=[0.02, 0.05, 0.1, 0.01, 0.5], cost_ref_lo=[0.01, 0.01, 0.01, 0.001, -0.1]))
    gaps, covered = GP.gap_lists(t)
    assert list(gaps["cluster"]) == [0, 3] and list(covered["cluster"]) == [1]


# ------------------------------------------------------------------------------------------------------------ export
def test_export_on_release(release, tmp_path, tiny_ckpt):
    from tideforge.score import run as RN
    assert RN.main(["score", "--release-root", str(release.parent), "--version", release.name, "--tier", "full",
                    "--workers", "1", "--device", "cpu", "--out", str(tmp_path / "res"), "--n-boot", "5",
                    "--model", str(tiny_ckpt), "--model-id", "tiny", "--groups", "off"]) == 0
    run = tmp_path / "res" / "tiny" / release.name / "full_tuning" / "groups_off"
    preds = next(p for p in (run / "preds" / "off").iterdir() if p.is_dir())
    args = ["--preds", str(preds), "--tasks-csv", str(run / "tasks.csv"), "--out", str(tmp_path / "u.parquet"),
            "--version", release.name, "--release-root", str(release.parent), "--workers", "1"]
    assert EX.main(args) == 0
    u = pd.read_parquet(tmp_path / "u.parquet")
    t = pd.read_csv(run / "tasks.csv").set_index("task")
    got = u.assign(x=u["coef"] * u["mase"].fillna(0)).groupby("task")["x"].sum()
    np.testing.assert_allclose(got.loc[t.index], t["MASE"], rtol=1e-6)                # coef: the units add up to the task
    assert np.isclose(u.groupby("source_group")["weight"].sum(), 1.0).all()
    from tideforge.diagnose import gap_plots as PL
    _, caches = EX.load_release(release.name, "full", release.parent, 1)
    g = tmp_path / "gap"
    g.mkdir()
    xs = [caches[[c.name for c in caches].index(t)].past(int(r), int(d)) for t, r, d in u[["task", "row", "dim"]].itertuples(index=False)]
    GP.save_series(g / "real_contexts.npz", xs)
    GP.save_series(g / "b0_windows.npz", [sine(len(x), 7) for x in xs])
    pd.concat([u, GP.features_of(xs)], axis=1).assign(cluster=0, nearest_b0=0).to_parquet(g / "real_units.parquet", index=False)
    pd.DataFrame([dict(cluster=0, share=1.0, density=0.1, cost_ref=0.01, description="x")]).to_csv(g / "gaps.csv", index=False)
    files = PL.plot(g, {"tiny": preds}, caches)
    assert len(files) == 1 and files[0].stat().st_size > 10_000
    out = tmp_path / "loop"
    assert GP.main(["--ours", str(tmp_path / "u.parquet"), "--ref", str(tmp_path / "u.parquet"), "--naive",
                    str(tmp_path / "u.parquet"), "--out", str(out), "--version", release.name, "--release-root",
                    str(release.parent), "--workers", "1", "--n-synth", "64", "--n-boot", "20"]) == 0
    assert "Gaps with thermobench included" in (out / "summary.md").read_text() and (out / "gaps.csv").exists()
    assert len(pd.read_parquet(out / "real_units.parquet")) == len(GP.load_series(out / "real_contexts.npz"))
    bad = tmp_path / "bad"
    shutil.copytree(preds, bad)
    f = sorted(bad.glob("H*.npz"))[0]
    z = dict(np.load(f))
    z["q"] = z["q"] + 5.0
    np.savez(f, **z)
    with pytest.raises(SystemExit, match="do not reproduce"):
        EX.main([str(bad) if x == str(preds) else x for x in args])


# ------------------------------------------------------------------------------------------------------------ analysis
def test_analyse_finds_the_planted_gap(tmp_path):
    """Real: noisy sines (B0-like) and square waves (not in the synthetic set, and where we lose) -> the squares are a gap."""
    sq = [np.tile(np.r_[np.zeros(18), np.ones(6) * (3 + i % 3)], 20) for i in range(60)]
    sn = [sine(480, 24, 1.0, seed=i) for i in range(120)]
    syn = GP.features_of([sine(480, 24, 1.0, seed=1000 + i) for i in range(300)])
    xs = sq + sn
    err = np.r_[RNG.uniform(1.5, 2.0, 60), RNG.uniform(0.9, 1.1, 120)]
    parts = [units_frame(list(err[i:i + 10]), f"t{i}", f"g{i // 10}") for i in range(0, 180, 10)]
    a = pd.concat(parts, ignore_index=True)
    df = GP.attribute(a, {"ref": a.assign(mase=1.0), "naive": a.assign(mase=2.0)})
    s = GP.sample_units(df, ["ref", "naive"])
    order = [int(t[1:]) + int(r) for t, r in zip(s["task"], s["row"])]           # sampling reorders by source group
    real = pd.concat([s, GP.features_of([xs[i] for i in order])], axis=1)
    res = GP.analyse(real, syn, ks=[2, 3], seeds=3, n_boot=200)
    tab, gaps, _ = res["main"]
    assert len(gaps) >= 1
    members = np.flatnonzero(res["labels"] == int(gaps["cluster"].iloc[0]))
    assert np.mean([order[i] < 60 for i in members]) > 0.9
    assert np.isclose(tab["cost_ref"].sum(), (s["k_ref"].sum()) / GP.total_weight(s))
    assert "Covered but costly" in GP.summary(res, len(s), len(df), 0.1, 0.1, "ref")


def test_series_roundtrip(tmp_path):
    xs = [np.arange(5.0), np.array([np.nan, 1.0])]
    GP.save_series(tmp_path / "s.npz", xs)
    for x, y in zip(xs, GP.load_series(tmp_path / "s.npz")):
        np.testing.assert_array_equal(x, y)
    assert GP.cut_length(24) == 2048 and GP.cut_length(1440) == 4320 and GP.cut_length(10080) == 8192


# ------------------------------------------------------------------------------------------------------------ jobs
def test_jobs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NERSC_ACCOUNT", "m0000_g")
    monkeypatch.setenv("TF_ROOT", str(tmp_path))
    assert GS.main(["gaps"]) == 0
    t = (tmp_path / "jobs" / "gap_loop.sbatch").read_text()
    assert "-C cpu" in t and "--gpus" not in t and "-A m0000\n" in t and t.count("diagnose.export --preds") == 3
    assert GS.main(["b0", "--models", "b0_s1=/x/final.pt,b0_s2=/y/final.pt"]) == 0
    s = (tmp_path / "jobs" / "score_b0_s1_full.sbatch").read_text()
    assert "--tier full --groups off" in s and "--gpus=1" in s
    if shutil.which("bash"):
        for f in (tmp_path / "jobs").glob("*.sbatch"):
            r = subprocess.run(["bash", "-n"], input=f.read_bytes(), capture_output=True)
            assert r.returncode == 0, r.stderr.decode()
    runs = tmp_path / "runs"
    for n in ("E0.7-a-s1", "R1.1-b-s0"):
        (runs / n).mkdir(parents=True)
        (runs / n / "final.pt").write_bytes(b"x")
    st = tmp_path / "results" / "tfbench" / "b0_5m_r11_prefix" / "v1.1.0" / "fast_tuning" / "groups_off"
    st.mkdir(parents=True)
    (st / "stats.json").write_text(json.dumps(dict(model=str(runs / "R1.1-b-s0" / "final.pt"))))
    assert GS.main(["b0-find"]) == 0
    out = capsys.readouterr().out
    assert "R1.1-b-s0" in out and "E0.7-a-s1" in out

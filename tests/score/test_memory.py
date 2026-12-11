"""Memory limits of the scorer: shards forecast in lane-capped calls, predictions assembled on disk, the stage monitor, and
one gap-fill job per (fill, groups mode) with finished combinations skipped."""
import shutil
import subprocess

import numpy as np
import pytest

from tideforge.score import mem as MEM
from tideforge.score import predict as PR
from tideforge.score import release as RL
from tideforge.score import run as RN
from tideforge.score import slurm as SL
from tideforge.score import windows as W
from tideforge.score.adapters.ft3 import Ft3


def test_call_points_split_changes_neither_forecasts_nor_shards(release, tmp_path, tiny_ckpt, monkeypatch):
    caches = W.build(RL.Release(release).tasks("full", "tuning"), tmp_path / "cache", workers=1)
    pred = Ft3(tiny_ckpt, device="cpu", name="tiny")
    calls = []
    orig = pred.predict
    monkeypatch.setattr(pred, "predict", lambda x, *a, **k: calls.append(len(x)) or orig(x, *a, **k))
    for mode in ("off", "on"):
        calls.clear()
        whole, st = PR.run(caches, pred, mode, tmp_path / "whole", "tiny")
        n = len(calls)
        calls.clear()
        split, st2 = PR.run(caches, pred, mode, tmp_path / "split", "tiny", call_points=700)
        assert len(calls) > n and st2["shards"] == st["shards"] and st2["series"] == st["series"]
        for k in whole:
            np.testing.assert_allclose(split[k], whole[k], rtol=2e-4, atol=2e-3)
        names = sorted(f.name for f in (tmp_path / "split").rglob(PR.SHARD_GLOB) if mode in f.parts)
        assert names == sorted(f.name for f in (tmp_path / "whole").rglob(PR.SHARD_GLOB) if mode in f.parts)
    assert isinstance(split[caches[0].name], np.memmap) and split.path(caches[0].name).exists()


def test_lane_points_count_covariates(release, tmp_path):
    caches = W.build(RL.Release(release).tasks("full", "tuning"), tmp_path / "cache", workers=1)
    t = [c.name for c in caches].index("b__h/short/cov")
    c = caches[t]
    L = int(c.r_end[0] - c.r_start[0])
    assert PR._lane_points(caches, (t, 0), "group", None) == 4 * L          # target + temp + price + hol
    assert PR._lane_points(caches, (t, 0, 0), "plain", 100) == min(L, 100)


def test_monitor_counts_children_once_by_pss(tmp_path):
    for pid, ppid, pss in ((10, 1, 1024), (11, 10, 2048), (12, 11, 4096), (99, 1, 8192)):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} (py (x)) S {ppid} 0 0\n")
        (d / "smaps_rollup").write_text(f"Rss: 999999 kB\nPss: {pss * 1024} kB\n")
    own, tree = MEM.tree_gib(10, tmp_path)
    assert own == 1.0 and tree == 7.0


def test_gap_fill_jobs_skip_finished_combinations(release, tmp_path, tiny_ckpt, monkeypatch, capsys):
    root = tmp_path / "root"
    monkeypatch.setenv("NERSC_ACCOUNT", "m0000_g")
    monkeypatch.setenv("TF_ROOT", str(root))
    rel = tmp_path / "releases"
    shutil.copytree(release, rel / "v1.1.0")
    monkeypatch.setattr(RL, "default_release_root", lambda: rel)
    argv = ["gap-fill", "--model-id", "tiny", "--model", str(tiny_ckpt), "--gpus", "2"]
    assert SL.main(argv) == 0
    jobs = sorted(p.name for p in (root / "jobs").glob("*.sbatch"))
    assert len(jobs) == 6
    text = (root / "jobs" / "score_gapfill_mask_on.sbatch").read_text()
    assert "--gpus=2" in text and "#SBATCH -c 64" in text and "--groups on --gap-fill mask" in text
    if shutil.which("bash"):
        assert subprocess.run(["bash", "-n"], input=text.encode(), capture_output=True).returncode == 0
    assert not SL.combo_cached("tiny", "fill_season", "on", str(root))
    assert RN.main(["score", "--model", str(tiny_ckpt), "--model-id", "tiny", "--tier", "full", "--version", "v1.1.0",
                    "--release-root", str(rel), "--groups", "on", "--device", "cpu", "--workers", "1",
                    "--n-boot", "10", "--out", str(root / "results" / "tfbench")]) == 0
    assert SL.combo_cached("tiny", "fill_season", "on", str(root))
    assert not SL.combo_cached("tiny", "fill_season", "off", str(root))
    assert not SL.combo_cached("tiny", "mask", "on", str(root))
    shutil.rmtree(root / "jobs")
    capsys.readouterr()
    assert SL.main(argv) == 0
    out = capsys.readouterr().out
    assert "score_gapfill_fill_season_on: forecasts and scores complete" in out and "compare" in out
    assert len(list((root / "jobs").glob("*.sbatch"))) == 5
    shard = next((root / "results" / "tfbench" / "tiny").rglob(PR.SHARD_GLOB))
    shard.unlink()
    assert not SL.combo_cached("tiny", "fill_season", "on", str(root))


def test_header_resources():
    h = SL.header("x", "01:00:00", "m", qos="regular")
    assert "-q regular" in h and "--gpus=4" in h and "-c 128" in h
    for g, q in ((3, "shared"), (2, "regular")):
        with pytest.raises(ValueError):
            SL.header("x", "01:00:00", "m", g, q)

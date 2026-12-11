"""--gap-fill variants and the no-NaN-marked-observed guard (owner 2026-12-11)."""
import numpy as np
import pandas as pd
import pytest
import torch

from tideforge.score import adapters as AD
from tideforge.score import gaps_fill as GF
from tideforge.score import run as RN
from tideforge.score.guard import NonFiniteInput, guard

S, DAYS = 24, 8


def nightly(daily=0.0):
    """Level + 100 per day (+ an optional daily shape); hours 0-5 closed from day 1 on."""
    t = np.arange(S * DAYS)
    y = 100.0 * (t // S) + 5.0 + daily * (t % S)
    full = y.copy()
    y[(t >= S) & (t % S < 6)] = np.nan
    return y, full


@pytest.mark.parametrize("daily", [0.0, 3.0])
def test_fill_level_follows_the_trend(daily):
    y, full = nightly(daily)
    out, lag = GF.fill_level(y, S)
    np.testing.assert_allclose(out, full, atol=1e-3)            # daily shape: only phases seen in both seasons are compared
    gap = np.isnan(y)
    assert np.array_equal(lag[gap], np.arange(len(y))[gap] // S)
    stale = GF.fill(y, S, "fill_season")
    assert np.all(stale[gap] == full[:S][np.arange(len(y))[gap] % S])      # the old fill repeats day 0 for ever


def test_fill_level_fallback_and_fill_last():
    y = np.arange(100.0)
    y[S * 0 + 3 :: S] = np.nan                                  # phase 3 is never observed
    out, lag = GF.fill_level(y, S)
    assert np.all(lag[3::S] == GF.FALLBACK) and np.all(out[3::S] == y[2::S][: len(out[3::S])])
    assert np.array_equal(GF.fill(y, 1, "fill_level"), GF.fill(y, 1, "fill_last"))
    assert np.isnan(GF.fill(y, S, "mask")[3])


@pytest.mark.parametrize("end_hour, level", [(3, 605.0), (0, 605.0), (8, 705.0)])
def test_fill_level_gap_touching_the_last_context_point(end_hour, level):
    """Closed hours 0-5, +100 a day; the context ends on day 7 at end_hour. Inside the closure that day has no observed point,
    so the newest level known is day 6's (605); with open hours seen, day 7's (705). Never the first day's 5."""
    y, full = nightly()
    L = 7 * S + end_hour + 1
    buf = np.r_[y[:L], np.full(3 * S, 1e12)]                    # what follows the context must not matter
    out = GF.fill_level_info(buf[:L], S)
    assert np.array_equal(out["filled"], GF.fill_level(y[:L].copy(), S)[0]) and out["filled"].max() < 1e6
    tail = np.arange(7 * S, min(L, 7 * S + 6))
    np.testing.assert_allclose(out["filled"][tail], level, atol=1e-3)
    assert out["cut_end"][L - 1] == (end_hour < 6)
    np.testing.assert_allclose(out["filled"][: 7 * S], full[: 7 * S], atol=1e-3)


def test_fill_level_long_outage():
    """Three missing days at the context's end. The first half day still overlaps observed data in its centred window, so
    gets the change across one season seen just before the gap (+100 here); later points know nothing newer than the donor."""
    t = np.arange(S * 8)
    y = 100.0 * (t // S) + t % S
    y[-3 * S:] = np.nan
    out = GF.fill_level_info(y, S)
    first = np.arange(5 * S, 5 * S + 6)
    np.testing.assert_allclose(out["filled"][first], 500.0 + t[first] % S)
    np.testing.assert_allclose(out["filled"][-2 * S:], np.tile(y[4 * S:5 * S], 2))
    assert np.all(out["how"][-2 * S:] == GF.NO_CHANGE) and out["filled"].max() < 600


def test_no_gaps_is_identical_in_every_variant():
    y = np.r_[np.nan, np.nan, np.random.default_rng(0).normal(size=200)]
    ref = GF.fill(y, S, "fill_season")
    for how in GF.HOW:
        assert np.array_equal(GF.fill(y, S, how), ref)


@pytest.fixture()
def preds(tiny_ckpt):
    return {h: AD.get(str(tiny_ckpt), device="cpu", gap_fill=h) for h in ("fill_season", "fill_level", "mask")}


def test_tags_and_refusal(preds, tiny_ckpt):
    assert preds["fill_season"].fp_tag == "rescale"             # the default's cached shards stay valid
    assert len({p.fp_tag for p in preds.values()}) == 3
    with pytest.raises(ValueError, match="mask"):
        AD.get("seasonal_naive", gap_fill="mask")


def gappy(n):
    y = np.sin(np.arange(n) / 5.0) + 10
    y[40:50] = np.nan
    y[-3:] = np.nan
    return y


def test_mask_reaches_the_model_unobserved(preds):
    """Single series, lone target through the group call, group with covariates (NaN history and NaN known future)."""
    p = preds["mask"]
    y = p.prepare(gappy(200), 24)
    assert np.isnan(y).sum() == 13
    q = p.predict([y, y[:90]], 16)
    assert np.isfinite(q).all()
    fut = np.r_[np.ones(8), np.full(8, np.nan)]
    out = p.predict([[y], [y, y]], 16, past_covariates=[[], [gappy(200)]], known_covariates=[[], [(gappy(200), fut)]])
    assert all(np.isfinite(a).all() for a in out)
    assert not np.allclose(preds["fill_season"].predict([preds["fill_season"].prepare(gappy(200), 24)], 16), q[:1])


def test_guard_raises_on_every_path(preds):
    m = preds["mask"].model
    x = torch.ones(2, 64)
    x[0, 3] = float("nan")
    obs = torch.ones_like(x, dtype=torch.bool)
    with guard(m), pytest.raises(NonFiniteInput):
        m.predict_horizon(x, obs, 32)
    obs[0, 3] = False
    with guard(m):
        m.predict_horizon(x, obs, 32)
    assert "_core" not in vars(m)                              # removed afterwards


def test_guard_fires_through_the_adapter(preds, monkeypatch):
    """A preparation bug that marks NaN observed must raise, on the single and the group path."""
    p = preds["fill_season"]
    orig = type(p.model).predict_horizon

    def poisoned(self, ctx, mask, horizon):
        ctx = ctx.clone()
        ctx[:, -1] = float("nan")
        return orig(self, ctx, mask, horizon)
    monkeypatch.setattr(type(p.model), "predict_horizon", poisoned)
    with pytest.raises(NonFiniteInput):
        p.predict([np.ones(100)], 16)
    monkeypatch.undo()
    calls = []

    def bad_groups(model, groups, H, device, **kw):
        calls.append(1)
        sg = torch.zeros(1, 4, dtype=torch.long)
        x = torch.full((1, 4 * model.patch_len), float("nan"))
        return model._core(x, torch.ones_like(x, dtype=torch.bool), sg, sg, 1)
    monkeypatch.setattr(p.C, "forecast_groups", bad_groups)
    with pytest.raises(NonFiniteInput):
        p.predict([[np.ones(100)]], 16, past_covariates=[[np.ones(100)]], known_covariates=[[]])
    assert calls


def test_cli_gap_fill_has_its_own_results_and_shards(release, tmp_path, tiny_ckpt):
    args = ["score", "--release-root", str(release.parent), "--version", release.name, "--tier", "full", "--workers", "1",
            "--device", "cpu", "--out", str(tmp_path / "res"), "--n-boot", "20", "--model", str(tiny_ckpt),
            "--model-id", "tiny", "--groups", "both"]
    for how in ("fill_season", "fill_level", "mask"):
        assert RN.main(args + ["--gap-fill", how]) == 0
    dirs = {h: tmp_path / "res" / m / release.name / "full_tuning" / "groups_on"
            for h, m in (("fill_season", "tiny"), ("fill_level", "tiny_fill_level"), ("mask", "tiny_mask"))}
    prints = {next((d / "preds" / "on").iterdir()).name for d in dirs.values()}
    assert len(prints) == 3 and all(len(pd.read_csv(d / "tasks.csv")) == 5 for d in dirs.values())


def test_guard_error_names_the_task(release, tmp_path, tiny_ckpt, monkeypatch):
    from tideforge.score.adapters.ft3 import Ft3
    orig = Ft3._univariate

    def poison(self, series, horizon, batch_size):
        if horizon == 24:                                        # only the hourly tasks (b__h)
            with guard(self.model):
                x = torch.full((1, 64), float("nan"))
                self.model.predict_horizon(x, torch.ones_like(x, dtype=torch.bool), 8)
        return orig(self, series, horizon, batch_size)
    monkeypatch.setattr(Ft3, "_univariate", poison)
    with pytest.raises(NonFiniteInput, match="task b__h/short/"):
        RN.main(["score", "--release-root", str(release.parent), "--version", release.name, "--tier", "full", "--workers", "1",
                 "--device", "cpu", "--out", str(tmp_path / "res"), "--model", str(tiny_ckpt), "--groups", "off"])

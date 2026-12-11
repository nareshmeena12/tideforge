"""Gap-loop switches: G6 extra periods and group closure, box_stair, low_noise, GL configs and campaign."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import tideforge.gen as G
from tideforge.campaign import runner
from tideforge.expcfg import load_exp
from tideforge.gen import _hooks, switches
from tideforge.gen.ext import g6_gaps, gl_piecewise as PW

B0 = G.b0()


@pytest.fixture(autouse=True)
def strict():
    _hooks.STRICT = True
    yield
    _hooks.STRICT = False
    G.configure(B0)


def rows(gc, n=512, L=512, seed=0, **kw):
    prof = G.configure(gc)
    torch.manual_seed(seed)
    return G.generate_batch(n, L, "cpu", profile=prof, **kw)


def load_with(sw):
    return replace(B0, switches=sw)


def test_g63_extra_periods_is_opt_in():
    assert "extra_periods" not in dict(dict(load_with({"gaps_periodic": True}).switches)["gaps_periodic"])
    on = load_with({"gaps_periodic": {"extra_periods": (96, 144, 288)}})
    assert dict(dict(on.switches)["gaps_periodic"])["extra_periods"] == (96, 144, 288)
    assert on.config_hash() != load_with({"gaps_periodic": True}).config_hash()


def test_closure_is_the_same_for_all_lanes_of_a_group():
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(200, 4, 1024)
    lgid = torch.tensor([0, 0, 0, 3]).expand(200, 4)
    m = g6_gaps.closure(x, lgid, dict(groups=0.5, periods=(24, 96), d_lo=0.15, d_hi=0.4, tail=128), g)
    assert torch.equal(m[:, 0], m[:, 1]) and torch.equal(m[:, 0], m[:, 2])
    assert not torch.equal(m[:, 0], m[:, 3])
    assert 0.35 < m[:, 0].any(-1).float().mean() < 0.65 and not m[..., -128:].any() and not m[..., 0].any()


def test_off_is_b0_and_on_is_deterministic():
    base = rows(B0)
    assert torch.equal(base, rows(load_with({})))
    a, b = rows(load_with({"box_stair": True})), rows(load_with({"box_stair": True}))
    assert torch.equal(a, b) and a.shape == base.shape and not torch.equal(a, base)
    assert torch.equal(base, rows(B0))                          # installing and removing leaves no trace


@pytest.mark.parametrize("name", [p[0] for p in PW.PARTS])
@pytest.mark.parametrize("L", [96, 2048])
def test_family_rows(name, L):
    x, meta = PW.make(name, 400, L, torch.Generator().manual_seed(1), torch.device("cpu"))
    y, _ = PW.make(name, 400, L, torch.Generator().manual_seed(1), torch.device("cpu"))
    assert torch.equal(x, y) and x.shape == (400, L) and torch.isfinite(x).all()
    assert (x.amax(1) > x.amin(1)).all()                        # never constant (_finalize would add noise)
    exact = np.array([k == "none" for k in meta["noise"]])
    ramp = np.array(["ramps" in s for s in meta["sub"]])
    d = x[torch.from_numpy(exact & ~ramp)].diff(dim=1)
    assert (d == 0).float().mean() > 0.7                        # holds stay exactly constant
    share = {k: meta["noise"].count(k) / 400 for k in PW.NOISE}
    if name == "stair_count":
        assert share["gauss"] == 0 and 0.85 < share["none"] < 0.95
        assert torch.equal(x, x.round()) and x.min() >= 0
    else:
        assert 0.62 < share["none"] < 0.78 and 0.14 < share["gauss"] < 0.26 and 0.06 < share["blips"] < 0.14
    if name == "box":
        assert x[torch.from_numpy(exact)].min() >= 0


def test_low_noise_changes_only_its_rows():
    """At the layer itself: whole batches cannot be compared on CPU (the support layer's poisson draws depend on the values)."""
    G.configure(load_with({"low_noise": {"share": 0.5}}))
    x = torch.randn(2000, 128, generator=torch.Generator().manual_seed(0)).cumsum(1)
    is_count = torch.zeros(2000, dtype=torch.bool)
    torch.manual_seed(1)
    ref, st = G.layers._L_noise(x, is_count, "cpu"), torch.get_rng_state()
    _hooks.tick("batch")
    torch.manual_seed(1)
    out = _hooks.layer("noise", G.layers._L_noise)(x, is_count, "cpu")
    assert torch.equal(st, torch.get_rng_state())                      # no global draw of its own
    same = (out == ref).all(1)
    none = (out == x).all(1)
    scaled = ~same & ~none
    assert 0.45 < same.float().mean() < 0.55 and 0.2 < none.float().mean() < 0.3
    torch.testing.assert_close(out[scaled] - x[scaled], (ref[scaled] - x[scaled]) * 0.1, atol=1e-3, rtol=1e-3)


def test_points_per_run_are_identical():
    """box_stair is in add mode: it takes rows from the other families, it adds no rows or points (owner 2026-12-11)."""
    import tidemark.real.ft3_core as C
    from tideforge.train import recipe as RC
    from tideforge.train.batcher import PackedBatcher
    cfg = dict(C.CONFIG, **json.loads((Path(__file__).resolve().parents[1] / "configs" / "ft3_main_cfg.json").read_text()))
    cfg.update(pack_rows=16, max_ctx=512, len_bucket_edges=[32, 128, 512], long_min_ctx=256, gen_pool_points=2e5,
               gen_pool_max_rows=512, max_segs_per_row=8)
    got = {}
    for exp in ("E0.7", "GL.1", "GL.2", "GL.3"):
        prof = G.configure(load_exp(exp).gen)
        assert sum(n for _, n in G.batch._allocate(4096, G.profiles.GEN_PROFILES[prof]["weights"])) == 4096
        b = PackedBatcher(cfg, torch.device("cpu"), prof, seed=3, deterministic_gen=False)
        got[exp] = [(x["points"], x["n_series"]) for x in (b.next_batch() for _ in range(5))]
    assert got["E0.7"] == got["GL.1"] == got["GL.2"] == got["GL.3"]
    assert len({RC.load(e).sections["optim"]["target_points"] for e in got}) == 1


def test_campaign_expands():
    runs = runner.expand(runner.load_campaign("gap_loop_v1"))
    assert [r.exp for r in runs] == ["GL.1", "GL.2", "GL.3"] and len({r.key for r in runs}) == 3

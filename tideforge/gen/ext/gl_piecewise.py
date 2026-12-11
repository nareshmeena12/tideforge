"""GL (gap loop, owner 2026-12-11): piecewise-constant families for tfbench clusters 0 and 12. One switch, box_stair, adds
three families at a total share of the rows (add mode: the others renormalise, so the number of rows and training points of a
run does not change). All are passthrough: no seasonality, trend, calendar, break, noise or corruption layer; the shared scale
step still applies (offset only where the family may be negative; counts keep their native integers).

  box          (50% of the share, >= 0)  rectangular pulses on a baseline
                 periodic (half):  period from a bank or log-uniform 8..1000 (at most a third of the row), duty 0.05..0.95,
                                   start jitter up to 0.1 P (50%), on-only-weekdays mask for day-like periods (30% of those)
                 aperiodic:        Poisson starts (mean gap log-uniform 20..2000), widths log-uniform 1..2000
                 1 level or 2-4 levels; instant edges, 20% with linear ramps of 1-5 steps
  staircase    (1/3)                     monotone (fixed or quantised steps, 25% falling) or random walk (quantised +-,
                                         half of them reflected between bounds)
  stair_count  (1/6, integer)            levels 0..cap (cap 5..30), jumps of +-1 / +-2, reflected
25% of all rows are clipped at a ceiling and / or floor. Holds are log-uniform 5..4000 steps. Every row changes at least once
(_finalize would add noise to a constant row).

Noise per row: 70% none, 20% Gaussian (0.1-1% of the row's range), 10% none plus rare single points (1-3 per 1000 steps).
stair_count has no Gaussian share (it would not be a count): 90% none, 10% blips. The group pass may still mix a row with
other lanes afterwards, as for every family.
"""
from __future__ import annotations

import math

import torch

from tideforge.gen import profiles as _profiles
from tideforge.gen.ext import _family
from tideforge.gen.ext._rand import bern, randint, u
from tideforge.gen.switches import Switch, register

HOLD = (5, 4000)
BANK = (12, 24, 48, 96, 144, 168, 288, 336, 720)
DAYS = (24, 48, 96, 144, 288)
PARTS = (("box", 0.5, False, True), ("staircase", 1 / 3, False, False), ("stair_count", 1 / 6, True, True))
NOISE = ("none", "gauss", "blips")


def _logu(g, shape, lo, hi, dev):
    return torch.exp(u(g, shape, math.log(lo), math.log(hi), dev))


def _t(L, n, dev):
    return torch.arange(L, device=dev, dtype=torch.float32).expand(n, L)


def holds(n: int, L: int, g, dev) -> tuple[torch.Tensor, int]:
    """(segment index (n, L), number of segments K) for hold lengths log-uniform HOLD, the first hold entered at random."""
    K = L // HOLD[0] + 2
    ln = _logu(g, (n, K), HOLD[0], HOLD[1] + 1, dev).floor()
    off = torch.floor(torch.rand((n, 1), generator=g, device=dev) * ln[:, :1])
    return torch.searchsorted(ln.cumsum(1).contiguous(), (_t(L, n, dev) + off).contiguous(), right=True).clamp(max=K - 1), K


def _fold(x, lo, hi):
    """Reflect x into [lo, hi]; integer multiples stay integer multiples."""
    w = (hi - lo).clamp(min=1e-6)
    return lo + w - (torch.remainder(x - lo, 2 * w) - w).abs()


def _force_change(x, step, g):
    """Rows that came out constant get one step at a random place."""
    n, L = x.shape
    flat = (x.amax(1) - x.amin(1)) == 0
    a = randint(g, L // 4, max(L // 4, 3 * L // 4), (n, 1), x.device)
    after = _t(L, n, x.device) >= a
    return x + torch.where(flat.unsqueeze(1) & after, step, torch.zeros_like(x))


def staircase(n, L, g, dev):
    seg, K = holds(n, L, g, dev)
    unit = u(g, (n, 1), 0.5, 2.0, dev)
    mono = bern(g, (n, 1), 0.5, dev)
    fixed = bern(g, (n, 1), 0.5, dev)
    size = torch.where(fixed, torch.ones(n, K, device=dev), randint(g, 1, 3, (n, K), dev).float())
    fall = bern(g, (n, 1), 0.25, dev)
    sign_m = torch.where(fall, -1.0, 1.0).expand(n, K)
    sign_w = torch.where(bern(g, (n, K), 0.5, dev), 1.0, -1.0)
    lv = (torch.where(mono, sign_m, sign_w) * size).cumsum(1)
    bounded = bern(g, (n, 1), 0.5, dev) & ~mono
    B = randint(g, 3, 10, (n, 1), dev).float()
    lv = torch.where(bounded, _fold(lv, -B, B), lv)
    x = _force_change(lv.gather(1, seg) * unit, unit, g)
    sub = ["monotone" if m else "walk" for m in mono[:, 0].tolist()]
    return x, sub


def stair_count(n, L, g, dev):
    seg, K = holds(n, L, g, dev)
    cap = randint(g, 5, 30, (n, 1), dev).float()
    size = torch.where(bern(g, (n, K), 0.3, dev), 2.0, 1.0)
    sign = torch.where(bern(g, (n, K), 0.5, dev), 1.0, -1.0)
    start = torch.floor(torch.rand((n, 1), generator=g, device=dev) * (cap + 1))
    lv = _fold(start + (sign * size).cumsum(1), torch.zeros_like(cap), cap).round()
    x = lv.gather(1, seg)
    x = _force_change(x, torch.where(x[:, :1] < cap, 1.0, -1.0), g)
    return x, ["count"] * n


def box(n, L, g, dev):
    t = _t(L, n, dev)
    periodic = bern(g, (n, 1), 0.5, dev)
    n_lv = torch.where(bern(g, (n, 1), 0.5, dev), 1, randint(g, 2, 4, (n, 1), dev))
    amps = u(g, (n, 4), 0.5, 3.0, dev)
    # periodic
    bank = torch.tensor(BANK, device=dev, dtype=torch.float32)[randint(g, 0, len(BANK) - 1, (n, 1), dev)]
    P = torch.where(bern(g, (n, 1), 0.5, dev), bank, _logu(g, (n, 1), 8, 1000, dev).round())
    P = torch.minimum(P, torch.full_like(P, float(max(8, L // 3))))
    duty = u(g, (n, 1), 0.05, 0.95, dev)
    tp = t + torch.floor(torch.rand((n, 1), generator=g, device=dev) * P)
    cyc = torch.div(tp, P, rounding_mode="floor").long()
    nc = int(cyc.max()) + 1
    J = u(g, (n, 1), 0.0, 0.1, dev) * P * bern(g, (n, 1), 0.5, dev)
    jit = torch.round((torch.rand((n, nc), generator=g, device=dev) * 2 - 1) * J)
    pos = torch.remainder(tp, P) - jit.gather(1, cyc)
    on_p = (pos >= 0) & (pos < torch.round(duty * P).clamp(min=1))
    day = torch.zeros_like(periodic)
    for d in DAYS:
        day |= P == d
    weekly = day & bern(g, (n, 1), 0.3, dev)
    on_p &= ~weekly | (torch.remainder(cyc, 7) < 5)
    pick_p = (torch.rand((n, nc), generator=g, device=dev) * n_lv).long().gather(1, cyc)
    # aperiodic
    gap = torch.minimum(_logu(g, (n, 1), 20, 2000, dev), torch.full((n, 1), float(max(20, L // 2)), device=dev))
    K = int((3 * L / gap.min()).item()) + 4
    steps = -torch.log(torch.rand((n, K), generator=g, device=dev).clamp(min=1e-9)) * gap
    starts = torch.floor(steps.cumsum(1) - gap)
    width = _logu(g, (n, K), 1, 2001, dev).floor()
    k = torch.searchsorted(starts.contiguous(), t.contiguous(), right=True) - 1
    kc = k.clamp(min=0)
    on_a = (k >= 0) & (t < starts.gather(1, kc) + width.gather(1, kc))
    pick_a = (torch.rand((n, K), generator=g, device=dev) * n_lv).long().gather(1, kc)

    on = torch.where(periodic, on_p, on_a)
    level = amps.gather(1, torch.where(periodic, pick_p, pick_a))
    base = torch.where(bern(g, (n, 1), 0.5, dev), 0.0, 1.0) * u(g, (n, 1), 0.0, 2.0, dev)
    x = base + torch.where(on, level, torch.zeros_like(level))
    x = _force_change(x, amps[:, :1], g)
    # linear ramps: the mean of r + 1 shifted copies (a hold stays exactly constant)
    r = torch.where(bern(g, (n, 1), 0.2, dev), randint(g, 1, 5, (n, 1), dev), 0)
    acc = x.clone()
    for j in range(1, 6):
        prev = torch.cat([x[:, :1].expand(n, min(j, L)), x[:, :-j]], 1)[:, :L]
        acc += torch.where(r >= j, prev, torch.zeros_like(prev))
    x = acc / (r + 1)
    sub = [("periodic weekdays" if w else "periodic") if p else "aperiodic"
           for p, w in zip(periodic[:, 0].tolist(), weekly[:, 0].tolist())]
    return x, [s + (" ramps" if rr else "") for s, rr in zip(sub, r[:, 0].tolist())]


def clip(x, g, p: float, integer: bool):
    n = x.shape[0]
    dev = x.device
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    ceil = lo + u(g, (n, 1), 0.6, 0.95, dev) * (hi - lo)
    floor = lo + u(g, (n, 1), 0.05, 0.4, dev) * (hi - lo)
    if integer:
        ceil, floor = ceil.round(), floor.round()
    which = randint(g, 0, 2, (n, 1), dev)                  # 0 ceiling, 1 floor, 2 both
    on = bern(g, (n, 1), p, dev) & (ceil > floor)
    y = torch.where(on & (which != 1), torch.minimum(x, ceil), x)
    y = torch.where(on & (which != 0), torch.maximum(y, floor), y)
    return y, on[:, 0].tolist()


def noise(x, g, integer: bool):
    """-> (x with the row's noise, kind per row as an index into NOISE)."""
    n, L = x.shape
    dev = x.device
    rng = x.amax(1, keepdim=True) - x.amin(1, keepdim=True)
    r = torch.rand((n, 1), generator=g, device=dev)
    kind = torch.where(r < 0.7, 0, torch.where(r < 0.9, 1, 2))
    if integer:
        kind = torch.where(kind == 1, 0, kind)
    gauss = torch.randn((n, L), generator=g, device=dev) * u(g, (n, 1), 0.001, 0.01, dev) * rng
    rate = u(g, (n, 1), 1e-3, 3e-3, dev)
    at = torch.rand((n, L), generator=g, device=dev) < rate
    spike = u(g, (n, L), 0.1, 1.0, dev) * rng * torch.where(bern(g, (n, L), 0.5, dev), 1.0, -1.0)
    if integer:
        spike = torch.where(spike > 0, spike.ceil(), spike.floor())
        spike = torch.maximum(spike, -x)                    # a count stays >= 0
    y = torch.where(kind == 1, x + gauss, x)
    y = torch.where((kind == 2) & at, x + spike, y)
    return y, kind[:, 0]


MAKERS = {"box": box, "staircase": staircase, "stair_count": stair_count}


def make(name: str, n: int, L: int, g, dev) -> tuple[torch.Tensor, dict]:
    """One family's rows before the scale step, with per-row labels (for plots and reports)."""
    integer = name == "stair_count"
    x, sub = MAKERS[name](n, L, g, dev)
    x, clipped = clip(x, g, 0.25, integer)
    clean = x
    x, kind = noise(x, g, integer)
    return x.float(), dict(sub=sub, clipped=clipped, noise=[NOISE[k] for k in kind.tolist()], clean=clean)


def _fn(name):
    def fn(n, L, device):
        g = _family.own_generator(device)
        return make(name, n, L, g, torch.device(device))[0]
    fn.__qualname__ = f"gl_{name}"
    return fn


FNS = {name: _fn(name) for name, *_ in PARTS}


def _install(p, inst):
    share = float(p["share"])
    if not 0.0 < share < 1.0:
        raise ValueError("box_stair: share must be in (0, 1)")
    total = 0.0
    if inst.profile is not None:                              # computed once: the three parts must not compound
        total = share * sum(v for v in _profiles.GEN_PROFILES[inst.profile]["weights"].values() if v > 0) / (1.0 - share)
    for name, frac, is_count, nonneg in PARTS:
        inst.add_family(name, FNS[name], weight=(total or share) * frac, is_count=is_count, is_nonneg=nonneg, allow_add=False,
                        passthrough=True, mode="add")


register(Switch("box_stair", "GL.1", "piecewise-constant families (pulses, staircases, integer counts) at a share of rows",
                _install, dict(share=0.04)))

"""What the scorer does with missing history values (--gap-fill, owner 2026-12-11).

  fill_season   score_twins.fill_season (default, unchanged): one season back, else the last value. It fills in time order from
                the already filled array, so a gap that recurs at one phase repeats the value of its first occurrence.
  fill_level    same phase from the most recent season where it was OBSERVED, shifted by the change in level since then; the
                last value when no season has that phase observed (and for S <= 1)
  fill_last     the last observed value
  mask          no filling: the NaN reach the model as value 0 / mask 0 (predictors with a mask path only)

Level change of fill_level for a gap at t with donor d = t - kS: the mean of x[t+j] - x[d+j] over the offsets j of one season
centred on the gap, j in [-S//2, S - S//2), where BOTH are observed (only phases seen in both seasons, so the daily shape does
not enter). The season is the one around the gap, not the context's last one: with a trend, one shift for the whole context
could not follow it. No common offset: shift 0.

All variants drop leading NaN and return float32, as fill_season does, so a series without gaps is the same in every variant.
"""
from __future__ import annotations

import numpy as np

HOW = ("fill_season", "fill_level", "fill_last", "mask")
OBSERVED, FALLBACK = 0, -1


def _trim(y):
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y)
    if not ok.any():
        return y, ok
    s = int(np.argmax(ok))
    return y[s:], ok[s:]


def _last_value(y, ok):
    return y[np.maximum.accumulate(np.where(ok, np.arange(len(y)), 0))]


def donor_lags(ok: np.ndarray, S: int) -> np.ndarray:
    """Per point of a trimmed series: 0 observed, k >= 1 the same phase was last observed k seasons back, -1 never before."""
    L = len(ok)
    lag = np.where(ok, OBSERVED, FALLBACK)
    if S <= 1 or L <= S:
        return lag
    idx = np.full((-(-L // S)) * S, -1, np.int64)
    idx[:L] = np.where(ok, np.arange(L), -1)
    seen = np.maximum.accumulate(idx.reshape(-1, S), axis=0).reshape(-1)[:L]      # last observed same phase, up to t
    miss = ~ok & (seen >= 0)
    lag[miss] = (np.arange(L)[miss] - seen[miss]) // S
    return lag


def fill_level(y, S: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (filled float32, lag per point as donor_lags)."""
    y, ok = _trim(y)
    if ok.all() or not ok.any():
        return y.astype(np.float32), np.zeros(len(y), np.int64)
    S = int(S)
    lag = donor_lags(ok, S)
    out = np.where(ok, y, _last_value(y, ok))
    L = len(y)
    for k in np.unique(lag[lag > 0]):
        d = int(k) * S
        diff = y[d:] - y[:-d]                                       # x[u] - x[u - kS], index u - d
        both = np.isfinite(diff)
        cs = np.concatenate([[0.0], np.cumsum(np.where(both, diff, 0.0))])
        cn = np.concatenate([[0], np.cumsum(both)])
        t = np.flatnonzero(lag == k)
        lo = np.clip(t - S // 2 - d, 0, L - d)
        hi = np.clip(t - S // 2 + S - d, 0, L - d)
        n = cn[hi] - cn[lo]
        shift = np.divide(cs[hi] - cs[lo], n, out=np.zeros(len(t)), where=n > 0)
        out[t] = y[t - d] + shift
    return out.astype(np.float32), lag


def fill_last(y) -> np.ndarray:
    y, ok = _trim(y)
    if ok.all() or not ok.any():
        return y.astype(np.float32)
    return _last_value(y, ok).astype(np.float32)


def keep_gaps(y) -> np.ndarray:
    """mask: leading NaN dropped, interior NaN kept."""
    return _trim(y)[0].astype(np.float32)


def fill(y, S: int, how: str) -> np.ndarray:
    if how == "fill_season":
        from tideforge.eval import thirdparty
        return thirdparty.score_twins().fill_season(y, S)
    if how == "fill_level":
        return fill_level(y, S)[0]
    if how == "fill_last":
        return fill_last(y)
    if how == "mask":
        return keep_gaps(y)
    raise ValueError(f"gap fill {how!r}: one of {HOW}")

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
could not follow it. A window that would run past either end of the context is slid inside it. Only the context is ever
read: the function is given nothing else. When the window has no common phase (typically a gap that runs to the end of the
context), the LAST OBSERVED season before the gap is compared with the same phases in the season holding the donor; if the
donor is in that season already, the shift is 0.

All variants drop leading NaN and return float32, as fill_season does, so a series without gaps is the same in every variant.
"""
from __future__ import annotations

import numpy as np

HOW = ("fill_season", "fill_level", "fill_last", "mask")
OBSERVED, FALLBACK = 0, -1
LEVEL_VERSION = 2        # in the prediction fingerprint: 1 (15b6418) filled a gap at the context's end with the stale donor
# how a fill_level point got its value (fill_level_info)
CENTRED, SLID, LAST_SEASON, NO_CHANGE = 1, 2, 3, 4          # and FALLBACK (no donor season: the last value)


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


def _season_means(y, lag: int, lo, hi):
    """Mean of x[u + lag] - x[u] over u in [lo, hi) (arrays) where both are observed, and the number of such u."""
    diff = y[lag:] - y[:-lag]
    both = np.isfinite(diff)
    cs = np.concatenate([[0.0], np.cumsum(np.where(both, diff, 0.0))])
    cn = np.concatenate([[0], np.cumsum(both)])
    lo = np.clip(lo, 0, len(diff))
    hi = np.clip(hi, 0, len(diff))
    n = cn[hi] - cn[lo]
    return np.divide(cs[hi] - cs[lo], n, out=np.zeros(len(lo)), where=n > 0), n


def fill_level_info(y, S: int) -> dict:
    """fill_level with, per point of the trimmed series: lag (donor_lags), how (CENTRED, SLID, LAST_SEASON, NO_CHANGE,
    FALLBACK; 0 observed) and cut_end (the centred window would run past the context's last point)."""
    y, ok = _trim(y)
    L = len(y)
    how = np.zeros(L, np.int64)
    cut_end = np.zeros(L, bool)
    if ok.all() or not ok.any():
        return dict(filled=y.astype(np.float32), lag=np.zeros(L, np.int64), how=how, cut_end=cut_end)
    S = int(S)
    lag = donor_lags(ok, S)
    out = np.where(ok, y, _last_value(y, ok))
    how[lag == FALLBACK] = FALLBACK
    seen = np.maximum.accumulate(np.where(ok, np.arange(L), 0))              # last observed point up to t
    for k in np.unique(lag[lag > 0]):
        d = int(k) * S
        t = np.flatnonzero(lag == k)
        want = t - S // 2 - d                                                 # window start, in donor positions
        lo = np.clip(want, 0, max(0, L - d - S))
        shift, n = _season_means(y, d, lo, lo + S)
        kind = np.where(lo == want, CENTRED, SLID)
        cut_end[t] = t - S // 2 + S > L
        donor, end = t - d, seen[t] + 1
        m = -((-(end - S - donor)) // S)                                      # whole seasons from donor to that season
        retry = np.flatnonzero((n == 0) & (m > 0))
        for mm in np.unique(m[retry]):
            sel = retry[m[retry] == mm]
            hi = end[sel] - mm * S
            s2, n2 = _season_means(y, int(mm) * S, hi - S, hi)
            shift[sel], n[sel] = s2, n2
            kind[sel] = LAST_SEASON
        kind[n == 0] = NO_CHANGE
        how[t] = kind
        out[t] = y[donor] + shift
    return dict(filled=out.astype(np.float32), lag=lag, how=how, cut_end=cut_end)


def fill_level(y, S: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (filled float32, lag per point as donor_lags)."""
    r = fill_level_info(y, S)
    return r["filled"], r["lag"]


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

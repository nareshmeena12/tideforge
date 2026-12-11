"""No non-finite value marked observed may reach a model (owner 2026-12-11). One such point makes every forecast of its
series NaN, and of its whole group through group attention. Checked at the model boundary, so it covers the single-series,
group, covariate and rollout paths whatever prepared the inputs:

  causal decoder     model._core(x, obs, ...)       (forward / predict_horizon and forecast_groups both end here)
  pooled model       model.forward(ctx, ..., mask)

predict.run turns NonFiniteInput into an error naming the task.
"""
from __future__ import annotations

from contextlib import contextmanager


class NonFiniteInput(RuntimeError):
    pass


def check(x, obs) -> None:
    import torch
    bad = ~torch.isfinite(x)
    if obs is not None:
        bad = bad & obs
    if bool(bad.any()):
        raise NonFiniteInput(f"{int(bad.sum())} non-finite input values are marked observed")


@contextmanager
def guard(model):
    """Wrap the model's entry point for the duration of the block."""
    if hasattr(model, "_core"):
        orig = model._core

        def core(x, obs, *a, **k):
            check(x, obs)
            return orig(x, obs, *a, **k)
        had = "_core" in vars(model)
        model._core = core
        try:
            yield
        finally:
            if had:
                model._core = orig
            else:
                del model._core
    elif hasattr(model, "register_forward_pre_hook"):
        def pre(mod, args, kwargs):
            check(args[0], kwargs.get("mask", args[2] if len(args) > 2 else None))
        h = model.register_forward_pre_hook(pre, with_kwargs=True)
        try:
            yield
        finally:
            h.remove()
    else:
        yield

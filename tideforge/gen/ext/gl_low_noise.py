"""GL (gap loop, owner 2026-12-11): switch low_noise. A share of the rows (default 25%) leaves the shared noise layer with
no noise (half of them) or 0.1x the noise it drew (the other half). Nothing else changes: the layer's own draws are still
made (the other rows are bit-identical), and noise that a family builds into its series stays."""
from __future__ import annotations

import torch

from tideforge.gen.switches import Switch, register


def _install(p, inst):
    share, zero, factor = float(p["share"]), float(p["zero_frac"]), float(p["factor"])
    if not (0.0 < share <= 1.0 and 0.0 <= zero <= 1.0 and 0.0 <= factor <= 1.0):
        raise ValueError("low_noise: share in (0, 1], zero_frac and factor in [0, 1]")

    def after(args, kwargs, out, ctx):
        x = args[0]
        r = torch.rand((x.shape[0], 1), generator=ctx.rng(), device=x.device)
        f = torch.where(r < share * zero, 0.0, factor)
        return torch.where(r < share, x + (out - x) * f, out)
    inst.override_layer("noise", after)


register(Switch("low_noise", "GL.2", "a share of rows with no or 0.1x observation noise", _install,
                dict(share=0.25, zero_frac=0.5, factor=0.1)))

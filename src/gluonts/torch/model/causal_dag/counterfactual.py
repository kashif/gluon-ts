# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

from typing import Tuple

import numpy as np
from scipy import special, stats as scipy_stats
import torch
from torch.distributions import (
    Bernoulli,
    Beta,
    Distribution,
    Gamma,
    NegativeBinomial as TorchNegativeBinomial,
    Poisson,
)

from gluonts.torch.distributions import AffineTransformed


def _open_unit(u: torch.Tensor) -> torch.Tensor:
    # Keep all interior probabilities, including rare-event intervals.
    info = torch.finfo(u.dtype)
    return u.clamp(info.tiny, 1.0 - info.eps / 2)


def _unwrap_affine(
    distr: Distribution,
) -> Tuple[Distribution, torch.Tensor | float, torch.Tensor | float]:
    """
    Unwrap ``AffineTransformed(base_dist, loc, scale)`` into
    ``(base_dist, loc, scale)``. Non-affine distributions return
    ``(distr, 0.0, 1.0)``.
    """
    if isinstance(distr, AffineTransformed):
        return distr.base_dist, distr.loc, distr.scale
    return distr, 0.0, 1.0


def _is_discrete(base_dist: Distribution) -> bool:
    return isinstance(base_dist, (Bernoulli, Poisson, TorchNegativeBinomial))


def _bernoulli_zero(dist: Bernoulli, dtype: torch.dtype) -> torch.Tensor:
    # Converting a rounded probability to double cannot recover the tail.
    if dist._param is dist.logits:
        return torch.sigmoid(-dist.logits.to(dtype))
    return 1.0 - dist.probs.to(dtype)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _base_cdf(base_dist: Distribution, value: torch.Tensor) -> torch.Tensor:
    """
    Evaluate CDF of ``base_dist`` at ``value``, falling back to ``scipy.stats``
    for PyTorch distributions whose ``cdf`` is not natively implemented.
    """
    if isinstance(base_dist, Beta):
        res = scipy_stats.beta.cdf(
            _to_numpy(value),
            _to_numpy(base_dist.concentration1),
            _to_numpy(base_dist.concentration0),
        )
        return torch.as_tensor(res, device=value.device, dtype=value.dtype)

    if isinstance(base_dist, Poisson):
        res = scipy_stats.poisson.cdf(
            _to_numpy(value), _to_numpy(base_dist.rate)
        )
        return torch.as_tensor(res, device=value.device, dtype=value.dtype)

    try:
        return base_dist.cdf(value)
    except NotImplementedError as exc:
        raise NotImplementedError(
            f"Counterfactual abduction requires a CDF for {type(base_dist).__name__}"
        ) from exc


def _base_icdf(base_dist: Distribution, u: torch.Tensor) -> torch.Tensor:
    """
    Evaluate inverse CDF (quantile function) of ``base_dist`` at ``u in (0, 1)``,
    falling back to ``scipy.stats`` for PyTorch distributions whose ``icdf``
    is not natively implemented.
    """
    u_safe = _open_unit(u)
    # These inverse CDFs form 2*u-1, which can round to -1.
    if isinstance(
        base_dist, (torch.distributions.Normal, torch.distributions.Laplace)
    ):
        u_safe = u_safe.clamp_min(torch.finfo(u.dtype).eps / 2)

    if isinstance(base_dist, torch.distributions.StudentT):
        # _open_unit maps underflow to tiny. Only for that sentinel use
        # the reflection of the largest representable probability below 1.
        info = torch.finfo(u.dtype)
        prob = _to_numpy(u_safe)
        prob = np.where(prob == info.tiny, info.eps / 2, prob)
        df, prob = np.broadcast_arrays(_to_numpy(base_dist.df), prob)
        # stdtrit can overflow or lose accuracy deep in the lower tail.
        # Invert 2u = I_z(df/2, 1/2), where z = df / (df + q**2).
        tail = prob < np.finfo(float).eps / 2
        q = np.empty(prob.shape, dtype=float)
        special.stdtrit(df, prob, out=q, where=~tail)
        if tail.any():
            nu = df[tail].astype(float)
            z = special.betaincinv(nu / 2, 0.5, 2 * prob[tail].astype(float))
            q[tail] = -np.sqrt(nu * (1 - z) / z)
        quantile = torch.as_tensor(q, device=u.device, dtype=u.dtype)
        return base_dist.loc + base_dist.scale * quantile

    if isinstance(base_dist, Gamma):
        res = scipy_stats.gamma.ppf(
            _to_numpy(u_safe),
            a=_to_numpy(base_dist.concentration),
            scale=1.0 / _to_numpy(base_dist.rate),
        )
        return torch.as_tensor(res, device=u.device, dtype=u.dtype)

    if isinstance(base_dist, Beta):
        res = scipy_stats.beta.ppf(
            _to_numpy(u_safe),
            _to_numpy(base_dist.concentration1),
            _to_numpy(base_dist.concentration0),
        )
        return torch.as_tensor(res, device=u.device, dtype=u.dtype)

    if isinstance(base_dist, Poisson):
        res = scipy_stats.poisson.ppf(
            _to_numpy(u_safe), _to_numpy(base_dist.rate)
        )
        return torch.as_tensor(res, device=u.device, dtype=u.dtype)

    if isinstance(base_dist, Bernoulli):
        p0 = _bernoulli_zero(base_dist, u.dtype)
        return (u_safe > p0).to(dtype=u.dtype)

    try:
        return base_dist.icdf(u_safe)
    except NotImplementedError as exc:
        raise NotImplementedError(
            f"Quantile sampling requires an inverse CDF for {type(base_dist).__name__}"
        ) from exc


def abduct_noise(
    distr: Distribution,
    observed_value: torch.Tensor,
    observed_mask: torch.Tensor,
    num_samples: int = 1,
) -> torch.Tensor:
    """
    Abduction step of Pearl's counterfactual algorithm (Level 3).

    Given a factual conditional distribution ``distr`` and realized factual
    values ``observed_value`` (shape ``(B, H)``) with binary observation mask
    ``observed_mask`` (shape ``(B, H)``), returns exogenous uniform noise
    ``u`` in ``(0, 1)`` of shape ``(B * num_samples, H)`` such that passing
    ``u`` back through ``predict_from_noise(distr, u)`` recovers the factual
    observation (counterfactual consistency).

    * **Continuous distributions**: deterministic Probability Integral
      Transform :math:`u = F(x_{\\text{obs}})`, repeated ``num_samples`` times.
    * **Discrete distributions** (``Bernoulli``, ``Poisson``,
      ``NegativeBinomial``): exact posterior sampling
      :math:`u \\sim \\mathrm{Uniform}(F(x_{\\text{obs}} - 1), F(x_{\\text{obs}}))`
      independently for each of the ``num_samples`` trajectories.
    * **Unobserved entries** (``observed_mask == 0``): fresh
      :math:`u \\sim \\mathrm{Uniform}(0, 1)`.
    """
    base_dist, loc, scale = _unwrap_affine(distr)
    base_val = (observed_value - loc) / scale
    mask_rep = observed_mask.repeat_interleave(num_samples, dim=0)

    if _is_discrete(base_dist):
        # A float32 CDF can round both endpoints to one. Keep count CDFs
        # and posterior quantiles in double precision where supported.
        dtype = (
            torch.float32 if base_val.device.type == "mps" else torch.float64
        )
        if isinstance(base_dist, Bernoulli):
            p0 = _bernoulli_zero(base_dist, dtype)
            low = torch.where(base_val > 0.5, p0, 0.0)
            high = torch.where(base_val > 0.5, 1.0, p0)
        else:
            k = base_val.to(dtype).floor().clamp_min(0)
            high = _base_cdf(base_dist, k)
            low = torch.where(
                k > 0, _base_cdf(base_dist, (k - 1).clamp_min(0)), 0.0
            )
        low = low.repeat_interleave(num_samples, dim=0)
        high = high.repeat_interleave(num_samples, dim=0)
        # The inverse CDF assigns the lower endpoint to the preceding atom.
        draw = torch.lerp(low, high, torch.rand_like(low))
        u_obs = torch.maximum(draw, torch.nextafter(low, high))
    else:
        u_obs = _base_cdf(base_dist, base_val).repeat_interleave(
            num_samples, dim=0
        )

    u_fresh = torch.rand_like(u_obs)
    u_obs = _open_unit(u_obs)
    u_fresh = _open_unit(u_fresh)
    return torch.where(mask_rep > 0.0, u_obs, u_fresh)


def predict_from_noise(
    distr: Distribution,
    u: torch.Tensor,
) -> torch.Tensor:
    """
    Prediction step of Pearl's counterfactual algorithm (Level 3).

    Maps abducted exogenous uniform noise ``u`` in ``(0, 1)`` through the
    counterfactual conditional distribution ``distr`` via its inverse CDF.
    """
    base_dist, loc, scale = _unwrap_affine(distr)
    base_x = _base_icdf(base_dist, u)
    return base_x * scale + loc

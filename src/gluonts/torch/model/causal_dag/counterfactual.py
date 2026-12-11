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
from scipy import stats as scipy_stats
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

_PROB_EPS = 1e-6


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

    return base_dist.cdf(value)


def _base_icdf(base_dist: Distribution, u: torch.Tensor) -> torch.Tensor:
    """
    Evaluate inverse CDF (quantile function) of ``base_dist`` at ``u in (0, 1)``,
    falling back to ``scipy.stats`` for PyTorch distributions whose ``icdf``
    is not natively implemented.
    """
    u_safe = u.clamp(_PROB_EPS, 1.0 - _PROB_EPS)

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
        probs = base_dist.probs
        return (u_safe > (1.0 - probs)).to(dtype=u.dtype)

    return base_dist.icdf(u_safe)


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

    if isinstance(base_dist, Bernoulli):
        probs = base_dist.probs
        p0 = 1.0 - probs
        is_one = base_val > 0.5
        low = torch.where(is_one, p0, torch.zeros_like(p0))
        high = torch.where(is_one, torch.ones_like(p0), p0)
        low_rep = low.repeat_interleave(num_samples, dim=0)
        high_rep = high.repeat_interleave(num_samples, dim=0)
        r = torch.rand_like(low_rep).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
        u_obs = low_rep + r * (high_rep - low_rep)
    elif _is_discrete(base_dist):
        k = base_val.floor().clamp_min(0.0)
        high = _base_cdf(base_dist, k).clamp(0.0, 1.0)
        low = torch.where(
            k >= 1.0,
            _base_cdf(base_dist, (k - 1.0).clamp_min(0.0)).clamp(0.0, 1.0),
            torch.zeros_like(high),
        )
        low_rep = low.repeat_interleave(num_samples, dim=0)
        high_rep = high.repeat_interleave(num_samples, dim=0)
        r = torch.rand_like(low_rep).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
        u_obs = (
            low_rep + r * (high_rep - low_rep).clamp_min(_PROB_EPS)
        ).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
    else:
        u_det = _base_cdf(base_dist, base_val).clamp(
            _PROB_EPS, 1.0 - _PROB_EPS
        )
        u_obs = u_det.repeat_interleave(num_samples, dim=0)

    u_fresh = torch.rand_like(u_obs).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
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

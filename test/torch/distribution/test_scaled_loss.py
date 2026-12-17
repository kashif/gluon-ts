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

import pytest
import torch

from gluonts.torch.distributions import (
    ImplicitQuantileNetworkOutput,
    NormalOutput,
    QuantileOutput,
    StudentTOutput,
)


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize(
    "center,scale",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_quantile_loss_and_gradients_in_model_units(implicit, center, scale):
    loc = torch.tensor([[4.0], [-11.0]]) if center else None
    size = torch.tensor([[0.25], [128.0]]) if scale else None
    z = torch.tensor([[-1.0, 3.0], [-1.0, 3.0]])
    target = z * (size if scale else 1) + (loc if center else 0)
    pred = torch.zeros_like(z, requires_grad=True)
    if implicit:
        output = ImplicitQuantileNetworkOutput()
        args = (pred, torch.full_like(pred, 0.25))
        factor = 1
    else:
        output = QuantileOutput([0.25])
        args = (pred.unsqueeze(-1),)
        factor = 2
    loss = output.loss(target, args, loc=loc, scale=size)
    torch.testing.assert_close(loss, torch.full_like(z, 0.75 * factor))
    loss.sum().backward()
    torch.testing.assert_close(
        pred.grad, torch.tensor([[0.75, -0.25]]).expand_as(z) * factor
    )


@pytest.mark.parametrize("output", [NormalOutput(), StudentTOutput()])
def test_affine_nll_has_same_gradients_as_standardized_nll(output):
    loc = torch.tensor([[1.0], [-7.0]])
    scale = torch.tensor([[0.5], [32.0]])
    z = torch.tensor([[-1.0, 2.0], [0.0, 0.5]])
    args = tuple(
        torch.ones_like(z, requires_grad=True) for _ in output.args_dim
    )
    raw = output.loss(z * scale + loc, args, loc=loc, scale=scale)
    normalized = output.loss(z, args)
    torch.testing.assert_close(raw, normalized + scale.log())
    for actual, expected in zip(
        torch.autograd.grad(raw.sum(), args),
        torch.autograd.grad(normalized.sum(), args),
    ):
        torch.testing.assert_close(actual, expected)

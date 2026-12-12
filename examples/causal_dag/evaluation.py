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

"""Shared evaluation for the causal DAG examples."""

import numpy as np
import pandas as pd
import torch

from gluonts.ev.metrics import MAE, MASE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.torch.model.causal_dag import do


def evaluate_observations(predictor, test_data, dag):
    forecasts = list(predictor.predict(test_data.input))
    metrics = [
        MAE(),
        MASE(),
        MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.5, 0.9]),
    ]
    overall, nodes = [
        evaluate_forecasts(
            forecasts, test_data=test_data, metrics=metrics, axis=axis
        )
        for axis in (None, (0, 2))
    ]
    summary = pd.concat([overall, nodes], ignore_index=True)
    summary.index = ["Overall", *dag.node_names]
    print(
        summary.rename(
            columns={"mean_weighted_sum_quantile_loss": "wQL"}
        ).round(4)
    )
    return forecasts


def paired_forecasts(predictor, dag, inputs, high, low, seed=77):
    """Match quantiles across policies, allowing a different policy per item."""
    items = list(inputs)

    def predict(policy):
        if isinstance(policy, dict):
            data = do(items, policy, predictor.prediction_length, dag=dag)
        else:
            if len(policy) != len(items):
                raise ValueError("Expected one intervention per input")
            data = [
                entry
                for item, action in zip(items, policy)
                for entry in do(
                    [item], action, predictor.prediction_length, dag=dag
                )
            ]
        torch.manual_seed(seed)
        return list(predictor.predict(data))

    return predict(high), predict(low)


def report_effect(label, high, low, node):
    """Monte Carlo error for a fixed fitted model and fixed set of windows."""
    if len(high) != len(low) or not high:
        raise ValueError("Expected matching nonempty forecasts")
    differences = []
    for a, b in zip(high, low):
        if (a.item_id, a.start_date, a.samples.shape) != (
            b.item_id,
            b.start_date,
            b.samples.shape,
        ):
            raise ValueError(
                "Forecasts must refer to the same items and windows"
            )
        differences.append(a.samples[..., node] - b.samples[..., node])
    # Average each paired trajectory over time and items before estimating
    # simulation error. Hours in one trajectory are not independent draws.
    draws = np.mean(differences, axis=(0, 2), dtype=np.float64)
    se = draws.std(ddof=1) / np.sqrt(draws.size)
    print(
        f"{label} mean difference {draws.mean():+.4f} (Monte Carlo SE {se:.4f})"
    )

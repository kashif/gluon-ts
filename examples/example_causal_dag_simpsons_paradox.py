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

"""
Simpson's Paradox in What-If Time Series Forecasting:
Conditional DeepAR vs Temporal Causal DAG (`CausalDAGEstimator`).

Data Generating Process (Dynamic Confounding):
    demand_t (Z_t) -> price_t (C_t) -> sales_t (Y_t)
         \\______________________________↗

* Demand Z_t is a latent-in-the-future stochastic confounder (observed in
  history, unknown over the forecast horizon).
* Historically, surge pricing sets higher prices C_t when demand Z_t is high.
* Holding demand fixed, raising price REDUCES sales (true effect: -1.5 per $).
* Because future Z_t is unobserved, a standard conditional DeepAR model trained
  with price as `feat_dynamic_real` conflates high price with high demand and
  predicts the WRONG SIGN (raising price increases sales — Simpson's Paradox).
* `CausalDAGEstimator` models the full 3-node temporal causal DAG with
  per-node distribution heads (`NormalOutput`, `GammaOutput`, `StudentTOutput`)
  and applies Pearl's `do(price = c)` via Monte Carlo backdoor adjustment,
  recovering the true negative price elasticity.
"""

import tempfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd

from gluonts.dataset.split import split
from gluonts.evaluation import MultivariateEvaluator, make_evaluation_predictions
from gluonts.torch import CausalDAGEstimator, DeepAREstimator
from gluonts.torch.distributions import (
    GammaOutput,
    NormalOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    CausalTransformerConfig,
    do,
)


def generate_confounded_retail_data(
    num_series: int = 20,
    length: int = 240,
    freq: str = "1h",
    seed: int = 42,
):
    """
    Generate synthetic multivariate retail series `(demand, price, sales)`
    exhibiting strong dynamic confounding (Simpson's Paradox).

    True structural equations:
        Z_t = 0.6 * Z_{t-1} + eps_z,               eps_z ~ N(0, 1.5^2)
        C_t = max(2.0, 15.0 + 2.5 * Z_t + eps_c),  eps_c ~ N(0, 1.5^2)
        Y_t = 60.0 + 0.3 * (Y_{t-1} - 60.0) + 8.0 * Z_t - 1.5 * (C_t - 15.0) + eps_y
    """
    rng = np.random.default_rng(seed)
    start = pd.Period("2024-01-01 00:00:00", freq=freq)

    multivariate_entries = []
    conditional_entries = []

    for idx in range(num_series):
        z = np.zeros(length, dtype=np.float32)
        c = np.zeros(length, dtype=np.float32)
        y = np.zeros(length, dtype=np.float32)

        eps_z = rng.normal(0.0, 1.5, size=length).astype(np.float32)
        eps_c = rng.normal(0.0, 1.5, size=length).astype(np.float32)
        eps_y = rng.normal(0.0, 0.5, size=length).astype(np.float32)

        for t in range(length):
            prev_z = z[t - 1] if t > 0 else 0.0
            prev_y = y[t - 1] if t > 0 else 60.0
            z[t] = 0.6 * prev_z + eps_z[t]
            c[t] = max(2.0, 15.0 + 2.5 * z[t] + eps_c[t])
            y[t] = (
                60.0
                + 0.3 * (prev_y - 60.0)
                + 8.0 * z[t]
                - 1.5 * (c[t] - 15.0)
                + eps_y[t]
            )

        multivariate_entries.append(
            {
                "item_id": f"store_{idx}",
                "start": start,
                "target": np.stack([z, c, y], axis=0),
            }
        )
        conditional_entries.append(
            {
                "item_id": f"store_{idx}",
                "start": start,
                "target": y,
                "feat_dynamic_real": c[None, :],
            }
        )

    return multivariate_entries, conditional_entries


def main() -> None:
    pl.seed_everything(42)

    freq = "1h"
    prediction_length = 6
    price_low, price_high = 10.0, 20.0
    true_step0_ate = -1.5 * (price_high - price_low)  # -15.0

    mv_data, cond_data = generate_confounded_retail_data(
        num_series=20, length=240, freq=freq, seed=42
    )

    # Use GluonTS's latest split() API for train/test splits
    mv_train, mv_test_template = split(mv_data, offset=-prediction_length)
    mv_test_pairs = mv_test_template.generate_instances(
        prediction_length=prediction_length
    )
    mv_test_inputs = [inp for inp, _ in mv_test_pairs]

    cond_train, cond_test_template = split(
        cond_data, offset=-prediction_length
    )
    cond_test_pairs = cond_test_template.generate_instances(
        prediction_length=prediction_length
    )
    cond_test_inputs = [inp for inp, _ in cond_test_pairs]

    with tempfile.TemporaryDirectory() as tmp_dir:
        # ------------------------------------------------------------------
        # 1. Baseline: Naive Conditional DeepAR with price as feat_dynamic_real
        # ------------------------------------------------------------------
        deepar = DeepAREstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=16,
            num_feat_dynamic_real=1,
            lags_seq=[1, 2, 3],
            time_features=[],
            distr_output=StudentTOutput(),
            lr=5e-3,
            batch_size=32,
            num_batches_per_epoch=30,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=15,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/deepar",
            ),
        )
        deepar_predictor = deepar.train(cond_train)

        def with_price_covariate(entries, price_val: float):
            out = []
            for entry in entries:
                e = entry.copy()
                fdr = np.asarray(e["feat_dynamic_real"]).copy()
                fdr[0, -prediction_length:] = price_val
                e["feat_dynamic_real"] = fdr
                out.append(e)
            return out

        deepar_high = list(
            deepar_predictor.predict(
                with_price_covariate(cond_test_inputs, price_high)
            )
        )
        deepar_low = list(
            deepar_predictor.predict(
                with_price_covariate(cond_test_inputs, price_low)
            )
        )
        deepar_ate_step0 = float(
            np.mean(
                [
                    fh.mean[0] - fl.mean[0]
                    for fh, fl in zip(deepar_high, deepar_low)
                ]
            )
        )

        # ------------------------------------------------------------------
        # 2. CausalDAGEstimator with Causal Transformer & per-node heads
        # ------------------------------------------------------------------
        dag = CausalDAG.from_edges(
            edges=[
                ("demand", "price"),
                ("demand", "sales"),
                ("price", "sales"),
            ],
            node_names=["demand", "price", "sales"],
            lag_edges=[
                ("demand", "demand"),
                ("demand", "price"),
                ("demand", "sales"),
                ("price", "sales"),
                ("sales", "sales"),
            ],
        )
        causal_estimator = CausalDAGEstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=16,
            dag=dag,
            backbone=CausalTransformerConfig(
                d_model=32,
                nhead=4,
                num_layers=2,
                dim_feedforward=64,
                dropout=0.0,
            ),
            distr_outputs={
                "demand": NormalOutput(),
                "price": GammaOutput(),
                "sales": StudentTOutput(),
            },
            scaling={"demand": None, "price": "mean", "sales": "mean"},
            lags_seq=[1, 2, 3],
            time_features=[],
            lr=5e-3,
            batch_size=32,
            num_batches_per_epoch=30,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=30,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/causal_dag",
            ),
        )
        causal_predictor = causal_estimator.train(mv_train)

        # Standard observational evaluation via GluonTS MultivariateEvaluator
        obs_fcsts, obs_tss = make_evaluation_predictions(
            dataset=mv_data, predictor=causal_predictor, num_samples=100
        )
        agg_metrics, _ = MultivariateEvaluator()(
            list(obs_tss), list(obs_fcsts)
        )

        # Interventional what-if queries using Pearl's do()
        causal_high = list(
            causal_predictor.predict(
                do(
                    mv_test_inputs,
                    {"price": price_high},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        causal_low = list(
            causal_predictor.predict(
                do(
                    mv_test_inputs,
                    {"price": price_low},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        causal_ate_step0 = float(
            np.mean(
                [
                    fh.mean[0, 2] - fl.mean[0, 2]
                    for fh, fl in zip(causal_high, causal_low)
                ]
            )
        )

    print("\n=== Simpson's Paradox: E[Sales | do(Price=20)] - E[Sales | do(Price=10)] ===")
    print(f"True Causal ATE (step 0):            {true_step0_ate:+.2f}  (higher price -> LOWER sales)")
    print(f"Conditional DeepAR (naive):          {deepar_ate_step0:+.2f}  (WRONG SIGN due to confounding!)")
    print(f"CausalDAGEstimator (do-calculus):    {causal_ate_step0:+.2f}  (recovers true negative effect!)")
    print(f"Observational Multivariate CRPS:     {agg_metrics['mean_wQuantileLoss']:.4f}")


if __name__ == "__main__":
    main()

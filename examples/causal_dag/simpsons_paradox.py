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
  with price as `feat_dynamic_real` can conflate high price with high demand and
  predict the wrong sign (raising price increases sales — Simpson's Paradox).
* `CausalDAGEstimator` models the full 3-node temporal causal DAG with
  per-node distribution heads (`NormalOutput`, `GammaOutput`, `StudentTOutput`)
  and applies Pearl's `do(price = c)` via Monte Carlo backdoor adjustment,
  allowing comparison with the known causal effect.
"""

import argparse
from pathlib import Path
import tempfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd

from evaluation import (
    evaluate_observations,
    paired_forecasts,
    report_effect,
)
from gluonts.dataset.split import split
from gluonts.torch import CausalDAGEstimator, DeepAREstimator
from gluonts.torch.distributions import (
    GammaOutput,
    NormalOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    counterfactual,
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


def true_interventional_ate(
    prediction_length: int,
    price_low: float,
    price_high: float,
    ar_coef: float = 0.3,
    price_effect: float = -1.5,
) -> np.ndarray:
    """
    Exact analytical multi-step ATE:
    E[Y_{T+k} | do(C_{T:T+k}=price_high)] - E[Y_{T+k} | do(C_{T:T+k}=price_low)].
    """
    delta_c = price_high - price_low
    ate = np.zeros(prediction_length, dtype=np.float32)
    running = 0.0
    for k in range(prediction_length):
        running = ar_coef * running + price_effect * delta_c
        ate[k] = running
    return ate


def plot_simpsons_paradox(
    mv_data,
    deepar_high,
    deepar_low,
    causal_high,
    causal_low,
    true_ate: np.ndarray,
    deepar_ate: np.ndarray,
    causal_ate: np.ndarray,
    price_low: float,
    price_high: float,
    output_path: Path,
) -> None:
    from plotting import (
        BLUE,
        GRAY,
        INK,
        ORANGE,
        TEAL,
        heading,
        legend,
        panels,
        save,
    )

    fig, (pooled, strata, store, effect) = panels(
        "Why do higher prices appear to increase sales?",
        f"Simpson’s paradox   /   {len(mv_data)} simulated stores. Strong demand raises both prices and sales.",
        "The conditional forecast treats price as a clue about demand. The intervention sets the price while letting demand evolve.",
    )
    z, price, sales = np.concatenate([e["target"] for e in mv_data], axis=1)
    slope, intercept = np.polyfit(price, sales, 1)
    heading(
        pooled,
        "What does the sales history suggest?",
        f"Across all observations   {slope:+.2f} units per dollar",
    )
    pooled.scatter(
        price, sales, color=BLUE, alpha=0.09, s=8, edgecolors="none"
    )
    x = np.percentile(price, [1, 99])
    pooled.plot(x, intercept + slope * x, lw=2.8, color=INK)
    heading(
        strata,
        "What if demand is similar?",
        "Each line fits a narrow range of demand.",
    )
    for center, color, label in [
        (-2, BLUE, "Low"),
        (0, TEAL, "Middle"),
        (2, ORANGE, "High"),
    ]:
        mask = np.abs(z - center) < 0.35
        x, y = price[mask], sales[mask]
        slope, intercept = np.polyfit(x, y, 1)
        strata.scatter(x, y, s=9, color=color, alpha=0.23, edgecolors="none")
        span = np.percentile(x, [2, 98])
        strata.plot(
            span,
            slope * span + intercept,
            color=color,
            lw=2.8,
            label=f"{label}  {slope:+.2f}",
        )
    strata.set(xlim=pooled.get_xlim(), ylim=pooled.get_ylim())
    legend(strata, columns=3, loc="upper center")
    for ax in (pooled, strata):
        ax.set(xlabel="Price (USD)", ylabel="Units sold")

    hours = np.arange(1, len(true_ate) + 1)
    heading(
        store,
        "How does one store respond?",
        "Predicted sales at the two prices, averaged across hours",
    )
    for label, values, color in [
        (
            "Conditional DeepAR",
            [deepar_low[0].mean.mean(), deepar_high[0].mean.mean()],
            ORANGE,
        ),
        (
            "Causal DAG",
            [
                causal_low[0].mean[:, 2].mean(),
                causal_high[0].mean[:, 2].mean(),
            ],
            BLUE,
        ),
    ]:
        store.plot([0, 1], values, "o-", color=color, lw=2.6)
        store.text(
            1.05, values[1], label, va="center", color=color, weight="bold"
        )
    store.set(
        xticks=[0, 1],
        xticklabels=[f"${price_low:.0f}", f"${price_high:.0f}"],
        xlim=(-0.15, 2.05),
        ylabel="Units per hour",
        xlabel="Price",
    )
    heading(
        effect,
        "Which model gets the direction right?",
        f"All stores   /   Sales at USD {price_high:.0f} minus sales at USD {price_low:.0f}",
    )
    effect.axhline(0, lw=1, color=GRAY)
    for values, label, color, style in [
        (deepar_ate, "DeepAR", ORANGE, "o--"),
        (causal_ate, "Causal DAG", BLUE, "o-"),
        (true_ate, "True effect", INK, "D-"),
    ]:
        effect.plot(
            hours, values, style, label=label, lw=2.3, ms=5, color=color
        )
    effect.set(
        xticks=hours, xlabel="Forecast hour", ylabel="Sales change (units)"
    )
    legend(effect, columns=3, loc="center")
    save(fig, output_path)


def plot_counterfactuals(pairs, forecasts, replay, price, output_path):
    """Compare forecasts with the same realized demand and sales shocks."""
    from plotting import BLUE, GRAY, INK, ORANGE, heading, legend, panels, save

    factual = np.stack([label["target"] for _, label in pairs])
    sales = factual[:, 2]
    truth = sales.copy()
    # Subtract the factual equation from the intervened equation.
    delta = np.zeros(len(pairs))
    for k in range(sales.shape[1]):
        delta = 0.3 * delta - 1.5 * (price - factual[:, 1, k])
        truth[:, k] += delta

    steps = np.arange(1, sales.shape[1] + 1)
    fig, (prior, posterior, store, error) = panels(
        f"What would sales have been at a fixed price of ${price:.0f}?",
        "Simulated retail   /   A forecast uses the past. A counterfactual also uses the outcomes observed during those hours.",
        "Only the simulation reveals the true alternative. The replay uses extra information, so this comparison does not rank forecasting skill.",
    )
    store.plot(steps, sales[0], ":", color=GRAY, lw=2, label="Observed")
    store.plot(
        steps, truth[0], "D-", color=INK, lw=2, ms=4, label="True alternative"
    )
    estimates = [
        np.stack([f.mean[:, 2] for f in results])
        for results in (forecasts, replay)
    ]
    low = min(v.min() for v in [truth, *estimates]) - 3
    high = max(v.max() for v in [truth, *estimates]) + 3
    for ax, estimate, title, label, color in [
        (
            prior,
            estimates[0],
            "What can history alone predict?",
            "Forecast",
            ORANGE,
        ),
        (
            posterior,
            estimates[1],
            "What does seeing the event add?",
            "Replay",
            BLUE,
        ),
    ]:
        mae = np.abs(estimate - truth).mean(axis=0)
        heading(
            ax,
            title,
            f"{label}   /   Mean absolute error   {mae.mean():.2f} units",
        )
        ax.plot(
            [low, high],
            [low, high],
            "--",
            lw=1.4,
            color=GRAY,
            label="Exact match",
        )
        ax.scatter(
            truth, estimate, color=color, alpha=0.70, s=21, edgecolors="none"
        )
        ax.set(
            xlim=(low, high),
            ylim=(low, high),
            xlabel="True alternative sales (units)",
            ylabel="Estimated units",
        )
        legend(ax, loc="upper left")
        store.plot(
            steps, estimate[0], "o--", color=color, lw=2, label=label, ms=4
        )
        error.plot(steps, mae, "o-", color=color, lw=2.4, label=label, ms=5)

    heading(
        store,
        "What happened at one store?",
        "The dotted line shows sales at the original prices.",
    )
    heading(
        error,
        "How does error change over time?",
        f"Mean absolute error across {len(pairs)} stores",
    )
    store.set_ylabel("Units sold")
    error.set(ylabel="Absolute error (units)", ylim=(0, None))
    for ax in (store, error):
        ax.set(xticks=steps, xlabel="Hour of the price change")
        legend(ax)
    save(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simpson's Paradox demo: DeepAR vs CausalDAGEstimator."
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a four-panel matplotlib comparison plot (PNG).",
    )
    parser.add_argument(
        "--counterfactual-plot",
        type=Path,
        help="Compare intervention and counterfactual forecasts with known outcomes.",
    )
    args = parser.parse_args()

    pl.seed_everything(42)

    freq = "1h"
    prediction_length = 6
    price_low, price_high = 10.0, 20.0
    true_ate = true_interventional_ate(
        prediction_length=prediction_length,
        price_low=price_low,
        price_high=price_high,
    )

    mv_data, cond_data = generate_confounded_retail_data(
        num_series=20, length=240, freq=freq, seed=42
    )

    # Use GluonTS's split() API for train/test splits
    mv_train, mv_test_template = split(mv_data, offset=-prediction_length)
    test_data = mv_test_template.generate_instances(
        prediction_length=prediction_length
    )
    mv_test_pairs = list(test_data)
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
        deepar_ate = np.mean(
            [fh.mean - fl.mean for fh, fl in zip(deepar_high, deepar_low)],
            axis=0,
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
            use_inverse_cdf=True,
            freq=freq,
            prediction_length=prediction_length,
            context_length=16,
            dag=dag,
            d_model=32,
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
            dropout=0.0,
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
                max_epochs=150,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/causal_dag",
            ),
        )
        causal_predictor = causal_estimator.train(mv_train)

        evaluate_observations(causal_predictor, test_data, dag)

        # Interventional what-if queries using Pearl's do()
        # Share exogenous quantiles across the two price scenarios.
        causal_high, causal_low = paired_forecasts(
            causal_predictor,
            dag,
            mv_test_inputs,
            {"price": price_high},
            {"price": price_low},
        )
        report_effect("Price on sales", causal_high, causal_low, 2)
        causal_ate = np.mean(
            [
                fh.mean[:, 2] - fl.mean[:, 2]
                for fh, fl in zip(causal_high, causal_low)
            ],
            axis=0,
        )

        if args.counterfactual_plot:
            replay = list(
                causal_predictor.predict(
                    counterfactual(
                        mv_test_pairs,
                        {"price": price_high},
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
            plot_counterfactuals(
                mv_test_pairs,
                causal_high,
                replay,
                price_high,
                args.counterfactual_plot,
            )

    print(
        "\n=== Simpson's Paradox: E[Sales | do(Price=20)] - E[Sales | do(Price=10)] ==="
    )
    print(
        f"Horizon steps:                    {list(range(1, prediction_length + 1))}"
    )
    print(
        f"True Causal ATE:                  {np.round(true_ate.astype(float), 2).tolist()}"
    )
    print(
        f"Conditional DeepAR (naive):       {np.round(deepar_ate.astype(float), 2).tolist()}"
    )
    print(
        f"CausalDAGEstimator (do-calculus): {np.round(causal_ate.astype(float), 2).tolist()}"
    )
    for name, estimate in [("DeepAR", deepar_ate), ("CausalDAG", causal_ate)]:
        matches = np.count_nonzero(np.sign(estimate) == np.sign(true_ate))
        mae = np.mean(np.abs(estimate - true_ate))
        print(
            f"{name} matches the causal sign at {matches}/{len(true_ate)} "
            f"steps, mean absolute error = {mae:.2f} sales units"
        )

    if args.output_plot is not None:
        plot_simpsons_paradox(
            mv_data=mv_data,
            deepar_high=deepar_high,
            deepar_low=deepar_low,
            causal_high=causal_high,
            causal_low=causal_low,
            true_ate=true_ate,
            deepar_ate=deepar_ate,
            causal_ate=causal_ate,
            price_low=price_low,
            price_high=price_high,
            output_path=args.output_plot,
        )
        print(f"Saved plot to {args.output_plot}")


if __name__ == "__main__":
    main()

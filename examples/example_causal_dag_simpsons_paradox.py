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
import torch

from gluonts.dataset.split import split
from gluonts.evaluation import (
    MultivariateEvaluator,
    make_evaluation_predictions,
)
from gluonts.torch import CausalDAGEstimator, DeepAREstimator
from gluonts.torch.distributions import (
    GammaOutput,
    NormalOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    counterfactual,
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
    mv_test_inputs,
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
    """
    Create a 3-panel matplotlib figure illustrating Simpson's Paradox in the
    observational data, single-store what-if forecast trajectories, and
    multi-step Average Treatment Effect (ATE) across the horizon.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # ------------------------------------------------------------------
    # Panel 1: Simpson's Paradox in Observational Data
    # ------------------------------------------------------------------
    ax = axes[0]
    z_all = np.concatenate([e["target"][0] for e in mv_data])
    c_all = np.concatenate([e["target"][1] for e in mv_data])
    y_all = np.concatenate([e["target"][2] for e in mv_data])

    # Subsample for crisp scatter display
    step = max(1, len(z_all) // 1200)
    sc = ax.scatter(
        c_all[::step],
        y_all[::step],
        c=z_all[::step],
        cmap="coolwarm",
        alpha=0.45,
        s=14,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Demand confounder $Z_t$", fontsize=9)

    # Unadjusted OLS fit (positive slope -> Simpson's Paradox!)
    slope_unadj, intercept_unadj = np.polyfit(c_all, y_all, 1)
    x_grid = np.linspace(np.percentile(c_all, 2), np.percentile(c_all, 98), 80)
    ax.plot(
        x_grid,
        slope_unadj * x_grid + intercept_unadj,
        color="#d62728",
        linestyle="--",
        linewidth=2.3,
        label=f"Pooled OLS: {slope_unadj:+.2f} (paradox)",
    )

    # Narrow demand strata (holding Z_t approximately constant -> negative slope!)
    strata_centers = [-2.0, 0.0, 2.0]
    strata_colors = ["#1f77b4", "#2ca02c", "#9467bd"]
    for center, color in zip(strata_centers, strata_colors):
        mask = np.abs(z_all - center) < 0.35
        if mask.sum() > 20:
            s_i, b_i = np.polyfit(c_all[mask], y_all[mask], 1)
            xg = np.linspace(
                np.percentile(c_all[mask], 5),
                np.percentile(c_all[mask], 95),
                40,
            )
            ax.plot(
                xg,
                s_i * xg + b_i,
                color=color,
                linewidth=2.0,
                label=rf"$Z_t \approx {center:+.0f}$: {s_i:+.2f}",
            )

    ax.set_title("1. Observational Data: Simpson's Paradox", fontsize=11)
    ax.set_xlabel("Price ($C_t$)")
    ax.set_ylabel("Sales ($Y_t$)")
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel 2: Single-Store What-If Forecast Trajectories
    # ------------------------------------------------------------------
    ax = axes[1]
    store_idx = 0
    hist_len = 16
    past_sales = mv_test_inputs[store_idx]["target"][2, -hist_len:]
    horizon = len(true_ate)
    t_past = np.arange(-hist_len + 1, 1)
    t_fut = np.arange(1, horizon + 1)

    ax.plot(
        t_past, past_sales, color="#333333", linewidth=1.8, label="Past Sales"
    )
    ax.axvline(0.5, color="#888888", linestyle=":", linewidth=1.2)

    # Conditional DeepAR (naive): high price ABOVE low price!
    da_hi_mean = deepar_high[store_idx].mean
    da_lo_mean = deepar_low[store_idx].mean
    ax.plot(
        t_fut,
        da_hi_mean,
        color="#d62728",
        linestyle="--",
        marker="^",
        markersize=5,
        linewidth=1.8,
        label=f"DeepAR (Price={price_high:.0f})",
    )
    ax.plot(
        t_fut,
        da_lo_mean,
        color="#ff9896",
        linestyle="--",
        marker="v",
        markersize=5,
        linewidth=1.8,
        label=f"DeepAR (Price={price_low:.0f})",
    )

    # CausalDAG (do-calculus): high price BELOW low price!
    cd_hi_mean = causal_high[store_idx].mean[:, 2]
    cd_lo_mean = causal_low[store_idx].mean[:, 2]
    ax.plot(
        t_fut,
        cd_hi_mean,
        color="#1f77b4",
        marker="o",
        markersize=5,
        linewidth=2.1,
        label=f"CausalDAG do(Price={price_high:.0f})",
    )
    ax.plot(
        t_fut,
        cd_lo_mean,
        color="#2ca02c",
        marker="s",
        markersize=5,
        linewidth=2.1,
        label=f"CausalDAG do(Price={price_low:.0f})",
    )

    ax.set_title("2. What-If Forecasts (Store 0)", fontsize=11)
    ax.set_xlabel("Relative Time Step")
    ax.set_ylabel("Predicted Sales ($Y_t$)")
    ax.legend(fontsize=7.8, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel 3: Multi-Step Average Treatment Effect Across Horizon
    # ------------------------------------------------------------------
    ax = axes[2]
    steps = np.arange(1, horizon + 1)
    ax.axhline(0.0, color="#444444", linewidth=1.1, linestyle="-")

    ax.plot(
        steps,
        true_ate,
        color="#111111",
        linewidth=2.5,
        marker="D",
        markersize=6,
        label="True Causal ATE",
    )
    ax.plot(
        steps,
        causal_ate,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=6,
        label="CausalDAGEstimator (do)",
    )
    ax.plot(
        steps,
        deepar_ate,
        color="#d62728",
        linewidth=2.2,
        linestyle="--",
        marker="x",
        markersize=7,
        label="Conditional DeepAR (naive)",
    )

    ax.fill_between(
        steps,
        0.0,
        deepar_ate,
        color="#d62728",
        alpha=0.10,
    )
    ax.fill_between(
        steps,
        0.0,
        causal_ate,
        color="#1f77b4",
        alpha=0.10,
    )

    ax.set_title(
        f"3. Multi-Step ATE: do(Price={price_high:.0f}) - do(Price={price_low:.0f})",
        fontsize=11,
    )
    ax.set_xlabel("Forecast Horizon Step $k$")
    ax.set_ylabel("Sales Change ($\\Delta Y_{T+k}$)")
    ax.set_xticks(steps)
    ax.legend(fontsize=8.5, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Simpson's Paradox in Dynamic Pricing: Conditional DeepAR vs Temporal Causal DAG",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_counterfactuals(pairs, forecasts, replay, price, output_path):
    """Compare forecasts with the same realized demand and sales shocks."""
    import matplotlib.pyplot as plt

    factual = np.stack([label["target"] for _, label in pairs])
    sales = factual[:, 2]
    truth = sales.copy()
    # Subtract the factual equation from the intervened equation.
    delta = np.zeros(len(pairs))
    for k in range(sales.shape[1]):
        delta = 0.3 * delta - 1.5 * (price - factual[:, 1, k])
        truth[:, k] += delta

    steps = np.arange(1, sales.shape[1] + 1)
    fig, (scatter, path, error) = plt.subplots(
        1, 3, figsize=(15, 4.6), layout="constrained"
    )
    fig.suptitle(
        f"Sales at a fixed price of ${price:.0f} across {len(pairs)} simulated stores",
        fontsize=15,
    )
    scatter.axline((0, 0), slope=1, color="0.5", linestyle="--")
    path.plot(steps, sales[0], ":", color="0.4", label="Observed")
    path.plot(steps, truth[0], "k.-", label="True counterfactual")
    for predictions, label, color in [
        (forecasts, "Intervention", "#d55e00"),
        (replay, "Counterfactual", "#0072b2"),
    ]:
        estimate = np.stack([f.mean[:, 2] for f in predictions])
        scatter.scatter(truth, estimate, s=16, alpha=0.6, color=color)
        path.plot(steps, estimate[0], "o-", color=color, label=label)
        mae = np.abs(estimate - truth).mean(axis=0)
        error.plot(steps, mae, "o-", color=color, label=label)
    scatter.set(
        title="All stores and hours",
        xlabel="True counterfactual sales",
        ylabel="Predicted sales",
    )
    path.set(title="First store", xlabel="Hour", ylabel="Sales")
    error.set(title="Error across stores", xlabel="Hour", ylabel="Mean absolute error")
    error.set_ylim(bottom=0)
    for ax in (path, error):
        ax.legend(fontsize=8)
    for ax in (scatter, path, error):
        ax.grid(alpha=0.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simpson's Paradox demo: DeepAR vs CausalDAGEstimator."
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a 3-panel matplotlib comparison plot (PNG).",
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
    mv_test_pairs = list(
        mv_test_template.generate_instances(
            prediction_length=prediction_length
        )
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

        # Standard observational evaluation via GluonTS MultivariateEvaluator
        obs_fcsts, obs_tss = make_evaluation_predictions(
            dataset=mv_data, predictor=causal_predictor, num_samples=100
        )
        agg_metrics, _ = MultivariateEvaluator()(
            list(obs_tss), list(obs_fcsts)
        )

        # Interventional what-if queries using Pearl's do()
        # Share exogenous quantiles across the two price scenarios.
        torch.manual_seed(77)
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
        torch.manual_seed(77)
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
                mv_test_pairs, causal_high, replay, price_high, args.counterfactual_plot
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
    print(
        f"Observational mean weighted quantile loss:  {agg_metrics['mean_wQuantileLoss']:.4f}"
    )

    if args.output_plot is not None:
        plot_simpsons_paradox(
            mv_data=mv_data,
            mv_test_inputs=mv_test_inputs,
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

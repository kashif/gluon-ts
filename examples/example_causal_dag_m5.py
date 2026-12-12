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
Real-World Retail Causal Forecasting on the M5 Walmart Dataset:
SNAP Policy, Store Foot Traffic, Sell Price, and Discrete Unit Sales Counts.

Dataset:
    Walmart M5 Forecasting dataset (`calendar.csv`, `sell_prices.csv`,
    `sales_train_validation.csv`), cached under ``~/.gluonts/m5`` (matching
    GluonTS's ``m5`` repository recipe path). We select high-volume,
    price-varying ``FOODS_3`` grocery items across CA, TX, and WI stores and
    compute each store's non-grocery daily foot traffic (``HOUSEHOLD`` +
    ``HOBBIES`` total units sold) as an observed store-level demand variable.

4-Node Heterogeneous Temporal Causal DAG (with strict lagged exclusions):
        snap (BernoulliOutput, {0, 1})
         /   \\
        ▼     ▼
    store_traffic ──▶ sales (NegativeBinomialOutput, integer counts)
    (GammaOutput)       ▲
                        │
                   sell_price (GammaOutput)

    Lagged exclusions (`lag_edges`):
    * ``snap`` is a strictly exogenous state calendar (``snap -> snap`` only),
      acting contemporaneously on ``store_traffic`` and ``sales`` so lagged
      ``snap_{t-14}`` cannot act as a spurious late-month payday proxy.
    * ``store_traffic`` is driven by ``{store_traffic}`` across lags (an
      individual grocery item's sales do not cause store-wide foot traffic).
    * ``sell_price`` is driven by ``{sell_price}``.
    * ``sales`` is driven by ``{store_traffic, sell_price, sales}``.

Demonstrates all three levels of Pearl's Causal Hierarchy using GluonTS's
``PandasDataset.from_long_dataframe``, ``split``, ``TestData``,
``evaluate_forecasts``, ``SampleForecast.copy_dim().plot()``, ``do()``, and
``counterfactual()`` (including exact discrete ``NegativeBinomial`` and
``Bernoulli`` posterior noise abduction).
"""

import argparse
from pathlib import Path
import tempfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch

from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.repository import get_download_path
from gluonts.dataset.split import split
from gluonts.ev.metrics import MAE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.model.forecast import SampleForecast
from gluonts.time_feature import day_of_week, month_of_year
from gluonts.torch import CausalDAGEstimator
from gluonts.torch.distributions import (
    BernoulliOutput,
    GammaOutput,
    NegativeBinomialOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    counterfactual,
    do,
)


def _seed_all(seed: int) -> None:
    pl.seed_everything(seed, workers=False)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_m5_causal_panel(
    m5_dir: Path | None = None,
    max_series: int = 60,
    tail_days: int = 730,
    holdout_days: int = 56,
) -> tuple[pd.DataFrame, dict]:
    """
    Build a long-format daily panel for high-volume, price-varying ``FOODS_3``
    items in M5 with columns:
    ``date, item_id, store_id, state_id, snap, store_traffic, sell_price, sales, has_event``.
    """
    if m5_dir is None:
        m5_dir = get_download_path() / "m5"

    cal_path = m5_dir / "calendar.csv"
    prices_path = m5_dir / "sell_prices.csv"
    sales_path = m5_dir / "sales_train_validation.csv"
    for p in (cal_path, prices_path, sales_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing M5 file {p}. Place M5 CSVs under {m5_dir} "
                "(e.g., via `hf download kashif/M5 --type dataset --local-dir ~/.gluonts/m5`)."
            )

    cal = pd.read_csv(cal_path).iloc[:1913].copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["has_event"] = cal["event_type_1"].notna().astype(np.float32)
    sales = pd.read_csv(sales_path)
    prices = pd.read_csv(prices_path)

    all_d_cols = [f"d_{i}" for i in range(1, 1914)]
    use_d_cols = all_d_cols[-tail_days:]
    cal_tail = cal.iloc[-tail_days:].reset_index(drop=True)

    non_food = sales[sales["cat_id"].isin(["HOUSEHOLD", "HOBBIES"])]
    store_traffic_df = non_food.groupby("store_id")[use_d_cols].sum() / 100.0

    foods = sales[sales["dept_id"] == "FOODS_3"].copy()
    # Rank items using training history only, excluding validation and test.
    if not 0 < holdout_days < len(use_d_cols):
        raise ValueError("holdout_days must leave a nonempty training window")
    train_cols = use_d_cols[:-holdout_days]
    foods["mean_sales"] = foods[train_cols[-365:]].mean(axis=1)
    train_weeks = cal.iloc[:-holdout_days]["wm_yr_wk"]
    train_prices = prices[prices["wm_yr_wk"].isin(train_weeks)]
    p_stats = (
        train_prices.groupby(["store_id", "item_id"])["sell_price"]
        .agg(["nunique", "min", "mean", "std", "count"])
        .reset_index()
    )
    p_stats["cv"] = p_stats["std"] / p_stats["mean"]
    cand = (
        foods[["id", "item_id", "store_id", "state_id", "mean_sales"]]
        .merge(p_stats, on=["store_id", "item_id"])
        .query(
            "mean_sales >= 5.0 and nunique >= 5 and min >= 0.50 and count >= 200"
        )
        .sort_values("mean_sales", ascending=False)
        .head(max_series)
    )

    p_sub = prices.merge(
        cand[["store_id", "item_id"]], on=["store_id", "item_id"]
    )
    price_lookup = {
        (s, it): grp.set_index("wm_yr_wk")["sell_price"]
        for (s, it), grp in p_sub.groupby(["store_id", "item_id"])
    }

    foods_by_id = foods.set_index("id")
    frames = []
    emp_snap_lifts = []
    emp_traffic_corr = []

    for row in cand.itertuples():
        y_arr = foods_by_id.loc[row.id, use_d_cols].to_numpy(dtype=np.float32)
        p_map = price_lookup[(row.store_id, row.item_id)]
        p_arr = (
            cal_tail["wm_yr_wk"]
            .map(p_map)
            .ffill()
            .bfill()
            .to_numpy(dtype=np.float32)
        )
        snap_arr = cal_tail[f"snap_{row.state_id}"].to_numpy(dtype=np.float32)
        traffic_arr = np.maximum(
            store_traffic_df.loc[row.store_id].to_numpy(dtype=np.float32), 0.1
        )

        snap_on = y_arr[snap_arr == 1.0].mean()
        snap_off = y_arr[snap_arr == 0.0].mean()
        if snap_off > 0:
            emp_snap_lifts.append((snap_on - snap_off) / snap_off)
        emp_traffic_corr.append(float(np.corrcoef(traffic_arr, y_arr)[0, 1]))

        frames.append(
            pd.DataFrame(
                {
                    "date": cal_tail["date"].values,
                    "item_id": row.id,
                    "store_id": row.store_id,
                    "state_id": row.state_id,
                    "snap": snap_arr,
                    "store_traffic": traffic_arr,
                    "sell_price": p_arr,
                    "sales": y_arr,
                    "has_event": cal_tail["has_event"].to_numpy(
                        dtype=np.float32
                    ),
                }
            )
        )

    panel = pd.concat(frames, ignore_index=True)
    panel["store_id"] = panel["store_id"].astype("category")
    panel["state_id"] = panel["state_id"].astype("category")
    benchmarks = {
        "num_series": len(cand),
        "emp_snap_pct_lift": float(np.mean(emp_snap_lifts) * 100.0),
        "emp_snap_pos_frac": float(
            np.mean(np.array(emp_snap_lifts) > 0) * 100.0
        ),
        "emp_traffic_corr": float(np.mean(emp_traffic_corr)),
    }
    return panel, benchmarks


def plot_m5_results(
    snap_on_samples: np.ndarray,
    snap_off_samples: np.ndarray,
    emp_snap_pct: float,
    model_snap_pct: float,
    model_traffic_pct: float,
    cf_item_id: str,
    cf_obs_sales: pd.Series,
    cf_l2_fcst: SampleForecast,
    cf_l3_fcst: SampleForecast,
    cf_snap_days: np.ndarray,
    output_path: Path,
) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0), dpi=150)
    days = np.arange(1, snap_on_samples.shape[1] + 1)

    # Panel 1: Level-2 SNAP Policy with 50% & 90% Quantile Bands
    ax = axes[0]
    for samples, color, ls, marker, label in [
        (snap_on_samples, "#0072B2", "-", "o", "do(SNAP = 1) [50%/90% PI]"),
        (snap_off_samples, "#D55E00", "--", "s", "do(SNAP = 0) [50%/90% PI]"),
    ]:
        med = np.median(samples, axis=0)
        q25, q75 = np.quantile(samples, [0.25, 0.75], axis=0)
        q05, q95 = np.quantile(samples, [0.05, 0.95], axis=0)
        ax.plot(
            days,
            med,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            marker=marker,
            markersize=4,
            label=label,
        )
        ax.fill_between(days, q25, q75, color=color, alpha=0.18)
        ax.fill_between(days, q05, q95, color=color, alpha=0.07)
    ax.set_title(
        "1. Level-2 SNAP Policy: do(SNAP=1) vs do(SNAP=0)", fontsize=11
    )
    ax.set_xlabel("Forecast Horizon Day")
    ax.set_ylabel("Predicted Unit Sales / Item / Day")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel 2: Causal Lift Summary (SNAP & Store Traffic)
    ax = axes[1]
    labels = [
        "Empirical\nSNAP Lift",
        "CausalDAG\ndo(SNAP=1 vs 0)",
        "CausalDAG\ndo(Traffic 1.4x vs 0.7x)",
    ]
    vals = [emp_snap_pct, model_snap_pct, model_traffic_pct]
    colors = ["#92c5de", "#2ca02c", "#1f77b4"]
    bars = ax.bar(
        range(len(labels)), vals, color=colors, alpha=0.9, width=0.55
    )
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_ylim(0.0, max(vals) * 1.15)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Sales Lift (%)")
    ax.set_title("2. Real-World M5 Causal Effects (% Sales Lift)", fontsize=11)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.02,
            f"{val:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: GluonTS SampleForecast.copy_dim().plot() on Discrete NegBin Counts
    ax = axes[2]
    dates = cf_obs_sales.index
    for d_ts, is_snap in zip(dates, cf_snap_days):
        if is_snap > 0.5:
            ax.axvspan(
                d_ts - pd.Timedelta(hours=12),
                d_ts + pd.Timedelta(hours=12),
                color="#2ca02c",
                alpha=0.10,
            )
    cf_l2_fcst.copy_dim(3).plot(
        intervals=(),
        ax=ax,
        color="#D55E00",
        name="Level-2 do(SNAP=0) [median]",
    )
    cf_l3_fcst.copy_dim(3).plot(
        intervals=(),
        ax=ax,
        color="#0072B2",
        name="Level-3 CF do(SNAP=0) [median]",
    )
    ax.plot(
        dates,
        cf_obs_sales.values,
        color="#111111",
        linewidth=2.1,
        marker="o",
        markersize=4,
        label="Observed Sales (shaded = SNAP)",
        zorder=5,
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=6))
    short_id = cf_item_id.replace("_validation", "")
    ax.set_title(f"3. Level-3 Discrete CF ({short_id})", fontsize=11)
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Unit Sales (Counts)")
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "M5 Walmart Grocery Panel: Heterogeneous Causal DAG (Bernoulli + Gamma + NegativeBinomial)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-world causal forecasting on M5 Walmart grocery panel."
    )
    parser.add_argument(
        "--m5-dir",
        type=Path,
        default=None,
        help="Directory containing M5 CSV files (defaults to ~/.gluonts/m5).",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=60,
        help="Number of high-volume FOODS_3 store-items to include.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a 3-panel matplotlib comparison plot (PNG).",
    )
    args = parser.parse_args()

    _seed_all(42)

    freq = "1D"
    prediction_length = 28
    context_length = 56

    panel, benchmarks = load_m5_causal_panel(
        m5_dir=args.m5_dir,
        max_series=args.max_series,
        holdout_days=2 * prediction_length,
    )

    ds = PandasDataset.from_long_dataframe(
        panel,
        item_id="item_id",
        timestamp="date",
        target=["snap", "store_traffic", "sell_price", "sales"],
        feat_dynamic_real=["has_event"],
        static_feature_columns=["store_id", "state_id"],
        freq=freq,
    )

    # Train / validation / test split using GluonTS split()
    train_full, test_template = split(ds, offset=-prediction_length)
    train_ds, val_template = split(train_full, offset=-prediction_length)
    val_ds = [
        {
            **inp,
            "target": np.concatenate([inp["target"], lbl["target"]], axis=1),
        }
        for inp, lbl in val_template.generate_instances(
            prediction_length=prediction_length
        )
    ]
    test_data = test_template.generate_instances(
        prediction_length=prediction_length
    )

    # 4-Node Heterogeneous Temporal Causal DAG
    dag = CausalDAG.from_edges(
        edges=[
            ("snap", "store_traffic"),
            ("snap", "sales"),
            ("store_traffic", "sales"),
            ("sell_price", "sales"),
        ],
        node_names=["snap", "store_traffic", "sell_price", "sales"],
        lag_edges=[
            ("snap", "snap"),
            ("store_traffic", "store_traffic"),
            ("sell_price", "sell_price"),
            ("store_traffic", "sales"),
            ("sell_price", "sales"),
            ("sales", "sales"),
        ],
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        estimator = CausalDAGEstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=context_length,
            dag=dag,
            d_model=48,
            nhead=4,
            num_layers=2,
            dim_feedforward=96,
            dropout=0.1,
            distr_outputs={
                "snap": BernoulliOutput(),
                "store_traffic": GammaOutput(),
                "sell_price": GammaOutput(),
                "sales": NegativeBinomialOutput(),
            },
            scaling={
                "snap": None,
                "store_traffic": "mean",
                "sell_price": "mean",
                "sales": None,
            },
            num_feat_dynamic_real=ds.num_feat_dynamic_real,
            num_feat_static_cat=ds.num_feat_static_cat,
            cardinality=ds.static_cardinalities.astype(int).tolist(),
            time_features=[day_of_week, month_of_year],
            lags_seq=[1, 2, 7, 14, 28],
            lr=3e-3,
            patience=8,
            batch_size=64,
            num_batches_per_epoch=50,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=55,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/m5",
            ),
        )
        predictor = estimator.train(train_ds, validation_data=val_ds)

        # 1. Level-1 Observational Evaluation via GluonTS evaluate_forecasts
        obs_fcsts = list(predictor.predict(test_data.input))
        metrics = [
            MAE(),
            MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.5, 0.9]),
        ]
        overall_df = evaluate_forecasts(
            obs_fcsts, test_data=test_data, metrics=metrics, axis=None
        )
        per_node_df = evaluate_forecasts(
            obs_fcsts, test_data=test_data, metrics=metrics, axis=(0, 2)
        )

        # 2. Level-2 Interventional SNAP Policy: do(snap=1) vs do(snap=0)
        fcst_snap_on = list(
            predictor.predict(
                do(
                    test_data.input,
                    {"snap": 1.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        fcst_snap_off = list(
            predictor.predict(
                do(
                    test_data.input,
                    {"snap": 0.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        snap_on_samples = np.mean(
            [f.samples[:, :, 3] for f in fcst_snap_on], axis=0
        )
        snap_off_samples = np.mean(
            [f.samples[:, :, 3] for f in fcst_snap_off], axis=0
        )
        snap_on_daily = snap_on_samples.mean(axis=0)
        snap_off_daily = snap_off_samples.mean(axis=0)
        model_snap_pct = float(
            (snap_on_daily.mean() - snap_off_daily.mean())
            / snap_off_daily.mean()
            * 100.0
        )

        # Level-2 Store Traffic Surge: do(store_traffic = 1.4x) vs do(0.7x)
        test_pairs = list(test_data)
        high_traffic_inputs = []
        low_traffic_inputs = []
        for inp, _ in test_pairs:
            base_traffic = float(np.nanmean(inp["target"][1, -28:]))
            high_traffic_inputs.extend(
                list(
                    do(
                        [inp],
                        {"store_traffic": 1.4 * base_traffic},
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
            low_traffic_inputs.extend(
                list(
                    do(
                        [inp],
                        {"store_traffic": 0.7 * base_traffic},
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
        fcst_hi_traffic = list(predictor.predict(high_traffic_inputs))
        fcst_lo_traffic = list(predictor.predict(low_traffic_inputs))
        high_traffic_daily = np.mean(
            [f.mean[:, 3] for f in fcst_hi_traffic], axis=0
        )
        low_traffic_daily = np.mean(
            [f.mean[:, 3] for f in fcst_lo_traffic], axis=0
        )
        model_traffic_pct = float(
            (high_traffic_daily.mean() - low_traffic_daily.mean())
            / low_traffic_daily.mean()
            * 100.0
        )

        # Reverse invariance check: do(sales=50) must not alter store_traffic
        _seed_all(99)
        fcst_sales_hi = list(
            predictor.predict(
                do(
                    [inp for inp, _ in test_pairs[:8]],
                    {"sales": 50.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        _seed_all(99)
        fcst_sales_lo = list(
            predictor.predict(
                do(
                    [inp for inp, _ in test_pairs[:8]],
                    {"sales": 0.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        traffic_difference = float(
            np.mean(
                [
                    np.abs(fh.mean[:, 1] - fl.mean[:, 1]).mean()
                    for fh, fl in zip(fcst_sales_hi, fcst_sales_lo)
                ]
            )
        )

        # 3. Level-3 Discrete Pearl Counterfactual: what if SNAP had been off?
        cf_pair = test_pairs[0]
        cf_inp, cf_lbl = cf_pair
        cf_item_id = str(cf_inp["item_id"])
        cf_obs_vals = cf_lbl["target"][3]
        cf_snap_days = cf_lbl["target"][0]

        cf_l2 = list(
            predictor.predict(
                do(
                    [cf_inp],
                    {"snap": 0.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        cf_l3 = list(
            predictor.predict(
                counterfactual(
                    [cf_pair],
                    {"snap": 0.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        cf_l3_check = list(
            predictor.predict(
                counterfactual(
                    [cf_pair],
                    interventions=None,
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        consistency_err = float(
            np.max(np.abs(cf_l3_check.mean - cf_lbl["target"].T))
        )

        cf_obs_sales = pd.Series(cf_obs_vals, index=cf_l3.index.to_timestamp())
        cf_l2_nosnap = cf_l2.mean[:, 3]
        cf_l3_nosnap = cf_l3.mean[:, 3]

    wql_col = "mean_weighted_sum_quantile_loss"
    print(
        f"\n=== M5 Walmart Grocery Panel ({benchmarks['num_series']} FOODS_3 series, 28-day horizon) ==="
    )
    print(
        f"Level-1 Observational Overall wQL: {overall_df[wql_col].iloc[0]:.4f}, "
        f"MAE: {overall_df['MAE[0.5]'].iloc[0]:.4f}"
    )
    for idx, name in enumerate(
        ["snap", "store_traffic", "sell_price", "sales"]
    ):
        print(
            f"  Node {name:14s} -> wQL: {per_node_df[wql_col].iloc[idx]:.4f}, "
            f"MAE: {per_node_df['MAE[0.5]'].iloc[idx]:.4f}"
        )
    print("\n--- Level-2 Causal Interventions ---")
    print(
        f"  Empirical SNAP lift (in data):      {benchmarks['emp_snap_pct_lift']:+.1f}% "
        f"({benchmarks['emp_snap_pos_frac']:.0f}% of items positive)"
    )
    print(
        f"  CausalDAG do(SNAP=1) vs do(SNAP=0): {model_snap_pct:+.1f}% "
        f"({snap_on_daily.mean():.2f} vs {snap_off_daily.mean():.2f} units/day)"
    )
    print(
        f"  CausalDAG do(Traffic 1.4x vs 0.7x): {model_traffic_pct:+.1f}% "
        f"({high_traffic_daily.mean():.2f} vs {low_traffic_daily.mean():.2f} units/day)"
    )
    print(
        f"  Mean absolute difference in sampled traffic under do(sales=50 vs 0): "
        f"{traffic_difference:.4f}"
    )
    print(f"\n--- Level-3 Discrete Counterfactual ({cf_item_id}) ---")
    print(
        f"  Counterfactual consistency max |err| (no intervention): {consistency_err:.4f}"
    )
    snap_mask = cf_snap_days > 0.5
    if snap_mask.any():
        print(
            f"  Mean sales on SNAP days -> Observed: {cf_obs_vals[snap_mask].mean():.2f}, "
            f"Level-2 do(SNAP=0): {cf_l2_nosnap[snap_mask].mean():.2f}, "
            f"Level-3 CF(SNAP=0): {cf_l3_nosnap[snap_mask].mean():.2f}"
        )
    # Earlier SNAP changes can still affect later sales through lagged inputs.
    non_snap_mask = ~snap_mask
    if non_snap_mask.any():
        print(
            f"  Mean sales on Non-SNAP days -> Observed: {cf_obs_vals[non_snap_mask].mean():.2f}, "
            f"Level-3 CF(SNAP=0): {cf_l3_nosnap[non_snap_mask].mean():.2f}"
        )

    if args.output_plot is not None:
        plot_m5_results(
            snap_on_samples=snap_on_samples,
            snap_off_samples=snap_off_samples,
            emp_snap_pct=benchmarks["emp_snap_pct_lift"],
            model_snap_pct=model_snap_pct,
            model_traffic_pct=model_traffic_pct,
            cf_item_id=cf_item_id,
            cf_obs_sales=cf_obs_sales,
            cf_l2_fcst=cf_l2,
            cf_l3_fcst=cf_l3,
            cf_snap_days=cf_snap_days,
            output_path=args.output_plot,
        )
        print(f"\nSaved plot to {args.output_plot}")


if __name__ == "__main__":
    main()

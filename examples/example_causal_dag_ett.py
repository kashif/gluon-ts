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
Real-World Physical Sensor Causal Forecasting on GluonTS `ett_small_1h`
(Electricity Transformer Temperature — ETTh1 & ETTh2).

Dataset:
    Loaded directly via GluonTS's ``get_dataset("ett_small_1h")`` (2 real
    electrical transformers, 17,420 hourly steps each, 7 channels:
    High/Mid/Low Useful & Useless Loads ``HUFL, HULL, MUFL, MULL, LUFL, LULL``
    and Transformer Oil Temperature ``OT``).

Physical Temporal Causal DAG (7-node SCM with strict lagged exclusions):
    {HUFL, HULL, MUFL, MULL, LUFL, LULL} ──▶ OT (Oil Temperature)

    * Useful loads can drive useless/reactive loads within each tier
      (``HUFL -> HULL``, ``MUFL -> MULL``, ``LUFL -> LULL``).
    * All 6 electrical load channels causally heat the transformer oil
      (contemporaneously and across lags via thermal inertia).
    * Strict physical ``lag_edges``: Oil Temperature ``OT`` NEVER causes
      grid electrical load (only ``OT -> OT`` across time).

Demonstrates:
    1. Level-1 observational multivariate evaluation (``evaluate_forecasts``).
    2. Level-2 load overload stress test ``do(loads = high)`` vs
       ``do(loads = low)`` with 50%/90% quantile bands and reverse-causality
       invariance check (intervening on ``OT`` has zero causal effect on loads).
    3. Level-3 Pearl Counterfactual (Abduction -> Action -> Prediction) on a
       peak-temperature day in ETTh2 under 50% load shedding, plotted with
       GluonTS's ``SampleForecast.copy_dim().plot()``.
"""

import argparse
from pathlib import Path
import tempfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch

from gluonts.dataset.repository import get_dataset
from gluonts.dataset.split import split
from gluonts.ev.metrics import MAE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.model.forecast import SampleForecast
from gluonts.torch import CausalDAGEstimator
from gluonts.torch.distributions import StudentTOutput
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    counterfactual,
    do,
)

LOAD_CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
ALL_CHANNELS = LOAD_CHANNELS + ["OT"]


def _seed_all(seed: int) -> None:
    pl.seed_everything(seed, workers=False)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_ett_multivariate_dataset():
    """
    Assemble GluonTS's built-in ``ett_small_1h`` repository dataset into two
    7-channel multivariate time series (ETTh1 and ETTh2) with a static
    transformer-ID categorical feature.
    """
    repo_ds = get_dataset("ett_small_1h")
    entries = list(repo_ds.test)

    mv_entries = []
    for region in (0, 1):
        by_channel = {
            e["item_id"].rsplit("_", 1)[0]: e
            for e in entries
            if e["item_id"].endswith(f"_{region}")
        }
        start = by_channel["OT"]["start"]
        target = np.stack(
            [
                np.asarray(by_channel[ch]["target"], dtype=np.float32)
                for ch in ALL_CHANNELS
            ],
            axis=0,
        )
        mv_entries.append(
            {
                "item_id": f"ETTh{region + 1}",
                "start": start,
                "target": target,
                "feat_static_cat": np.array([region], dtype=np.int64),
            }
        )
    return mv_entries, repo_ds.metadata.freq


def plot_ett_results(
    high_load_ot_samples: np.ndarray,
    obs_ot_median: np.ndarray,
    low_load_ot_samples: np.ndarray,
    forecast_differences: dict,
    peak_date: str,
    peak_obs_ot: pd.Series,
    peak_l2_fcst: SampleForecast,
    peak_l3_fcst: SampleForecast,
    output_path: Path,
) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0), dpi=150)
    hours = np.arange(len(obs_ot_median))

    # Panel 1: Level-2 Overload vs Shedding Stress Test with 50%/90% Quantile Bands
    ax = axes[0]
    for samples, color, marker, label in [
        (
            high_load_ot_samples,
            "#d62728",
            "^",
            "do(Loads = 1.5× Overload) [50%/90% PI]",
        ),
        (
            low_load_ot_samples,
            "#1f77b4",
            "v",
            "do(Loads = 0.5× Shedding) [50%/90% PI]",
        ),
    ]:
        med = np.median(samples, axis=0)
        q25, q75 = np.quantile(samples, [0.25, 0.75], axis=0)
        q05, q95 = np.quantile(samples, [0.05, 0.95], axis=0)
        ax.plot(
            hours,
            med,
            color=color,
            linewidth=2.1,
            marker=marker,
            markersize=4,
            label=label,
        )
        ax.fill_between(hours, q25, q75, color=color, alpha=0.22)
        ax.fill_between(hours, q05, q95, color=color, alpha=0.10)

    ax.plot(
        hours,
        obs_ot_median,
        color="#333333",
        linewidth=1.8,
        linestyle=":",
        label="Observational Forecast (median)",
    )
    ax.set_title(
        "1. Level-2 Load Stress Test: do(Loads) → Oil Temp", fontsize=11
    )
    ax.set_xlabel("Forecast Horizon (Hours)")
    ax.set_ylabel("Predicted Oil Temperature OT (°C)")
    ax.legend(fontsize=7.6, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    # Panel 2: Physical Invariance Check (do(OT=45°C) vs do(OT=5°C))
    ax = axes[1]
    channels = list(forecast_differences.keys())
    deltas = [forecast_differences[ch] for ch in channels]
    colors = ["#1f77b4" if ch != "OT" else "#d62728" for ch in channels]
    ax.bar(range(len(channels)), deltas, color=colors, alpha=0.88)
    ax.set_ylim(0.0, max(deltas) * 1.15)
    ax.set_xticks(range(len(channels)))
    ax.set_xticklabels(channels, fontsize=9)
    ax.set_ylabel("Mean |Δ Forecast| under do(OT=45) vs do(OT=5)")
    ax.set_title(
        "2. Strict lag_edges: OT Cannot Cause Grid Loads", fontsize=11
    )
    for idx, val in enumerate(deltas):
        ax.text(
            idx,
            val + 0.6,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: GluonTS SampleForecast.copy_dim().plot() on Peak-OT Day (ETTh2)
    ax = axes[2]
    peak_l2_fcst.copy_dim(6).plot(
        intervals=(0.5, 0.9),
        ax=ax,
        color="#ff7f0e",
        name="Level-2 do(50% Shed) [50%/90% PI]",
    )
    peak_l3_fcst.copy_dim(6).plot(
        intervals=(0.5, 0.9),
        ax=ax,
        color="#2ca02c",
        name="Level-3 Counterfactual (50% Shed)",
    )
    ax.plot(
        peak_obs_ot.index,
        peak_obs_ot.values,
        color="#111111",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Observed Factual OT",
        zorder=5,
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    ax.set_title(
        f"3. Level-3 Counterfactual on Peak Day ({peak_date})", fontsize=11
    )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Oil Temperature OT (°C)")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "GluonTS ett_small_1h (ETTh1 & ETTh2): Physical Causal DAG over Transformer Loads → Oil Temp",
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
        description="Physical causal forecasting on GluonTS ett_small_1h."
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a 3-panel matplotlib comparison plot (PNG).",
    )
    args = parser.parse_args()

    _seed_all(42)

    mv_entries, freq = load_ett_multivariate_dataset()
    prediction_length = 24
    context_length = 72
    num_windows = 20

    # Hold out last 20 days for test and preceding 5 days for validation
    train_full, test_template = split(
        mv_entries, offset=-(num_windows * prediction_length)
    )
    train_ds, val_template = split(train_full, offset=-(5 * prediction_length))
    val_ds = [
        {
            **inp,
            "target": np.concatenate([inp["target"], lbl["target"]], axis=1),
        }
        for inp, lbl in val_template.generate_instances(
            prediction_length=prediction_length,
            windows=5,
            distance=prediction_length,
        )
    ]
    test_data = test_template.generate_instances(
        prediction_length=prediction_length,
        windows=num_windows,
        distance=prediction_length,
    )
    test_pairs = list(test_data)

    contemp_edges = [
        ("HUFL", "HULL"),
        ("MUFL", "MULL"),
        ("LUFL", "LULL"),
    ] + [(ch, "OT") for ch in LOAD_CHANNELS]
    lag_edges = [
        (src, dst) for src in LOAD_CHANNELS for dst in ALL_CHANNELS
    ] + [("OT", "OT")]

    dag = CausalDAG.from_edges(
        edges=contemp_edges,
        node_names=ALL_CHANNELS,
        lag_edges=lag_edges,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        estimator = CausalDAGEstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=context_length,
            dag=dag,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            distr_outputs=StudentTOutput(),
            scaling="mean",
            num_feat_static_cat=1,
            cardinality=[2],
            lags_seq=[1, 2, 3, 24, 48, 168],
            lr=2e-3,
            patience=10,
            batch_size=64,
            num_batches_per_epoch=50,
            num_parallel_samples=80,
            trainer_kwargs=dict(
                max_epochs=65,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/ett",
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

        # 2. Level-2 Proportional Load Overload (1.5x) vs Shedding (0.5x) on ETTh2
        #    Proportional scaling preserves each winding's signed power-flow direction.
        etth2_pairs = [
            (inp, lbl) for inp, lbl in test_pairs if inp["item_id"] == "ETTh2"
        ]
        etth2_inputs = [inp for inp, _ in etth2_pairs]
        etth2_obs_fcsts = list(predictor.predict(etth2_inputs))

        high_load_inputs = []
        low_load_inputs = []
        for inp, lbl in etth2_pairs:
            high_load_inputs.extend(
                list(
                    do(
                        [inp],
                        {
                            ch: 1.5 * lbl["target"][i]
                            for i, ch in enumerate(LOAD_CHANNELS)
                        },
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
            low_load_inputs.extend(
                list(
                    do(
                        [inp],
                        {
                            ch: 0.5 * lbl["target"][i]
                            for i, ch in enumerate(LOAD_CHANNELS)
                        },
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )

        fcst_high = list(predictor.predict(high_load_inputs))
        fcst_low = list(predictor.predict(low_load_inputs))

        high_load_ot_samples = np.mean(
            [f.samples[:, :, 6] for f in fcst_high], axis=0
        )
        low_load_ot_samples = np.mean(
            [f.samples[:, :, 6] for f in fcst_low], axis=0
        )
        obs_ot_median = np.median(
            np.mean([f.samples[:, :, 6] for f in etth2_obs_fcsts], axis=0),
            axis=0,
        )
        high_load_ot = np.median(high_load_ot_samples, axis=0)
        low_load_ot = np.median(low_load_ot_samples, axis=0)

        # Reverse physical invariance check: do(OT = 45) vs do(OT = 5)
        _seed_all(123)
        fcst_ot_hi = list(
            predictor.predict(
                do(
                    etth2_inputs[:5],
                    {"OT": 45.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        _seed_all(123)
        fcst_ot_lo = list(
            predictor.predict(
                do(
                    etth2_inputs[:5],
                    {"OT": 5.0},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )
        forecast_differences = {
            ch: float(
                np.mean(
                    [
                        np.abs(fh.mean[:, i] - fl.mean[:, i]).mean()
                        for fh, fl in zip(fcst_ot_hi, fcst_ot_lo)
                    ]
                )
            )
            for i, ch in enumerate(ALL_CHANNELS)
        }

        # 3. Level-3 Pearl Counterfactual on Peak-OT Day in ETTh2
        peak_idx = int(
            np.argmax([lbl["target"][6].max() for _, lbl in etth2_pairs])
        )
        peak_inp, peak_lbl = etth2_pairs[peak_idx]
        peak_date = str(peak_lbl["start"].to_timestamp().date())
        peak_obs_vals = peak_lbl["target"][6]
        shed_interv = {
            ch: 0.5 * peak_lbl["target"][i]
            for i, ch in enumerate(LOAD_CHANNELS)
        }

        peak_l2 = list(
            predictor.predict(
                do(
                    [peak_inp],
                    shed_interv,
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        peak_l3 = list(
            predictor.predict(
                counterfactual(
                    [(peak_inp, peak_lbl)],
                    shed_interv,
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        peak_l3_check = list(
            predictor.predict(
                counterfactual(
                    [(peak_inp, peak_lbl)],
                    interventions=None,
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        consistency_err = float(
            np.max(np.abs(peak_l3_check.mean - peak_lbl["target"].T))
        )

        peak_obs_ot = pd.Series(
            peak_obs_vals, index=peak_l3.index.to_timestamp()
        )
        peak_l2_ot = peak_l2.copy_dim(6).median
        peak_l3_ot = peak_l3.copy_dim(6).median

    wql_col = "mean_weighted_sum_quantile_loss"
    print(
        "\n=== GluonTS `ett_small_1h` (ETTh1 & ETTh2, 7-node Physical DAG) ==="
    )
    print(
        f"Level-1 Observational Overall wQL (40 rolling 24h windows): "
        f"{overall_df[wql_col].iloc[0]:.4f}, MAE: {overall_df['MAE[0.5]'].iloc[0]:.4f}"
    )
    print(
        f"  Oil Temp (OT) -> wQL: {per_node_df[wql_col].iloc[6]:.4f}, "
        f"MAE: {per_node_df['MAE[0.5]'].iloc[6]:.4f}°C"
    )
    print(
        "\n--- Level-2 Proportional Load Stress Test on ETTh2: do(1.5x) vs do(0.5x) ---"
    )
    print(
        f"  Mean 24h Oil Temp: {high_load_ot.mean():.2f}°C vs {low_load_ot.mean():.2f}°C "
        f"(median difference = {high_load_ot.mean() - low_load_ot.mean():+.2f}°C)"
    )
    print(
        f"  Final-hour (h=24) median difference: {high_load_ot[-1] - low_load_ot[-1]:+.2f}°C"
    )
    print("\n--- Sample mean differences under do(OT=45°C) vs do(OT=5°C) ---")
    for ch, delta in forecast_differences.items():
        print(f"  {ch:5s}: mean |Δ| = {delta:.4f}")
    print(f"\n--- Level-3 Pearl Counterfactual on Peak Day ({peak_date}) ---")
    print(f"  Counterfactual consistency max |err|: {consistency_err:.4f}")
    print(
        f"  Observed peak OT:               {peak_obs_vals.max():.2f}°C (mean {peak_obs_vals.mean():.2f}°C)"
    )
    print(
        f"  Level-2 do(50% load shed) OT:   {peak_l2_ot.max():.2f}°C (mean {peak_l2_ot.mean():.2f}°C)"
    )
    print(
        f"  Level-3 CF (50% load shed) OT:  {peak_l3_ot.max():.2f}°C (mean {peak_l3_ot.mean():.2f}°C)"
    )

    if args.output_plot is not None:
        plot_ett_results(
            high_load_ot_samples=high_load_ot_samples,
            obs_ot_median=obs_ot_median,
            low_load_ot_samples=low_load_ot_samples,
            forecast_differences=forecast_differences,
            peak_date=peak_date,
            peak_obs_ot=peak_obs_ot,
            peak_l2_fcst=peak_l2,
            peak_l3_fcst=peak_l3,
            output_path=args.output_plot,
        )
        print(f"\nSaved plot to {args.output_plot}")


if __name__ == "__main__":
    main()

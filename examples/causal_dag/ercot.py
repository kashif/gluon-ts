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
Real-World Energy Grid Causal Forecasting on ERCOT Houston (2015-2018):
Daily Peak Temperature -> Peak Regional Load -> Wholesale Electricity Price.

Dataset:
    Hourly ERCOT Houston Load Zone (LZ_HOUSTON) records from 2015-01-01 to
    2018-12-31 (~35,000 hours), aggregated to daily peak cooling demand:
    * ``temp_max``: daily maximum Houston temperature (°F)
    * ``load_peak_gw``: daily peak Houston load (GW)
    * ``price_mean``: daily mean wholesale Settlement Point Price ($/MWh)
    * ``is_non_workday``: known exogenous weekend/public holiday indicator

Physical Temporal Causal DAG (pure mediation with strict lagged exclusions):
    temp_max (NormalOutput) ──▶ load_peak_gw (GammaOutput) ──▶ price_mean (StudentTOutput)

    Lagged exclusions (`lag_edges`):
    * Weather (`temp_max`) is strictly exogenous: neither `load_peak_gw` nor
      `price_mean` can influence future `temp_max`.
    * `temp_max` drives `load_peak_gw` (cooling/heating demand), and
      `load_peak_gw` drives `price_mean` via the merit-order supply curve.

Demonstrates all three levels of Pearl's Causal Hierarchy using GluonTS's
``PandasDataset``, ``split``, ``TestData``, ``evaluate_forecasts``,
``SampleForecast.copy_dim()``, ``do()``, and ``counterfactual()``.
"""

import argparse
from pathlib import Path
import tempfile
import urllib.request

import lightning.pytorch as pl
import numpy as np
import pandas as pd

from evaluation import (
    evaluate_observations,
    paired_forecasts,
    report_effect,
)
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.repository import get_download_path
from gluonts.dataset.split import split
from gluonts.model.forecast import SampleForecast
from gluonts.torch import CausalDAGEstimator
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

ERCOT_DATA_URL = (
    "https://raw.githubusercontent.com/rpglab/WholesaleElectrPricePredict/"
    "master/dataset_train_4_0to200.csv"
)


def load_ercot_houston_daily(csv_path: Path | None = None) -> pd.DataFrame:
    """
    Load the ERCOT Houston hourly CSV (downloading & caching under GluonTS's
    download directory if needed) and aggregate to daily peak temperature,
    peak load (GW), and mean wholesale price ($/MWh).
    """
    if csv_path is None:
        cache_dir = get_download_path() / "datasets" / "ercot_houston"
        cache_dir.mkdir(parents=True, exist_ok=True)
        csv_path = cache_dir / "dataset_train_4_0to200.csv"
        if not csv_path.exists():
            print(f"Downloading ERCOT Houston dataset to {csv_path} ...")
            urllib.request.urlretrieve(ERCOT_DATA_URL, csv_path)

    raw = pd.read_csv(csv_path)
    raw = raw[raw["Repeated Hour Flag"] == "N"].copy()
    raw["timestamp"] = pd.to_datetime(raw["Delivery Date"]) + pd.to_timedelta(
        raw["Delivery Hour"] - 1, unit="h"
    )
    raw = raw.drop_duplicates("timestamp").sort_values("timestamp")
    raw = raw.set_index("timestamp")

    daily = pd.DataFrame(
        {
            "temp_max": raw["Temperature in F"].resample("1D").max(),
            "load_peak_gw": (raw["Load in Houston"] / 1000.0)
            .resample("1D")
            .max(),
            "price_mean": raw["Settlement Point Price"].resample("1D").mean(),
        }
    )
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="1D")
    daily = daily.reindex(full_idx)
    daily.index.name = "date"

    is_non_workday = (
        raw["DayStatus"]
        .isin(["Weekend", "Public Holiday"])
        .resample("1D")
        .max()
        .reindex(full_idx)
    )
    fallback_weekend = pd.Series(full_idx.dayofweek >= 5, index=full_idx)
    daily["is_non_workday"] = is_non_workday.where(
        is_non_workday.notna(), fallback_weekend
    ).astype(np.float32)

    for col in ("temp_max", "load_peak_gw", "price_mean"):
        daily[col] = daily[col].astype(np.float32)
    return daily


def plot_ercot_results(
    heatwave_load_samples: np.ndarray,
    obs_load_median: np.ndarray,
    mild_load_samples: np.ndarray,
    heatwave_price_median: np.ndarray,
    mild_price_median: np.ndarray,
    spike_start_str: str,
    spike_obs_price: pd.Series,
    spike_l2_fcst: SampleForecast,
    spike_l3_fcst: SampleForecast,
    output_path: Path,
) -> None:
    from plotting import (
        BLUE,
        GRAY,
        ORANGE,
        TEAL,
        band,
        event_paths,
        heading,
        legend,
        panels,
        save,
    )

    fig, (load, spike, price, avoided) = panels(
        "How does heat affect Houston electricity prices?",
        f"ERCOT   /   Eight summer windows on the left. A 20% load reduction starting {spike_start_str} on the right.",
        "Shading shows the middle 90% of simulated window averages for load and the middle 90% of daily price forecasts for the event.",
    )
    days = np.arange(1, len(obs_load_median) + 1)
    load_gap = (
        np.median(heatwave_load_samples, axis=0)
        - np.median(mild_load_samples, axis=0)
    ).mean()
    heading(
        load,
        "How much more power is needed?",
        f"Average gap between median peak loads   {load_gap:+.2f} GW",
    )
    band(load, days, heatwave_load_samples, ORANGE, "100°F")
    band(load, days, mild_load_samples, BLUE, "70°F")
    load.plot(
        days,
        obs_load_median,
        color=GRAY,
        ls=":",
        lw=2,
        label="No intervention",
    )
    load.set_ylabel("Peak load (GW)")
    legend(load, columns=3, loc="lower left")

    price_gap = (heatwave_price_median - mild_price_median).mean()
    heading(
        price,
        "How much does the price change?",
        f"Average difference in median prices   {price_gap:+.2f} USD/MWh",
    )
    for values, color, label in [
        (heatwave_price_median, ORANGE, "100°F"),
        (mild_price_median, BLUE, "70°F"),
    ]:
        price.plot(days, values, color=color, label=label, marker=".", lw=2.4)
    price.set_ylabel("Daily price (USD/MWh)")
    legend(price)

    heading(
        spike,
        "Would the price spike have been smaller?",
        "Orange uses history only. Teal also uses observed prices.",
    )
    observed = spike_obs_price.to_numpy()
    alternative = spike_l3_fcst.copy_dim(2)
    event_paths(spike, observed, spike_l2_fcst.copy_dim(2), alternative)
    spike.set_ylabel("Daily price (USD/MWh)")

    reduction = observed - alternative.median
    heading(
        avoided,
        "How much lower was the modeled price?",
        f"Observed minus replay   {reduction.mean():+.2f} USD/MWh on average",
    )
    avoided.bar(days, reduction, color=TEAL)
    avoided.axhline(0, color=GRAY, lw=1)
    avoided.set_ylabel("Price reduction (USD/MWh)")
    for ax in (load, price, spike, avoided):
        ax.set_xticks([1, 3, 5, 7, 9, 11, 14])
        ax.set_xlabel(
            "Day of summer window"
            if ax in (load, price)
            else "Day of price spike window"
        )
    save(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-world causal forecasting on ERCOT Houston daily market."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional local path to dataset_train_4_0to200.csv.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a four-panel matplotlib comparison plot (PNG).",
    )
    args = parser.parse_args()

    pl.seed_everything(42, workers=False)

    freq = "1D"
    prediction_length = 14
    context_length = 28

    daily = load_ercot_houston_daily(args.csv_path)

    ds = PandasDataset(
        {"houston": daily},
        target=["temp_max", "load_peak_gw", "price_mean"],
        feat_dynamic_real=["is_non_workday"],
        freq=freq,
    )

    # Train/val split prior to Summer 2018; evaluate 8 rolling 14-day Summer 2018 windows
    split_date = pd.Period("2018-06-15", freq=freq)
    train_full, test_template = split(ds, date=split_date)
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
        prediction_length=prediction_length,
        windows=8,
        distance=10,
    )
    test_pairs = list(test_data)

    # Physical Mediation Causal DAG with strict lagged exclusions:
    # weather is strictly exogenous and drives wholesale price via grid load.
    dag = CausalDAG.from_edges(
        edges=[
            ("temp_max", "load_peak_gw"),
            ("load_peak_gw", "price_mean"),
        ],
        node_names=["temp_max", "load_peak_gw", "price_mean"],
        lag_edges=[
            ("temp_max", "temp_max"),
            ("temp_max", "load_peak_gw"),
            ("load_peak_gw", "load_peak_gw"),
            ("load_peak_gw", "price_mean"),
            ("price_mean", "price_mean"),
        ],
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        estimator = CausalDAGEstimator(
            use_inverse_cdf=True,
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
                "temp_max": NormalOutput(),
                "load_peak_gw": GammaOutput(),
                "price_mean": StudentTOutput(),
            },
            scaling={
                "temp_max": "mean",
                "load_peak_gw": "mean",
                "price_mean": "mean",
            },
            num_feat_dynamic_real=1,
            lags_seq=[1, 2, 7, 14],
            lr=3e-3,
            patience=8,
            batch_size=64,
            num_batches_per_epoch=45,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=55,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/ercot",
            ),
        )
        predictor = estimator.train(train_ds, validation_data=val_ds)

        obs_fcsts = evaluate_observations(predictor, test_data, dag)

        # 2. Level-2 Interventional Heatwave Mediation: do(temp_max=100F) vs do(temp_max=70F)
        fcst_heatwave, fcst_mild = paired_forecasts(
            predictor,
            dag,
            test_data.input,
            {"temp_max": 100.0},
            {"temp_max": 70.0},
        )
        report_effect("Heatwave on peak load", fcst_heatwave, fcst_mild, 1)

        # Direct Load intervention + reverse invariance check (matched seed)
        fcst_hi_load, fcst_lo_load = paired_forecasts(
            predictor,
            dag,
            test_data.input,
            {"load_peak_gw": 18.5},
            {"load_peak_gw": 11.5},
        )
        report_effect("Peak load on price", fcst_hi_load, fcst_lo_load, 2)

        # Window-averaged sample trajectories for quantile fans across Summer 2018
        heatwave_load_samples = np.mean(
            [f.samples[:, :, 1] for f in fcst_heatwave], axis=0
        )
        mild_load_samples = np.mean(
            [f.samples[:, :, 1] for f in fcst_mild], axis=0
        )
        obs_load_median = np.median(
            np.mean([f.samples[:, :, 1] for f in obs_fcsts], axis=0), axis=0
        )
        heatwave_load = np.median(heatwave_load_samples, axis=0)
        mild_load = np.median(mild_load_samples, axis=0)

        heatwave_price = np.mean(
            [np.median(f.samples[:, :, 2], axis=0) for f in fcst_heatwave],
            axis=0,
        )
        mild_price = np.mean(
            [np.median(f.samples[:, :, 2], axis=0) for f in fcst_mild],
            axis=0,
        )

        price_hi_load = float(
            np.mean(
                [
                    np.median(f.samples[:, :, 2], axis=0).mean()
                    for f in fcst_hi_load
                ]
            )
        )
        price_lo_load = float(
            np.mean(
                [
                    np.median(f.samples[:, :, 2], axis=0).mean()
                    for f in fcst_lo_load
                ]
            )
        )
        temp_difference = float(
            np.mean(
                [
                    np.abs(fh.mean[:, 0] - fl.mean[:, 0]).mean()
                    for fh, fl in zip(fcst_hi_load, fcst_lo_load)
                ]
            )
        )

        # 3. Level-3 Pearl Counterfactual on Highest Observed Price-Spike Window
        best_idx = int(
            np.argmax(
                [
                    np.nanmax(lbl["target"][2])
                    if not np.isnan(lbl["target"]).any()
                    else -np.inf
                    for _, lbl in test_pairs
                ]
            )
        )
        spike_inp, spike_lbl = test_pairs[best_idx]
        spike_start_str = str(spike_lbl["start"].to_timestamp().date())
        spike_obs_load = spike_lbl["target"][1]
        spike_obs_vals = spike_lbl["target"][2]
        shaved_load = 0.80 * spike_obs_load

        spike_l2 = list(
            predictor.predict(
                do(
                    [spike_inp],
                    {"load_peak_gw": shaved_load},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        spike_l3 = list(
            predictor.predict(
                counterfactual(
                    [(spike_inp, spike_lbl)],
                    {"load_peak_gw": shaved_load},
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        spike_l3_check = list(
            predictor.predict(
                counterfactual(
                    [(spike_inp, spike_lbl)],
                    interventions=None,
                    prediction_length=prediction_length,
                    dag=dag,
                )
            )
        )[0]
        consistency_err = float(
            np.max(np.abs(spike_l3_check.mean - spike_lbl["target"].T))
        )

        spike_obs_price = pd.Series(
            spike_obs_vals, index=spike_l3.index.to_timestamp()
        )
        spike_l2_price = spike_l2.copy_dim(2).median
        spike_l3_price = spike_l3.copy_dim(2).median

    print(
        "\n--- Level-2 Heatwave Mediation: do(Temp=100F) vs do(Temp=70F) ---"
    )
    print(
        f"  Average of median peak loads: {heatwave_load.mean():.2f} GW vs {mild_load.mean():.2f} GW "
        f"(difference = {heatwave_load.mean() - mild_load.mean():+.2f} GW)"
    )
    print(
        f"  Day-14 Load:    {heatwave_load[-1]:.2f} GW vs {mild_load[-1]:.2f} GW "
        f"(difference = {heatwave_load[-1] - mild_load[-1]:+.2f} GW)"
    )
    print(
        f"  Med Price:      ${heatwave_price.mean():.2f} vs ${mild_price.mean():.2f}/MWh "
        f"(difference = {heatwave_price.mean() - mild_price.mean():+.2f} $/MWh)"
    )
    print(
        "\n--- Level-2 Direct Load Intervention: do(Load=18.5GW) vs do(Load=11.5GW) ---"
    )
    print(
        f"  Med Price:      ${price_hi_load:.2f} vs ${price_lo_load:.2f}/MWh "
        f"(Slope = {(price_hi_load - price_lo_load) / 7.0:+.2f} $/MWh per GW)"
    )
    print(
        f"  Mean absolute difference in sampled temp_max forecasts: {temp_difference:.4f}°F"
    )
    print(
        f"\n--- Level-3 Pearl Counterfactual on Spike Window ({spike_start_str}) ---"
    )
    print(f"  Counterfactual consistency max |err|: {consistency_err:.4f}")
    print(
        f"  Observed peak daily price:         ${spike_obs_vals.max():.2f}/MWh "
        f"(14d mean ${spike_obs_vals.mean():.2f})"
    )
    print(
        f"  Level-2 do(-20% load) peak price:  ${spike_l2_price.max():.2f}/MWh "
        f"(14d mean ${spike_l2_price.mean():.2f})"
    )
    print(
        f"  Level-3 CF (-20% load) peak price: ${spike_l3_price.max():.2f}/MWh "
        f"(14d mean ${spike_l3_price.mean():.2f})"
    )

    if args.output_plot is not None:
        plot_ercot_results(
            heatwave_load_samples=heatwave_load_samples,
            obs_load_median=obs_load_median,
            mild_load_samples=mild_load_samples,
            heatwave_price_median=heatwave_price,
            mild_price_median=mild_price,
            spike_start_str=spike_start_str,
            spike_obs_price=spike_obs_price,
            spike_l2_fcst=spike_l2,
            spike_l3_fcst=spike_l3,
            output_path=args.output_plot,
        )
        print(f"\nSaved plot to {args.output_plot}")


if __name__ == "__main__":
    main()

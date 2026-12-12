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
       GluonTS's ``SampleForecast.copy_dim()``.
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
from gluonts.dataset.repository import get_dataset
from gluonts.dataset.split import split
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

    max_shift = max(forecast_differences[ch] for ch in LOAD_CHANNELS)
    fig, (stress, gap, event, cooling) = panels(
        "How does electrical load affect oil temperature?",
        f"ETTh2   /   Average response across 20 windows and a closer look at the window starting {peak_date}.",
        f"Reverse check   /   Setting oil temperature to 45°C versus 5°C changed mean load forecasts by at most {max_shift:.3g} load units.",
    )
    hours = np.arange(1, len(obs_ot_median) + 1)
    heading(
        stress,
        "What if the load changes?",
        "Median and 90% band for the average across windows",
    )
    band(stress, hours, high_load_ot_samples, ORANGE, "1.5× load")
    band(stress, hours, low_load_ot_samples, BLUE, "0.5× load")
    stress.plot(
        hours, obs_ot_median, color=GRAY, ls=":", lw=2, label="No intervention"
    )
    legend(stress, columns=1, loc="upper left")
    stress.set_ylabel("Oil temperature (°C)")

    difference = high_load_ot_samples - low_load_ot_samples
    heading(
        gap,
        "How far apart are the scenarios?",
        f"Paired mean difference over 24 hours   {difference.mean():+.1f}°C",
    )
    gap.axhline(0, color=GRAY, lw=1)
    band(gap, hours, difference, ORANGE, "1.5× minus 0.5×")
    gap.set_ylabel("Temperature difference (°C)")
    legend(gap)

    heading(
        event,
        "What if load had been halved?",
        "Orange uses history only. Teal also uses the observed day.",
    )
    observed = peak_obs_ot.to_numpy()
    alternative = peak_l3_fcst.copy_dim(6)
    event_paths(event, observed, peak_l2_fcst.copy_dim(6), alternative)
    event.set_ylabel("Oil temperature (°C)")

    reduction = observed - alternative.median
    peak = reduction.argmax()
    heading(
        cooling,
        "When is the cooling largest?",
        f"Maximum modeled reduction   {reduction[peak]:.1f}°C at hour {peak + 1}",
    )
    cooling.bar(hours, reduction, color=TEAL, alpha=0.8)
    cooling.axhline(0, color=GRAY, lw=1)
    cooling.set_ylabel("Observed minus replay (°C)")
    for ax in (stress, gap, event, cooling):
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel("Hour of the 24-hour window")
    save(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Physical causal forecasting on GluonTS ett_small_1h."
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a four-panel matplotlib comparison plot (PNG).",
    )
    args = parser.parse_args()

    pl.seed_everything(42, workers=False)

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
            use_inverse_cdf=True,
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

        evaluate_observations(predictor, test_data, dag)

        # 2. Level-2 Proportional Load Overload (1.5x) vs Shedding (0.5x) on ETTh2
        #    Proportional scaling preserves each winding's signed power-flow direction.
        etth2_pairs = [
            (inp, lbl) for inp, lbl in test_pairs if inp["item_id"] == "ETTh2"
        ]
        etth2_inputs = [inp for inp, _ in etth2_pairs]
        etth2_obs_fcsts = list(predictor.predict(etth2_inputs))

        def loads(factor):
            return [
                {
                    ch: factor * label["target"][i]
                    for i, ch in enumerate(LOAD_CHANNELS)
                }
                for _, label in etth2_pairs
            ]

        fcst_high, fcst_low = paired_forecasts(
            predictor, dag, etth2_inputs, loads(1.5), loads(0.5)
        )
        report_effect("Load stress on oil temperature", fcst_high, fcst_low, 6)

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
        fcst_ot_hi, fcst_ot_lo = paired_forecasts(
            predictor,
            dag,
            etth2_inputs[:5],
            {"OT": 45.0},
            {"OT": 5.0},
            seed=123,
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

    print(
        "\n--- Level-2 Proportional Load Stress Test on ETTh2: do(1.5x) vs do(0.5x) ---"
    )
    print(
        f"  24h average of median oil temperatures: {high_load_ot.mean():.2f}°C vs {low_load_ot.mean():.2f}°C "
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

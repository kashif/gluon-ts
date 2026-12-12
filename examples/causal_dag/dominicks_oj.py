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
Real-World Retail Pricing Confounding on Dominick's Orange Juice Dataset:
Conditional DeepAR vs Temporal Causal DAG (`CausalDAGEstimator`).

Dataset:
    Dominick's Finer Foods weekly orange juice panel (83 Chicago stores x
    3 brands x 121 weeks = 28,947 observations, 11 store demographics),
    sourced from the public EconML mirror of the Rossi / Booth panel.

Real-World Causal DAG (per store-brand weekly series):
        feat_t (In-Store Ad Flyer, Bernoulli {0, 1})
         /   \\
        ▼     ▼
    price_t ─▶ logmove_t (Weekly Log Unit Sales, StudentT)
    (Gamma)

Confounding Mechanism:
    * When Dominick's features a brand in its weekly ad (`feat_t = 1`), it
      simultaneously discounts the price (`corr(price, feat) ≈ -0.34`).
    * Both the ad flyer and the price discount increase sales (`logmove_t`).
    * A conditional model `p(logmove_t | price_t, history)` that cannot
      observe future `feat_t` treats a low price as evidence of an ad flyer,
      systematically overstating the effect of a silent price cut
      (omitted-variable / Simpson-type confounding bias).
    * `CausalDAGEstimator` models all three nodes jointly with matched
      per-node distribution heads (`BernoulliOutput`, `GammaOutput`,
      `StudentTOutput`) and uses Pearl's `do()` operator to isolate:
        1. Modeled price response `do(price = p)`
        2. Interventional policy comparison (`do(feat, price)`).
"""

import argparse
from pathlib import Path
import tempfile
import urllib.request

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch

from evaluation import (
    evaluate_observations,
    paired_forecasts,
    report_effect,
)
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.repository import get_download_path
from gluonts.dataset.split import split
from gluonts.torch import CausalDAGEstimator, DeepAREstimator
from gluonts.torch.distributions import (
    BernoulliOutput,
    GammaOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    do,
)

OJ_DATA_URL = (
    "https://raw.githubusercontent.com/py-why/EconML/"
    "refs/heads/data/datasets/OrangeJuice/oj_large.csv"
)

DEMOGRAPHIC_COLS = [
    "AGE60",
    "EDUC",
    "ETHNIC",
    "INCOME",
    "HHLARGE",
    "WORKWOM",
    "HVAL150",
    "SSTRDIST",
    "SSTRVOL",
    "CPDIST5",
    "CPWVOL5",
]


def load_dominicks_oj_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    """
    Load Dominick's OJ panel CSV (downloading & caching under GluonTS's
    download directory if needed) and reindex every ``(store, brand)`` panel
    onto a uniform weekly ``DatetimeIndex`` suitable for ``PandasDataset``.
    """
    if csv_path is None:
        cache_dir = get_download_path() / "datasets" / "dominicks_oj"
        cache_dir.mkdir(parents=True, exist_ok=True)
        csv_path = cache_dir / "oj_large.csv"
        if not csv_path.exists():
            print(f"Downloading Dominick's OJ dataset to {csv_path} ...")
            urllib.request.urlretrieve(OJ_DATA_URL, csv_path)

    raw = pd.read_csv(csv_path)
    min_week = int(raw["week"].min())
    max_week = int(raw["week"].max())
    all_weeks = np.arange(min_week, max_week + 1)
    # Dominick's week 40 corresponds to June 14, 1990
    base_date = pd.Timestamp("1990-06-14")
    week_to_date = {
        int(w): base_date + pd.Timedelta(weeks=int(w - min_week))
        for w in all_weeks
    }

    frames = []
    for (store, brand), grp in raw.groupby(["store", "brand"], sort=True):
        item_id = f"store_{store}_{brand}"
        static_vals = grp.iloc[0][DEMOGRAPHIC_COLS]

        # Reindex onto uniform weekly grid (missing weeks remain NaN for
        # native masking by CausalDAGModel's AddObservedValuesIndicator).
        reindexed = grp.set_index("week").reindex(all_weeks)
        reindexed["item_id"] = item_id
        reindexed["brand"] = brand
        reindexed["date"] = [week_to_date[int(w)] for w in all_weeks]
        for col in DEMOGRAPHIC_COLS:
            reindexed[col] = float(static_vals[col])

        # Forward/back-fill price only in a separate helper column so
        # conditional DeepAR's feat_dynamic_real has no NaNs.
        reindexed["price_filled"] = (
            reindexed["price"].ffill().bfill().astype(np.float32)
        )
        frames.append(reindexed.reset_index(drop=True))

    panel = pd.concat(frames, ignore_index=True)
    panel["brand"] = panel["brand"].astype("category")
    for col in ["feat", "price", "logmove"]:
        panel[col] = panel[col].astype(np.float32)
    return panel


def compute_econometric_benchmarks(df: pd.DataFrame):
    """
    Compute per-brand unadjusted vs feat-adjusted OLS slopes of log-sales
    on price as econometric reference points.
    """
    benchmarks = {}
    for brand, grp in df.dropna(subset=["feat", "price", "logmove"]).groupby(
        "brand", observed=True
    ):
        p = grp["price"].to_numpy()
        f = grp["feat"].to_numpy()
        y = grp["logmove"].to_numpy()
        unadj_slope = float(np.polyfit(p, y, 1)[0])
        X = np.column_stack([np.ones_like(p), p, f])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        benchmarks[str(brand)] = {
            "mean_price": float(p.mean()),
            "unadj_slope": unadj_slope,
            "adj_slope": float(beta[1]),
            "corr_price_feat": float(np.corrcoef(p, f)[0, 1]),
        }
    return benchmarks


def plot_dominicks_oj_results(
    panel: pd.DataFrame,
    benchmarks: dict,
    deepar_slopes: dict,
    causal_slopes: dict,
    policy_sales: dict,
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

    fig, (sales, adjusted, models, policies) = panels(
        "How much of a promotion comes from the price cut?",
        "Dominick’s orange juice   /   Chicago stores often advertise and discount the same product in the same week.",
        "The policy panel compares geometric mean unit sales with a regular price of USD 2.50 and no ad. The discount price is USD 1.70.",
    )
    mm = panel.loc[panel["brand"] == "minute.maid"].dropna(
        subset=["feat", "price", "logmove"]
    )
    heading(
        sales,
        "How do advertised weeks differ?",
        "Minute Maid   /   Observed price and weekly log sales",
    )
    for flag, color, label in [(0, BLUE, "No ad"), (1, ORANGE, "In flyer")]:
        group = mm[mm["feat"] == flag]
        x, y = group["price"], group["logmove"]
        sales.scatter(x, y, color=color, s=6, edgecolors="none", alpha=0.08)
        slope, intercept = np.polyfit(x, y, 1)
        span = np.percentile(x, [3, 97])
        sales.plot(
            span, slope * span + intercept, color=color, lw=2.7, label=label
        )
    sales.set(xlabel="Price (USD)", ylabel="Log of weekly sales")
    legend(sales, loc="upper right")

    brands = ["dominicks", "minute.maid", "tropicana"]
    labels = ["Dominick’s", "Minute Maid", "Tropicana"]
    heading(
        adjusted,
        "Does adjusting for ads change the slope?",
        "Linear fits to the same observed sales",
    )
    heading(
        models,
        "How sensitive are predicted sales?",
        "Model slopes from two prices USD 0.80 apart",
    )
    for ax, first, second, names in [
        (
            adjusted,
            [benchmarks[b]["unadj_slope"] for b in brands],
            [benchmarks[b]["adj_slope"] for b in brands],
            ("Price only", "With ad control"),
        ),
        (
            models,
            [deepar_slopes[b] for b in brands],
            [causal_slopes[b] for b in brands],
            ("Conditional DeepAR", "Causal DAG"),
        ),
    ]:
        y = np.arange(len(brands))
        ax.grid(False, axis="y")
        ax.grid(axis="x", color="#DFE7EC")
        ax.hlines(y, first, second, color="#A5B5C5", lw=3)
        for data, label, color, marker in [
            (first, names[0], ORANGE, "o"),
            (second, names[1], BLUE, "D"),
        ]:
            ax.scatter(
                data,
                y,
                s=70,
                marker=marker,
                label=label,
                color=color,
                zorder=3,
            )
        ax.set(
            yticks=y,
            yticklabels=labels,
            ylim=(2.5, -1),
            xlabel="Change in log sales per dollar",
        )
        legend(ax, loc="upper center")
    left = min(adjusted.get_xlim()[0], models.get_xlim()[0])
    for ax in (adjusted, models):
        ax.set_xlim(left, 0)

    heading(
        policies,
        "Which policy lifts Minute Maid sales?",
        "Simulated change from regular price and no ad",
    )
    log_sales = np.array(list(policy_sales.values()))
    lifts = 100 * np.expm1(log_sales[1:] - log_sales[0])
    labels = ["Discount only", "Ad only", "Ad, price varies", "Ad + discount"]
    bars = policies.barh(
        labels, lifts, color=[BLUE, ORANGE, GRAY, TEAL], height=0.6
    )
    policies.bar_label(
        bars,
        labels=[f"{v:+.0f}%" for v in lifts],
        padding=5,
        weight="bold",
        color=INK,
        fontsize=10.5,
    )
    policies.grid(False, axis="y")
    policies.invert_yaxis()
    policies.margins(x=0.23)
    policies.set_xlabel("Change in geometric mean sales (%)")
    save(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-world causal forecasting on Dominick's Orange Juice."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional local path to oj_large.csv (downloads automatically if omitted).",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Optional path to save a four-panel matplotlib comparison plot (PNG).",
    )
    args = parser.parse_args()

    pl.seed_everything(42)

    prediction_length = 4
    context_length = 24
    freq = "1W"

    panel = load_dominicks_oj_dataframe(args.csv_path)
    benchmarks = compute_econometric_benchmarks(panel)

    # ------------------------------------------------------------------
    # Build GluonTS PandasDatasets natively from the long DataFrame
    # ------------------------------------------------------------------
    static_cols = ["brand"] + DEMOGRAPHIC_COLS

    causal_ds = PandasDataset.from_long_dataframe(
        panel,
        item_id="item_id",
        timestamp="date",
        target=["feat", "price", "logmove"],
        static_feature_columns=static_cols,
        freq=freq,
    )
    cond_ds = PandasDataset.from_long_dataframe(
        panel,
        item_id="item_id",
        timestamp="date",
        target="logmove",
        feat_dynamic_real=["price_filled"],
        static_feature_columns=static_cols,
        freq=freq,
    )

    # Use GluonTS's split() API for train/test splits
    causal_train, causal_test_tmpl = split(
        causal_ds, offset=-prediction_length
    )
    test_data = causal_test_tmpl.generate_instances(
        prediction_length=prediction_length
    )
    causal_test_inputs = list(test_data.input)

    cond_train, cond_test_tmpl = split(cond_ds, offset=-prediction_length)
    cond_test_inputs = [
        inp
        for inp, _ in cond_test_tmpl.generate_instances(
            prediction_length=prediction_length
        )
    ]

    # Map each test entry to its brand for per-brand elasticity evaluation
    brand_of_item = (
        panel[["item_id", "brand"]]
        .drop_duplicates()
        .set_index("item_id")["brand"]
        .astype(str)
        .to_dict()
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        # ------------------------------------------------------------------
        # 1. Conditional DeepAR baseline (price only; future feat unobserved)
        # ------------------------------------------------------------------
        deepar = DeepAREstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=context_length,
            num_feat_dynamic_real=cond_ds.num_feat_dynamic_real,
            num_feat_static_cat=cond_ds.num_feat_static_cat,
            num_feat_static_real=cond_ds.num_feat_static_real,
            cardinality=cond_ds.static_cardinalities.astype(int).tolist(),
            lags_seq=[1, 2, 3, 4],
            distr_output=StudentTOutput(),
            lr=3e-3,
            batch_size=64,
            num_batches_per_epoch=40,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=25,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/deepar",
            ),
        )
        deepar_predictor = deepar.train(cond_train)

        # ------------------------------------------------------------------
        # 2. CausalDAGEstimator (feat -> price -> logmove, feat -> logmove)
        #    using matched per-node distribution heads:
        #      feat:    BernoulliOutput (binary in-store ad)
        #      price:   GammaOutput     (positive retail price)
        #      logmove: StudentTOutput  (heavy-tailed log sales)
        # ------------------------------------------------------------------
        dag = CausalDAG.from_edges(
            edges=[
                ("feat", "price"),
                ("feat", "logmove"),
                ("price", "logmove"),
            ],
            node_names=["feat", "price", "logmove"],
        )
        causal_estimator = CausalDAGEstimator(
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
                "feat": BernoulliOutput(),
                "price": GammaOutput(),
                "logmove": StudentTOutput(),
            },
            scaling={"feat": None, "price": "mean", "logmove": "mean"},
            num_feat_static_cat=causal_ds.num_feat_static_cat,
            num_feat_static_real=causal_ds.num_feat_static_real,
            cardinality=causal_ds.static_cardinalities.astype(int).tolist(),
            lags_seq=[1, 2, 3, 4],
            lr=3e-3,
            batch_size=64,
            num_batches_per_epoch=40,
            num_parallel_samples=100,
            trainer_kwargs=dict(
                max_epochs=30,
                enable_progress_bar=False,
                logger=False,
                default_root_dir=f"{tmp_dir}/causal_dag",
            ),
        )
        causal_predictor = causal_estimator.train(causal_train)

        evaluate_observations(causal_predictor, test_data, dag)

        # ------------------------------------------------------------------
        # Evaluate per-brand price elasticity: delta_p = +/- 0.40 around mean
        # ------------------------------------------------------------------
        delta_p = 0.40
        deepar_slopes = {}
        causal_slopes = {}

        for brand in ["dominicks", "minute.maid", "tropicana"]:
            p_mean = benchmarks[brand]["mean_price"]
            p_low = max(0.5, p_mean - delta_p)
            p_high = p_mean + delta_p

            # Conditional DeepAR test entries for this brand
            brand_cond = [
                e
                for e in cond_test_inputs
                if brand_of_item[e["item_id"]] == brand
            ]

            def set_cond_price(entries, val):
                out = []
                for e in entries:
                    ec = e.copy()
                    fdr = np.asarray(ec["feat_dynamic_real"]).copy()
                    fdr[0, -prediction_length:] = val
                    ec["feat_dynamic_real"] = fdr
                    out.append(ec)
                return out

            da_hi = list(
                deepar_predictor.predict(set_cond_price(brand_cond, p_high))
            )
            da_lo = list(
                deepar_predictor.predict(set_cond_price(brand_cond, p_low))
            )
            deepar_slopes[brand] = float(
                np.mean(
                    [
                        fh.mean.mean() - fl.mean.mean()
                        for fh, fl in zip(da_hi, da_lo)
                    ]
                )
                / (p_high - p_low)
            )

            # CausalDAGEstimator do(price = p) for this brand
            brand_mv = [
                e
                for e in causal_test_inputs
                if brand_of_item[e["item_id"]] == brand
            ]
            cd_hi, cd_lo = paired_forecasts(
                causal_predictor,
                dag,
                brand_mv,
                {"price": p_high},
                {"price": p_low},
            )
            report_effect(f"{brand} price on log sales", cd_hi, cd_lo, 2)
            causal_slopes[brand] = float(
                np.mean(
                    [
                        fh.mean[:, 2].mean() - fl.mean[:, 2].mean()
                        for fh, fl in zip(cd_hi, cd_lo)
                    ]
                )
                / (p_high - p_low)
            )

        # ------------------------------------------------------------------
        # Policy decomposition on Minute Maid using joint & single do()
        # ------------------------------------------------------------------
        mm_mv = [
            e
            for e in causal_test_inputs
            if brand_of_item[e["item_id"]] == "minute.maid"
        ]
        p_reg = 2.50
        p_disc = 1.70

        def mean_logsales(interventions):
            torch.manual_seed(77)
            fcsts = list(
                causal_predictor.predict(
                    do(
                        mm_mv,
                        interventions,
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
            return float(np.mean([f.mean[:, 2].mean() for f in fcsts]))

        policy_sales = {
            f"No Ad, Regular (p={p_reg:.2f})": mean_logsales(
                {"feat": 0.0, "price": p_reg}
            ),
            f"Silent Discount (feat=0, p={p_disc:.2f})": mean_logsales(
                {"feat": 0.0, "price": p_disc}
            ),
            f"Ad Only (feat=1, p={p_reg:.2f})": mean_logsales(
                {"feat": 1.0, "price": p_reg}
            ),
            "Natural Featured Promo do(feat=1)": mean_logsales({"feat": 1.0}),
            f"Ad + Discount (feat=1, p={p_disc:.2f})": mean_logsales(
                {"feat": 1.0, "price": p_disc}
            ),
        }

    print(
        "\n=== Dominick's Orange Juice (249 store-brand series, 121 weeks) ==="
    )
    print(
        f"{'Brand':12s} | {'Unadj OLS':>10s} | {'DeepAR':>10s} | "
        f"{'Adj OLS':>10s} | {'CausalDAG':>10s} | {'corr(p,feat)':>12s}"
    )
    print("-" * 78)
    for b in ["dominicks", "minute.maid", "tropicana"]:
        bm = benchmarks[b]
        print(
            f"{b:12s} | {bm['unadj_slope']:+10.3f} | {deepar_slopes[b]:+10.3f} | "
            f"{bm['adj_slope']:+10.3f} | {causal_slopes[b]:+10.3f} | "
            f"{bm['corr_price_feat']:+12.3f}"
        )

    print("\n=== Minute Maid Interventional Policy Comparison (logmove) ===")
    for name, val in policy_sales.items():
        print(
            f"  {name:42s}: {val:.3f}  (geometric mean {np.exp(val):,.0f} units/wk)"
        )

    if args.output_plot is not None:
        plot_dominicks_oj_results(
            panel=panel,
            benchmarks=benchmarks,
            deepar_slopes=deepar_slopes,
            causal_slopes=causal_slopes,
            policy_sales=policy_sales,
            output_path=args.output_plot,
        )
        print(f"\nSaved plot to {args.output_plot}")


if __name__ == "__main__":
    main()

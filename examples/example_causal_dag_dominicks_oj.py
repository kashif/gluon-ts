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
        1. Unconfounded price elasticity `do(price = p)`
        2. Counterfactual policy decomposition (`do(feat, price)`).
"""

import argparse
from pathlib import Path
import tempfile
import urllib.request

import lightning.pytorch as pl
import numpy as np
import pandas as pd

from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.repository import get_download_path
from gluonts.dataset.split import split
from gluonts.evaluation import (
    MultivariateEvaluator,
    make_evaluation_predictions,
)
from gluonts.torch import CausalDAGEstimator, DeepAREstimator
from gluonts.torch.distributions import (
    BernoulliOutput,
    GammaOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    CausalTransformerConfig,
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
        unadj_slope = float(np.cov(p, y)[0, 1] / np.var(p))
        X = np.column_stack([np.ones_like(p), p, f])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        benchmarks[str(brand)] = {
            "mean_price": float(p.mean()),
            "unadj_slope": unadj_slope,
            "adj_slope": float(beta[1]),
            "feat_effect": float(beta[2]),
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
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), dpi=150)

    # ------------------------------------------------------------------
    # Panel 1: Real Confounding in Minute Maid (Dominick's OJ)
    # ------------------------------------------------------------------
    ax = axes[0]
    mm = panel[panel["brand"] == "minute.maid"].dropna(
        subset=["feat", "price", "logmove"]
    )
    no_ad = mm[mm["feat"] == 0]
    with_ad = mm[mm["feat"] == 1]

    ax.scatter(
        no_ad["price"][::4],
        no_ad["logmove"][::4],
        color="#1f77b4",
        alpha=0.25,
        s=12,
        label="No Ad (feat = 0)",
    )
    ax.scatter(
        with_ad["price"][::2],
        with_ad["logmove"][::2],
        color="#ff7f0e",
        alpha=0.35,
        s=14,
        label="In-Store Ad (feat = 1)",
    )

    xg = np.linspace(
        mm["price"].quantile(0.02), mm["price"].quantile(0.98), 60
    )
    s_pool, b_pool = np.polyfit(mm["price"], mm["logmove"], 1)
    ax.plot(
        xg,
        s_pool * xg + b_pool,
        color="#d62728",
        linestyle="--",
        linewidth=2.3,
        label=f"Pooled OLS: {s_pool:+.2f} (confounded)",
    )

    for sub, color, tag in [
        (no_ad, "#1f77b4", "feat=0"),
        (with_ad, "#d95f02", "feat=1"),
    ]:
        s_i, b_i = np.polyfit(sub["price"], sub["logmove"], 1)
        x_i = np.linspace(
            sub["price"].quantile(0.05), sub["price"].quantile(0.95), 40
        )
        ax.plot(
            x_i,
            s_i * x_i + b_i,
            color=color,
            linewidth=2.1,
            label=f"{tag} OLS: {s_i:+.2f}",
        )

    ax.set_title("1. Dominick's OJ (Minute Maid): Ad Confounding", fontsize=11)
    ax.set_xlabel("Weekly Retail Price")
    ax.set_ylabel("Weekly Log Unit Sales (logmove)")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel 2: Per-Brand Price Slope (Confounded vs Unconfounded)
    # ------------------------------------------------------------------
    ax = axes[1]
    brands = ["dominicks", "minute.maid", "tropicana"]
    labels = ["Dominick's", "Minute Maid", "Tropicana"]
    x = np.arange(len(brands))
    w = 0.20

    unadj_vals = [benchmarks[b]["unadj_slope"] for b in brands]
    adj_vals = [benchmarks[b]["adj_slope"] for b in brands]
    da_vals = [deepar_slopes[b] for b in brands]
    cd_vals = [causal_slopes[b] for b in brands]

    ax.bar(
        x - 1.5 * w,
        unadj_vals,
        w,
        color="#f4a582",
        edgecolor="#b2182b",
        label="Unadjusted OLS (ignores feat)",
    )
    ax.bar(
        x - 0.5 * w,
        da_vals,
        w,
        color="#d62728",
        label="Conditional DeepAR (price only)",
    )
    ax.bar(
        x + 0.5 * w,
        adj_vals,
        w,
        color="#92c5de",
        edgecolor="#2166ac",
        label="Adjusted OLS (controls feat)",
    )
    ax.bar(
        x + 1.5 * w,
        cd_vals,
        w,
        color="#1f77b4",
        label="CausalDAGEstimator do(price)",
    )
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("d(logmove) / d(price)")
    ax.set_title("2. Price Sensitivity Across Brands", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel 3: Counterfactual Policy Decomposition via Joint do()
    # ------------------------------------------------------------------
    ax = axes[2]
    policy_names = list(policy_sales.keys())
    policy_vals = [policy_sales[k] for k in policy_names]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    bars = ax.barh(
        range(len(policy_names)),
        policy_vals,
        color=colors[: len(policy_names)],
        alpha=0.88,
    )
    ax.set_yticks(range(len(policy_names)))
    ax.set_yticklabels(policy_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Predicted Weekly Log Sales (logmove)")
    ax.set_title("3. CausalDAG What-If Policy Decomposition", fontsize=11)
    ax.set_xlim(min(policy_vals) - 0.4, max(policy_vals) + 0.5)
    for bar, val in zip(bars, policy_vals):
        ax.text(
            val + 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            fontsize=8.5,
        )
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Real-World Retail Causal Forecasting on Dominick's Orange Juice (83 Stores, 3 Brands)",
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
        help="Optional path to save a 3-panel matplotlib comparison plot (PNG).",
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
    causal_test_inputs = [
        inp
        for inp, _ in causal_test_tmpl.generate_instances(
            prediction_length=prediction_length
        )
    ]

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
            freq=freq,
            prediction_length=prediction_length,
            context_length=context_length,
            dag=dag,
            backbone=CausalTransformerConfig(
                d_model=48,
                nhead=4,
                num_layers=2,
                dim_feedforward=96,
                dropout=0.1,
            ),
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

        # Standard observational evaluation via GluonTS MultivariateEvaluator
        obs_fcsts, obs_tss = make_evaluation_predictions(
            dataset=causal_ds, predictor=causal_predictor, num_samples=100
        )
        agg_metrics, _ = MultivariateEvaluator()(
            list(obs_tss), list(obs_fcsts)
        )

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
            cd_hi = list(
                causal_predictor.predict(
                    do(
                        brand_mv,
                        {"price": p_high},
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
            cd_lo = list(
                causal_predictor.predict(
                    do(
                        brand_mv,
                        {"price": p_low},
                        prediction_length=prediction_length,
                        dag=dag,
                    )
                )
            )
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
        f"Observational Multivariate CRPS: {agg_metrics['mean_wQuantileLoss']:.4f}\n"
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

    print(
        "\n=== Minute Maid Counterfactual Policy Decomposition (logmove) ==="
    )
    for name, val in policy_sales.items():
        print(f"  {name:42s}: {val:.3f}  (~{np.exp(val):,.0f} units/wk)")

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

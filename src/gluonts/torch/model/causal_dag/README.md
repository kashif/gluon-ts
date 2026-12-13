# Temporal Causal DAG Forecasting (`CausalDAGEstimator`)

`CausalDAGEstimator` is a PyTorch Lightning GluonTS model for **probabilistic interventional ("what-if") time series forecasting** over a $K$-node temporal Structural Causal Model (SCM), combining a decoder-only **Causal Transformer** (with RoPE and KV-caching) and **per-node probabilistic distribution heads**.

---

## Why Conditional Models Fail at "What-If" Forecasting (Simpson's Paradox)

A common mistake when answering what happens to sales $Y_t$ if we set price $C_t = c$ is to train a standard conditional forecaster $p(Y_t \mid Y_{<t}, C_{\le t})$ (e.g., `DeepAREstimator` with price passed as `feat_dynamic_real`) and simply plug in a counterfactual future price trajectory $C_{T:T+H} = c$.

When there is a **time-varying confounder** $Z_t$ — such as underlying demand pressure, weather, or market heat — that influences **both** the control action and the target:

```
          Z_t (Demand Pressure / Temperature — unknown in the future)
         /   \
        ▼     ▼
  C_t (Price) ─▶ Y_t (Sales)
```

* Historically, retailers raise prices $C_t$ when demand $Z_t$ is high ($Z_t \to C_t$, positive correlation), and high demand drives high sales ($Z_t \to Y_t$, positive).
* In the synthetic example, higher prices reduce sales at fixed demand and history.
* The price-only forecaster can use a high price as evidence of strong demand through the backdoor path $C_t \leftarrow Z_t \to Y_t$. The causal model observes demand during training and simulates it during forecasting.

For a linear illustration, suppose sales have price coefficient $\beta < 0$,
demand coefficient $\gamma > 0$, and a residual uncorrelated with price at
fixed history $\mathcal H$. The regression slope when demand is omitted is

$$
b_{\mathrm{price}} = \beta + \gamma
\frac{\mathrm{Cov}(Z_t,C_t\mid\mathcal H)}
{\mathrm{Var}(C_t\mid\mathcal H)}.
$$

The second term can reverse the sign of the association. This illustration
does not impose linearity on the Transformer or its structural heads.
With feedback from past outcomes to future actions, conditioning on later
actions can also reveal information about earlier outcomes.

---

## How `CausalDAGModel` Solves This (Pearl's `do()` + Monte Carlo G-Formula)

Instead of modeling only $p(Y_t \mid C_{\le t})$, `CausalDAGModel` models the **full joint distribution** of all $K$ endogenous variables $X_t = (X_{t,0}, \dots, X_{t,K-1})$ factorized along the topological order $\pi$ of the contemporaneous DAG $G$:

$$
p(X_t \mid X_{<t}, \text{cov}_{\le t}) = \prod_{j \in \pi} p_j\!\left(X_{t,j} \,\middle|\, h_{t,j}(X_{<t}, \text{cov}_{\le t}),\; X_{t,\mathrm{Pa}_G(j)}\right)
$$

```
                 ┌─────────────────────────────────────────────────────────────┐
                 │  Per-Node Structural Heads  (topological order j ∈ π)       │
                 │  Each head:  [h_{t,j}, X_{t,Pa(j)}] ─▶ MLP + Parent Skip    │
                 │                       ─▶ DistributionOutput_j (params_j)    │
                 │                                                             │
                 │   X_{t,0} (e.g. Demand: NormalOutput)                       │
                 │      ▲          │                 │                         │
                 │      │   parent │                 │ parent                  │
                 │   head 0        ▼                 ▼                         │
                 │      ▲     X_{t,1} (Price) ──▶ X_{t,2} (Sales)              │
                 │      │      ▲  (Gamma)          ▲  (StudentT / NegBin)      │
                 │      │      │                   │                           │
                 │      │   head 1              head 2                         │
                 │      │      ▲                   ▲                           │
                 │      │      │  Inference modes: │                           │
                 │      │      │   • Level 1: sample ~ p_j(· | h, Pa)          │
                 │      │      │   • Level 2: do(X_{t,j} = v) clamps node j    │
                 │      │      │   • Level 3: abduct u = F(X^obs), predict     │
                 │      │      │              via F^{-1}(u) under do()         │
                 └──────┴──────┴─────────┬─────────┴───────────────────────────┘
                                         │ h_{t,j}  (shared or per-node masked
                                         │           when lag_edges is set)
                       ┌───────────────────────────────────────┐
       KV Cache ◀─────▶│    CausalTransformer  (Pre-Norm)      │
     (autoregressive)  │   Causal Self-Attention + RoPE + FFN  │
                       └───────────────────────────────────────┘
                                         ▲
                [scaled inputs X_{t-L}, log_loc, log_scale, time_feat, static_feat]
                (one stream per distinct lag-parent set when lag_edges is set)
```

### Training (Parallel Teacher Forcing)
With the `CausalTransformer`, training runs in **parallel across all time steps** using causal self-attention and sums the per-node losses. By default each node contributes its mean negative log-likelihood over valid time steps. Output-specific losses and node weights can change this objective. Each node $j$ has its own structural head and `DistributionOutput` suited to its data type:

| Variable Type | Example | Recommended `DistributionOutput` | Recommended `scaling` |
| --- | --- | --- | --- |
| Unbounded continuous | Demand index, temperature | `NormalOutput()` / `StudentTOutput()` | `"std"` |
| Positive continuous | Price, spend | `GammaOutput()` | `"mean"` |
| Binary action / indicator | Promotion on/off (`{0, 1}`) | `BernoulliOutput()` | `None` |
| Non-negative counts | Unit sales, clicks | `NegativeBinomialOutput()` / `PoissonOutput()` | `"mean"` or `None` |

A training term requires an observed child and all its contemporaneous
parents. Missing entries receive support values for teacher forcing. This is
an approximation for later lags. The model does not integrate over all
possible missing histories. A child with an observed parent can still be
scored when that parent's own conditional term is missing.

`node_loss_weights` controls the training objective. Weights must be finite
and nonnegative, and at least one must be positive. For a fully observed
future, `model.log_prob` sums the conditional log densities of **all** nodes,
independent of training weights and any beta weighting on the output heads.

### Inference: All Three Levels of Pearl's Causal Hierarchy

The user supplies the graph. Without `lag_edges`, every node can use every
node's history. With `lag_edges`, list the permitted source–destination
pairs, including self-history where needed. The same graph applies across
all input offsets and historical tokens.

Causal interpretation requires a valid graph, adequate adjustment for
confounding, support for the intervention and stable mechanisms at nodes
left untouched. Replay further assumes each node retains its latent
conditional rank under intervention. Observational fit alone cannot
establish this cross-scenario assumption.

Nodes with identical lag parents share a Transformer stream while retaining
separate distribution heads. For example, ETT needs two streams for seven
nodes. This changes the input projection for graphs with repeated masks, so
retrain those models before loading the new architecture.

Each layer stores the context keys and values once per item and stream.
Parallel trajectories share that prefix and have separate buffers for
generated tokens. Counterfactuals reuse the context portion of the factual
pass. Factual future keys and values are excluded from decoding.

At each forecast step $k = 0, \dots, H-1$, the model steps the causal transformer forward (with KV caching) and traverses nodes $j \in \pi$ in topological order:

1. **Level 1 — Observational** (`predictor.predict(test_dataset)`): `future_interventions` is omitted (all-`NaN`), so every node is sampled naturally from $p_j(\cdot \mid h_{T+k, j}, X_{T+k, \mathrm{Pa}_G(j)})$.
2. **Level 2 — Interventional (`do`)** (`predictor.predict(do(test_dataset, ...))`): any finite entry `future_interventions[k, j] = v` **cuts incoming edges** into node $j$ at step $k$, clamps $X_{T+k, j} = v$, and propagates the causal effect to contemporaneous descendants and future time steps using fresh Monte Carlo noise. In the confounded pricing example, `do(price = c)` samples future demand $Z_{T+k}$ naturally, breaks $Z_{T+k} \to C_{T+k}$, and evaluates $Y_{T+k}$ given $(Z_{T+k}, C_{T+k} = c)$ — computing Pearl's **backdoor adjustment / Robins' g-formula**.
3. **Level 3 — Counterfactual** (`predictor.predict(counterfactual(test_pairs, ...))`) asks what sales would have been during a particular observed week if the price had been different.

#### Abduction

The model uses teacher forcing to process the history and observed forecast
horizon together in one parallel pass.

```math
\left(X_{\mathrm{past}},\; X_{\mathrm{future}}^{\mathrm{obs}}\right)
```

For a continuous node, the factual conditional CDF (`cdf`) gives the latent
quantile at each time step.

```math
u_{T+k,j} = F_{T+k,j}^{\mathrm{obs}}\left(X_{T+k,j}^{\mathrm{obs}}\right)
```

For an observed integer value $x$ from a Bernoulli, Poisson or negative
binomial head, the model samples a quantile within the corresponding
probability mass.

```math
u \sim \mathrm{Uniform}\left(F(x-1), F(x)\right)
```

Missing factual entries receive fresh uniform draws between zero and one.

#### Action and prediction

The model clamps intervened nodes via `do()`. For each remaining node, it
applies the inverse conditional CDF (`icdf`) under the new history and parent
values while keeping the abducted quantile fixed.

```math
X_{T+k,j}^{\mathrm{cf}} = \left(F_{T+k,j}^{\mathrm{cf}}\right)^{-1}\left(u_{T+k,j}\right)
```

Without an intervention, replay should reproduce a fully observed trajectory
up to numerical precision.

---

## Quickstart

For a complete runnable example, start with [synthetic retail](../../../../../examples/causal_dag/simpsons_paradox.py).
The following snippet assumes an hourly multivariate GluonTS dataset named
`dataset` with target rows ordered as demand, price, and sales.

```python
from gluonts.dataset.split import split
from gluonts.ev.metrics import MAE, MASE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.torch.distributions import (
    GammaOutput,
    NormalOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    CausalDAGEstimator,
    counterfactual,
    do,
)

# 1. Split a standard multivariate GluonTS dataset (target shape: (K, T))
train_ds, test_template = split(dataset, offset=-12)
test_data = test_template.generate_instances(prediction_length=12)

# 2. Define the temporal causal DAG (contemporaneous + optional lagged edges)
dag = CausalDAG.from_edges(
    edges=[("demand", "price"), ("demand", "sales"), ("price", "sales")],
    node_names=["demand", "price", "sales"],
    lag_edges=[
        ("demand", "demand"),
        ("demand", "price"),
        ("demand", "sales"),
        ("price", "sales"),
        ("sales", "sales"),
    ],
)

# 3. Configure per-node distribution heads and scaling
estimator = CausalDAGEstimator(
    freq="1h",
    prediction_length=12,
    context_length=24,
    dag=dag,
    d_model=64,
    nhead=4,
    num_layers=2,
    distr_outputs={
        "demand": NormalOutput(),
        "price": GammaOutput(),
        "sales": StudentTOutput(),
    },
    scaling={"demand": "std", "price": "mean", "sales": "mean"},
)

# 4. Train
predictor = estimator.train(train_ds)

# 5. Level 1 — Standard observational forecast & evaluation
obs_forecasts = list(predictor.predict(test_data.input))
metrics_df = evaluate_forecasts(
    obs_forecasts,
    test_data=test_data,
    metrics=[MAE(), MASE(), MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.5, 0.9])],
    axis=(0, 2),  # per-node metrics (use axis=None for aggregate)
)

# 6. Level 2 — Interventional "what-if" forecast using Pearl's do()
high_price_forecasts = list(
    predictor.predict(do(test_data.input, {"price": 20.0}, prediction_length=12, dag=dag))
)
low_price_forecasts = list(
    predictor.predict(do(test_data.input, {"price": 10.0}, prediction_length=12, dag=dag))
)

# 7. Level 3 — Model-based counterfactual (Abduction -> Action -> Prediction)
# Accepts TestData (input, label) pairs from split() or full series of length T + H
cf_forecasts = list(
    predictor.predict(
        counterfactual(
            test_data,
            {"price": 10.0},
            prediction_length=12,
            dag=dag,
        )
    )
)
```

The two price forecasts above use independent draws. The example scripts pair draws for effect estimation as described below.

For datasets with separate 1D fields (e.g., `"control"` and `"target"` keys), use `StackCausalFields(fields=["control", "target"])` together with `CausalDAG.control_target()`.

---

## Context and seasonal inputs

The default Transformer reads the context one observation at a time.
To predict step $t$, the latest token contains values from step $t-1$.
Attention can read earlier tokens in the window. Omitting `lags_seq`,
passing `[]`, or passing `[1]` all use this direct input. The estimator
still uses `freq` to select calendar features.

For monthly observations and a six-month context, `lags_seq=[12]` also
supplies the value from a year before each prediction step. The loader
requests 17 observations to form six tokens. A short window can therefore
use annual information without attending over the full year.

To reproduce PyTorch DeepAR's frequency-based selection, use the shared
GluonTS helper and pass its output to the estimator.

```python
from gluonts.time_feature import get_lags_for_frequency

freq = "1h"
estimator = CausalDAGEstimator(
    freq=freq,
    prediction_length=12,
    context_length=24,
    dag=dag,
    lags_seq=get_lags_for_frequency(freq),
)
```

The helper includes nearby steps and seasonal offsets even when they fall
inside the context. For hourly data, the largest default offset is 721.
A 24-step context then requests 744 rows. For a smaller input, try
`lags_seq=[24, 168]` for daily and weekly cycles. Compare choices on
validation windows. The model always includes the previous observation and
deduplicates extra offsets. The graph's `lag_edges` separately restrict
which variables can supply this historical information.

When loading weights trained with the former frequency-based default,
pass the original frequency offsets explicitly to match the input width.

---

## Practical Causal Modeling Guidance

1. **Check treatment overlap.** Removing calendar features cannot create missing treatment variation. For example, a SNAP schedule determined by the calendar limits which comparisons the data can identify.
2. **Specify temporal paths explicitly.** Excluding one reverse edge does not rule out indirect paths through other variables. Check the graph across time as well as within each step.
3. **Match the time scale to the mechanism.** ERCOT models daily peak demand and daily average prices. These results do not identify hourly price responses.
4. **Use distributions with the right support.** Bernoulli and count heads operate on discrete data. Quantile sampling needs an inverse CDF, and counterfactuals also need a CDF. Discrete posterior draws use the probability mass of the observed count. Extremely small tail masses may still be unresolvable at machine precision.
5. **Respect the lead time.** With a forecast gap, provide the same `lead_time` to the estimator and the full-series `counterfactual` helper. Interventions cover the forecast horizon after the gap.

---

## Examples & Real-World Benchmarks

See the [example guide](../../../../../examples/causal_dag/README.md) for data
requirements and commands to reproduce all six plots.

The table reports one training run. Real-world interventions depend on the
assumed DAG and fitted mechanisms. Only the simulated retail example has
known causal effects for comparison.

All five scripts call GluonTS `evaluate_forecasts` for overall and per-node
MAE and MASE of the predictive median, plus weighted quantile loss averaged over levels 0.1, 0.5 and 0.9.
MAE combines different physical units in the overall row, so use per-node
MAE for interpretation. MASE is undefined for zero seasonal error.

For paired comparisons use `use_inverse_cdf=True`, the same seed, and
identical input order, batch size and sample count for both scenarios.
The examples report the Monte Carlo standard error of the mean paired
difference for a fixed fit and fixed windows. This measures simulation
noise only. It excludes model uncertainty and uncertainty about the DAG.
Bands around averages describe simulated means across windows or items.
They are distinct from prediction intervals for an individual series.

| Dataset | Domain & DAG | Per-Node Heads | Key Result |
| --- | --- | --- | --- |
| **Synthetic Retail** ([script](../../../../../examples/causal_dag/simpsons_paradox.py)) | `demand -> price -> sales`, `demand -> sales` | `Normal`, `Gamma`, `StudentT` | Correct sign at 6/6 horizons vs 0/6 for DeepAR. After 150 epochs with paired sampling for evaluation, mean absolute effect error was 2.25 units. The estimated effect at hour six was −17.90 sales units versus the true −21.41. |
| **Dominick's Orange Juice** ([script](../../../../../examples/causal_dag/dominicks_oj.py)) | 249 store-brand weekly series: `feat -> price -> logmove`, `feat -> logmove` | `Bernoulli`, `Gamma`, `StudentT` | Overall wQL 0.0871. Compares price slopes with and without adjustment for advertising and simulates joint `do(feat, price)` policies. |
| **ERCOT Houston Grid** ([script](../../../../../examples/causal_dag/ercot.py)) | 4 years (2015–2018) real power market: `temp_max -> load_peak_gw -> price_mean` (pure mediation + strict `lag_edges`) | `Normal`, `Gamma`, `StudentT` | Overall wQL 0.0411. Mean peak load was 1.69 GW higher at 100°F than at 70°F. The plot compares medians. A simulated 20% load reduction lowered the peak price from $44.97 to $41.81/MWh in the August 5 window. |
| **M5 Walmart Grocery** ([script](../../../../../examples/causal_dag/m5.py)) | 60 `FOODS_3` items (CA/TX/WI): `snap -> store_traffic -> sales`, `snap -> sales`, `sell_price -> sales` | `Bernoulli`, `Gamma`, `Gamma`, `NegativeBinomial` | Overall wQL 0.1631, sales MAE 8.15 units. Simulated SNAP lift was 10.0% versus a 5.9% observed difference. The no-intervention replay reproduced the observed counts. |
| **GluonTS `ett_small_1h`** ([script](../../../../../examples/causal_dag/ett.py)) | ETTh1 and ETTh2. HUFL, MUFL and LUFL point to HULL, MULL and LULL respectively. All six point to OT. | `StudentT` | Overall wQL 0.0739, oil temperature MAE 1.62°C. Halving all six observed ETTh2 load channels lowered the modeled June 24 peak from 50.62°C to 42.70°C. |

1. **Synthetic Simpson's Paradox (Sign Reversal)** — [examples/causal_dag/simpsons_paradox.py](../../../../../examples/causal_dag/simpsons_paradox.py):

![Simpson's Paradox: Conditional DeepAR vs Temporal Causal DAG](../../../../../examples/causal_dag/plots/simpsons_paradox.png)

2. **Real-World Dominick's Orange Juice Retail Panel** — [examples/causal_dag/dominicks_oj.py](../../../../../examples/causal_dag/dominicks_oj.py):

![Dominick's Orange Juice: Real-World Confounding & Policy Decomposition](../../../../../examples/causal_dag/plots/dominicks_oj.png)

3. **Real-World ERCOT Houston Electricity Market** — [examples/causal_dag/ercot.py](../../../../../examples/causal_dag/ercot.py):

![ERCOT Houston: Causal Mediation & Demand-Response Counterfactuals](../../../../../examples/causal_dag/plots/ercot_houston.png)

4. **Real-World M5 Walmart Grocery Panel** — [examples/causal_dag/m5.py](../../../../../examples/causal_dag/m5.py):

![M5 Walmart Grocery: Heterogeneous Causal DAG & Discrete Counterfactuals](../../../../../examples/causal_dag/plots/m5_walmart.png)

5. **Real-World GluonTS `ett_small_1h` (7-Node Physical Transformer DAG)** — [examples/causal_dag/ett.py](../../../../../examples/causal_dag/ett.py):

![GluonTS ett_small_1h: Physical Load to Oil Temperature Causal DAG](../../../../../examples/causal_dag/plots/ett.png)

6. **Level-2 `do()` vs Level-3 Pearl Counterfactuals (Abduction → Action → Prediction)**:

The synthetic example holds demand and sales shocks fixed to calculate the
true sales trajectory at a price of $20. The intervention uses only history,
while the counterfactual also uses the observed future to infer those shocks.

![Level-2 Interventional do() vs Level-3 Pearl Counterfactuals](../../../../../examples/causal_dag/plots/pearl_counterfactual.png)

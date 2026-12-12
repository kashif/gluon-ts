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
* Holding demand $Z_t$ fixed, raising prices **reduces** sales ($C_t \to Y_t$, **negative** true causal effect $\beta < 0$).
* Because future $Z_{T+k}$ is **not known in advance**, a conditional model $p(Y_t \mid Y_{<t}, C_{\le t})$ cannot condition on $Z_{T+k}$. Instead, observing a high price $C_{T+k}$ acts as evidence that unobserved demand $Z_{T+k}$ must be high (opening the backdoor path $C_t \leftarrow Z_t \to Y_t$):

$$
\frac{\partial}{\partial c}\,\mathbb{E}[Y_t \mid C_t = c, \mathcal{H}_{t-1}] = \underbrace{\beta_{C \to Y}}_{<\,0} + \underbrace{\beta_{Z \to Y} \cdot \frac{\mathrm{Cov}(Z_t, C_t \mid \mathcal{H}_{t-1})}{\mathrm{Var}(C_t \mid \mathcal{H}_{t-1})}}_{>\,0}
$$

When confounding is strong, the second term dominates and **flips the sign** (**Simpson's Paradox**): a conditional model predicts that **raising prices increases sales**!

Additionally, in multi-step settings with treatment-confounder feedback ($Y_{t-1} \to C_t$), non-causal / bidirectional models leak future actions $C_{T+k}$ backwards into earlier steps $Y_T$.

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
                [scaled lags X_{t-L}, log_loc, log_scale, time_feat, static_feat]
                (per-node masked with _lag_mask + node one-hot if lag_edges set)
```

### Training (Parallel Teacher Forcing)
With the `CausalTransformer`, training runs in **parallel across all time steps** using causal self-attention and minimizes the masked joint negative log-likelihood across all $K$ nodes. Each node $j$ has its own structural head and `DistributionOutput` suited to its data type:

| Variable Type | Example | Recommended `DistributionOutput` | Recommended `scaling` |
| --- | --- | --- | --- |
| Unbounded continuous | Demand index, temperature | `NormalOutput()` / `StudentTOutput()` | `"std"` |
| Positive continuous | Price, spend | `GammaOutput()` / `StudentTOutput()` | `"mean"` |
| Binary action / indicator | Promotion on/off (`{0, 1}`) | `BernoulliOutput()` | `None` |
| Non-negative counts | Unit sales, clicks | `NegativeBinomialOutput()` / `PoissonOutput()` | `"mean"` or `None` |

### Inference: All Three Levels of Pearl's Causal Hierarchy

At each forecast step $k = 0, \dots, H-1$, the model steps the causal transformer forward (with KV caching) and traverses nodes $j \in \pi$ in topological order:

1. **Level 1 — Observational** (`predictor.predict(test_dataset)`): `future_interventions` is omitted (all-`NaN`), so every node is sampled naturally from $p_j(\cdot \mid h_{T+k, j}, X_{T+k, \mathrm{Pa}_G(j)})$.
2. **Level 2 — Interventional (`do`)** (`predictor.predict(do(test_dataset, ...))`): any finite entry `future_interventions[k, j] = v` **cuts incoming edges** into node $j$ at step $k$, clamps $X_{T+k, j} = v$, and propagates the causal effect to contemporaneous descendants and future time steps using fresh Monte Carlo noise. In the confounded pricing example, `do(price = c)` samples future demand $Z_{T+k}$ naturally, breaks $Z_{T+k} \to C_{T+k}$, and evaluates $Y_{T+k}$ given $(Z_{T+k}, C_{T+k} = c)$ — computing Pearl's **backdoor adjustment / Robins' g-formula**.
3. **Level 3 — Counterfactual (Abduction → Action → Prediction)** (`predictor.predict(counterfactual(test_pairs, ...))`): given a realized **factual** trajectory $X^{\text{obs}}_{T:T+H}$ (e.g., an unusually busy week), asks what $Y$ would have been on **that exact week** had $C$ been set to $c$:
   - **Abduction**: teacher-forces $(X_{\text{past}}, X^{\text{obs}}_{\text{future}})$ in one parallel pass to recover each node's realized exogenous quantile $u_{T+k, j} = F^{\text{obs}}_{T+k, j}(X^{\text{obs}}_{T+k, j})$ via `cdf` for continuous heads (or posterior samples $u \sim \mathrm{Uniform}(F(x-1), F(x))$ for discrete heads such as `BernoulliOutput`, `PoissonOutput`, `NegativeBinomialOutput`; missing factual entries draw fresh $u \sim \mathrm{Uniform}(0, 1)$).
   - **Action**: clamps intervened nodes via `do()`.
   - **Prediction**: unrolls forward using $F^{\text{cf}, -1}_{T+k, j}(u_{T+k, j})$ (`icdf`) while holding the abducted shocks $u$ fixed, satisfying Pearl's **counterfactual consistency axiom** ($X^{\text{cf}} = X^{\text{obs}}$ when no intervention is applied).

---

## Quickstart

```python
from gluonts.dataset.split import split
from gluonts.ev.metrics import MAE, MeanWeightedSumQuantileLoss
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
    metrics=[MAE(), MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.5, 0.9])],
    axis=(0, 2),  # per-node metrics (use axis=None for aggregate)
)

# 6. Level 2 — Interventional "what-if" forecast using Pearl's do()
high_price_forecasts = list(
    predictor.predict(do(test_data.input, {"price": 20.0}, prediction_length=12, dag=dag))
)
low_price_forecasts = list(
    predictor.predict(do(test_data.input, {"price": 10.0}, prediction_length=12, dag=dag))
)

# 7. Level 3 — True Pearl counterfactual (Abduction -> Action -> Prediction)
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

For datasets with separate 1D fields (e.g., `"control"` and `"target"` keys), use `StackCausalFields(fields=["control", "target"])` together with `CausalDAG.control_target()`.

---

## Practical Causal Modeling Guidance

Real-world time series benchmarks highlight four key specification practices when applying `CausalDAGEstimator`:

1. **Avoid calendar collinearity (positivity violations)**: If an intervened variable is nearly deterministic given default `time_features` (e.g., state SNAP benefit days in M5 Walmart are deterministic functions of `day_of_month`), the transformer can attribute the treatment effect to `time_features` instead of the causal parent edge. Pass an explicit `time_features` subset (e.g., `[day_of_week, month_of_year]`) to preserve positivity.
2. **Use `lag_edges` to block spurious lag proxies and reverse causality**:
   - In M5 Walmart, allowing lagged `snap -> sales` with `lags_seq=[1, 2, 7, 14, 28]` lets `snap_{t-14}` act as a spurious late-month post-payday calendar proxy; restricting `snap` to act contemporaneously both improved `sales` accuracy and recovered the positive SNAP sales lift (`+9.6%`, closely tracking the empirical `+7.4%` lift).
   - In physical/economic systems (ERCOT weather, ETTh transformer oil temperature, M5 store-wide foot traffic), omitting reverse edges in `lag_edges` guarantees structural invariance under `do()` across the entire rollout horizon.
3. **Match temporal resolution to the causal mechanism**: When high-frequency lag-1 autocorrelation dominates a slow physical driver (e.g., hourly ERCOT load has lag-1 autocorrelation `0.87`), aggregating to the timescale of the mechanism (daily peak `temp_max -> load_peak_gw -> price_mean`) cleanly exposes multi-step mediation (`+1.82 GW` mean / `+1.96 GW` Day-14 peak load and `+$2.02/MWh` price under `do(Temp=100°F vs 70°F)`, matching the `+$1.06/MWh per GW` direct load slope).
4. **Keep `scaling=None` for discrete heads**: Use `scaling=None` for `BernoulliOutput`, `PoissonOutput`, and `NegativeBinomialOutput` so predictions stay on their exact discrete support (`{0, 1}` or `{0, 1, 2, ...}`) and Level-3 counterfactual posterior abduction (`u ~ Uniform(F(x-1), F(x))`) achieves exact consistency (`0.0000` error).

---

## Examples & Real-World Benchmarks

The table reports one training run. Real-world interventions depend on the
assumed DAG and fitted mechanisms. Only the simulated retail example has
known causal effects for comparison. A nonzero difference between sample
means can reflect Monte Carlo noise. Even with matched seeds, sampling from
different conditional distributions can consume different numbers of random
draws. The structural test in `test_strict_lag_adjacency_structural_zero_effect`
checks the graph restriction separately.

| Dataset | Domain & DAG | Per-Node Heads | Key Result |
| --- | --- | --- | --- |
| **Synthetic Retail** ([script](../../../../../examples/example_causal_dag_simpsons_paradox.py)) | `demand -> price -> sales`, `demand -> sales` | `Normal`, `Gamma`, `StudentT` | Correct sign at 6/6 horizons vs 0/6 for DeepAR. After 150 epochs with paired sampling for evaluation, mean absolute effect error was 1.92 units. The estimated effect at hour six was −18.34 sales units versus the true −21.41. |
| **Dominick's Orange Juice** ([script](../../../../../examples/example_causal_dag_dominicks_oj.py)) | 249 store-brand weekly series: `feat -> price -> logmove`, `feat -> logmove` | `Bernoulli`, `Gamma`, `StudentT` | Compares price slopes with and without adjustment for advertising and simulates joint `do(feat, price)` policies. |
| **ERCOT Houston Grid** ([script](../../../../../examples/example_causal_dag_ercot.py)) | 4 years (2015–2018) real power market: `temp_max -> load_peak_gw -> price_mean` (pure mediation + strict `lag_edges`) | `Normal`, `Gamma`, `StudentT` | Overall wQL 0.0415. The 100°F scenario had 2.12 GW higher peak load than the 70°F scenario. A simulated 20% load reduction lowered the peak price from $44.97 to $40.09/MWh in the August 5 window. |
| **M5 Walmart Grocery** ([script](../../../../../examples/example_causal_dag_m5.py)) | 60 `FOODS_3` items (CA/TX/WI): `snap -> store_traffic -> sales`, `snap -> sales`, `sell_price -> sales` | `Bernoulli`, `Gamma`, `Gamma`, `NegativeBinomial` | Overall wQL 0.1657, sales MAE 8.40 units. Simulated SNAP lift was 6.1% versus a 5.9% observed difference. The no-intervention replay reproduced the observed counts. |
| **GluonTS `ett_small_1h`** ([script](../../../../../examples/example_causal_dag_ett.py)) | 7-node physical DAG (`ETTh1` & `ETTh2`): `{HUFL..LULL} -> OT` (strict `lag_edges`) | `StudentT` | Overall wQL 0.0903, oil temperature MAE 2.89°C. The simulated 50% load reduction lowered the June 24 peak from 50.62°C to 44.98°C. |

1. **Synthetic Simpson's Paradox (Sign Reversal)** — [examples/example_causal_dag_simpsons_paradox.py](../../../../../examples/example_causal_dag_simpsons_paradox.py):

![Simpson's Paradox: Conditional DeepAR vs Temporal Causal DAG](../../../../../examples/simpsons_paradox_causal_dag.png)

2. **Real-World Dominick's Orange Juice Retail Panel** — [examples/example_causal_dag_dominicks_oj.py](../../../../../examples/example_causal_dag_dominicks_oj.py):

![Dominick's Orange Juice: Real-World Confounding & Policy Decomposition](../../../../../examples/dominicks_oj_causal_dag.png)

3. **Real-World ERCOT Houston Electricity Market** — [examples/example_causal_dag_ercot.py](../../../../../examples/example_causal_dag_ercot.py):

![ERCOT Houston: Causal Mediation & Demand-Response Counterfactuals](../../../../../examples/ercot_houston_causal_dag.png)

4. **Real-World M5 Walmart Grocery Panel** — [examples/example_causal_dag_m5.py](../../../../../examples/example_causal_dag_m5.py):

![M5 Walmart Grocery: Heterogeneous Causal DAG & Discrete Counterfactuals](../../../../../examples/m5_walmart_causal_dag.png)

5. **Real-World GluonTS `ett_small_1h` (7-Node Physical Transformer DAG)** — [examples/example_causal_dag_ett.py](../../../../../examples/example_causal_dag_ett.py):

![GluonTS ett_small_1h: Physical Load to Oil Temperature Causal DAG](../../../../../examples/ett_causal_dag.png)

6. **Level-2 `do()` vs Level-3 Pearl Counterfactuals (Abduction → Action → Prediction)**:

The synthetic example holds demand and sales shocks fixed to calculate the
true sales trajectory at a price of $20. The intervention uses only history,
while the counterfactual also uses the observed future to infer those shocks.
Regenerate both synthetic figures from the repository root with

```sh
PYTHONPATH=src python examples/example_causal_dag_simpsons_paradox.py \
    --output-plot examples/simpsons_paradox_causal_dag.png \
    --counterfactual-plot examples/pearl_counterfactual_causal_dag.png
```

![Level-2 Interventional do() vs Level-3 Pearl Counterfactuals](../../../../../examples/pearl_counterfactual_causal_dag.png)

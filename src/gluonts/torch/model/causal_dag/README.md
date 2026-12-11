# Temporal Causal DAG Forecasting (`CausalDAGEstimator`)

`CausalDAGEstimator` is a PyTorch Lightning GluonTS model for **probabilistic interventional ("what-if") time series forecasting** over a $K$-node temporal Structural Causal Model (SCM), combining a decoder-only **Causal Transformer** (with RoPE and KV-caching) and **per-node probabilistic distribution heads**.

---

## Why Conditional Models Fail at "What-If" Forecasting (Simpson's Paradox)

A common mistake when answering *"what happens to sales $Y_t$ if we set price $C_t = c$?"* is to train a standard conditional forecaster $p(Y_t \mid Y_{<t}, C_{\le t})$ (e.g., `DeepAREstimator` with price passed as `feat_dynamic_real`) and simply plug in a counterfactual future price trajectory $C_{T:T+H} = c$.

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

$$\frac{\partial}{\partial c}\,\mathbb{E}[Y_t \mid C_t = c, \mathcal{H}_{t-1}] = \underbrace{\beta_{C \to Y}}_{<\,0} + \underbrace{\beta_{Z \to Y} \cdot \frac{\mathrm{Cov}(Z_t, C_t \mid \mathcal{H}_{t-1})}{\mathrm{Var}(C_t \mid \mathcal{H}_{t-1})}}_{>\,0}$$

When confounding is strong, the second term dominates and **flips the sign** (**Simpson's Paradox**): a conditional model predicts that **raising prices increases sales**!

Additionally, in multi-step settings with treatment-confounder feedback ($Y_{t-1} \to C_t$), non-causal / bidirectional models leak future actions $C_{T+k}$ backwards into earlier steps $Y_T$.

---

## How `CausalDAGModel` Solves This (Pearl's `do()` + Monte Carlo G-Formula)

Instead of modeling only $p(Y_t \mid C_{\le t})$, `CausalDAGModel` models the **full joint distribution** of all $K$ endogenous variables $X_t = (X_{t,0}, \dots, X_{t,K-1})$ factorized along the topological order $\pi$ of the contemporaneous DAG $G$:

$$p(X_t \mid X_{<t}, \text{cov}_{\le t}) = \prod_{j \in \pi} p_j\!\left(X_{t,j} \,\middle|\, h_{t,j}(X_{<t}, \text{cov}_{\le t}),\; X_{t,\mathrm{Pa}_G(j)}\right)$$

```
           X_{t,0} (e.g. Demand: NormalOutput)
             ▲       │         │
       log-p/sample  │         │
             │       ▼         │
        ┌────────┐  ┌──────────┼───────────┐
        │ head 0 │  │          ▼           ▼
        └────────┘  │    X_{t,1} (Price) ──▶ X_{t,2} (Sales)
             ▲      │      ▲  (GammaOutput)    ▲ (StudentT / NegBin)
             │      │   sample / do(C=c)       │
             │      │      │                   │
             │      │ ┌────────┐          ┌────────┐
             │      └▶│ head 1 │          │ head 2 │
             │        └────────┘          └────────┘
             │             ▲                   ▲
             └─────────────┴─────────┬─────────┘
                                     │ h_t
                      ┌──────────────────────────────┐
           h_{<t} ───▶│ Causal Transformer (RoPE+KV) │───▶ h_{t+1}
                      └──────────────────────────────┘
                                     ▲
                      [X_{t-lags}, time_feat_t, static_feat]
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
3. **Level 3 — Counterfactual (Abduction $\to$ Action $\to$ Prediction)** (`predictor.predict(counterfactual(test_pairs, ...))`): given a realized **factual** trajectory $X^{\text{obs}}_{T:T+H}$ (e.g., an unusually busy week), asks *"what would $Y$ have been on **that exact week** had $C$ been $c$?"*:
   - **Abduction**: teacher-forces $(X_{\text{past}}, X^{\text{obs}}_{\text{future}})$ in one parallel pass to recover each node's realized exogenous quantile $u_{T+k, j} = F^{\text{obs}}_{T+k, j}(X^{\text{obs}}_{T+k, j})$ via `cdf` for continuous heads (or posterior samples $u \sim \mathrm{Uniform}(F(x-1), F(x))$ for discrete heads such as `BernoulliOutput`, `PoissonOutput`, `NegativeBinomialOutput`; missing factual entries draw fresh $u \sim \mathrm{Uniform}(0, 1)$).
   - **Action**: clamps intervened nodes via `do()`.
   - **Prediction**: unrolls forward using $F^{\text{cf}, -1}_{T+k, j}(u_{T+k, j})$ (`icdf`) while holding the abducted shocks $u$ fixed, satisfying Pearl's **counterfactual consistency axiom** ($X^{\text{cf}} = X^{\text{obs}}$ when no intervention is applied).

---

## Quickstart

```python
from gluonts.torch.distributions import (
    BernoulliOutput,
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

# 1. Define the temporal causal DAG (contemporaneous + optional lagged edges)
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

# 2. Configure per-node distribution heads and scaling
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

# 3. Train on standard multivariate GluonTS dataset (target shape: (K, T))
predictor = estimator.train(train_dataset)

# 4. Level 1 — Standard observational forecast (works with make_evaluation_predictions & MultivariateEvaluator)
obs_forecasts = list(predictor.predict(test_dataset))

# 5. Level 2 — Interventional "what-if" forecast using Pearl's do()
high_price_forecasts = list(
    predictor.predict(do(test_dataset, {"price": 20.0}, prediction_length=12, dag=dag))
)
low_price_forecasts = list(
    predictor.predict(do(test_dataset, {"price": 10.0}, prediction_length=12, dag=dag))
)

# 6. Level 3 — True Pearl counterfactual (Abduction -> Action -> Prediction)
# Accepts full series (length T + H) or (input, label) pairs from gluonts.dataset.split.split
cf_forecasts = list(
    predictor.predict(
        counterfactual(
            full_test_dataset,
            {"price": 10.0},
            prediction_length=12,
            dag=dag,
        )
    )
)
```

For datasets with separate 1D fields (e.g., `"control"` and `"target"` keys), use `StackCausalFields(fields=["control", "target"])` together with `CausalDAG.control_target()`.

## Examples

1. **Synthetic Simpson's Paradox (Sign Reversal)** — [examples/example_causal_dag_simpsons_paradox.py](../../../../../examples/example_causal_dag_simpsons_paradox.py) (`--output-plot examples/simpsons_paradox_causal_dag.png`):

![Simpson's Paradox: Conditional DeepAR vs Temporal Causal DAG](../../../../../examples/simpsons_paradox_causal_dag.png)

2. **Real-World Dominick's Orange Juice Retail Panel** — [examples/example_causal_dag_dominicks_oj.py](../../../../../examples/example_causal_dag_dominicks_oj.py) (`--output-plot examples/dominicks_oj_causal_dag.png`), using `PandasDataset.from_long_dataframe`, `split`, `BernoulliOutput`, `GammaOutput`, `StudentTOutput`, `MultivariateEvaluator`, and `do()`:

![Dominick's Orange Juice: Real-World Confounding & Policy Decomposition](../../../../../examples/dominicks_oj_causal_dag.png)

3. **Level-2 `do()` vs Level-3 Pearl Counterfactuals (Abduction $\to$ Action $\to$ Prediction)**:

![Level-2 Interventional do() vs Level-3 Pearl Counterfactuals](../../../../../examples/pearl_counterfactual_causal_dag.png)

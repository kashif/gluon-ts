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

from itertools import islice
from pathlib import Path
import tempfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch

from gluonts.core.serde import dump_json, load_json
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.dataset.repository import get_dataset
from gluonts.dataset.split import split
from gluonts.model.predictor import Predictor
from gluonts.torch import DeepAREstimator
from gluonts.torch.distributions import (
    BernoulliOutput,
    BetaOutput,
    GammaOutput,
    LaplaceOutput,
    NegativeBinomialOutput,
    NormalOutput,
    PoissonOutput,
    StudentTOutput,
)
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    CausalDAGEstimator,
    CausalDAGModel,
    CausalTransformer,
    StackCausalFields,
    counterfactual,
    do,
)


def test_causal_dag_validation_and_topology():
    dag = CausalDAG.from_edges(
        edges=[("price", "sales"), ("promo", "sales"), ("price", "promo")],
        node_names=["price", "promo", "sales"],
    )
    assert dag.num_nodes == 3
    assert dag.topological_order == [0, 1, 2]
    assert dag.parents("sales") == [0, 1]
    assert dag.children("price") == [1, 2]
    assert dag.ancestors("sales") == [0, 1]
    assert dag.descendants("price") == [1, 2]

    # Serialization round-trip
    restored = load_json(dump_json(dag))
    assert restored == dag
    assert restored.topological_order == [0, 1, 2]

    # Self-loop rejected
    with pytest.raises(ValueError, match="self-loop"):
        CausalDAG(adjacency=[[1, 0], [0, 0]])

    # Cycle rejected
    with pytest.raises(ValueError, match="cycle"):
        CausalDAG(
            adjacency=[
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 0],
            ]
        )


@pytest.mark.parametrize("use_rope", [True, False])
def test_causal_transformer_kv_cache_and_causality(use_rope: bool):
    torch.manual_seed(0)
    transformer = CausalTransformer(
        input_size=10,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        use_rope=use_rope,
    )
    transformer.eval()

    x = torch.randn(3, 12, 10)
    full_out, _ = transformer(x, kv_cache=None)

    # Prefill 7 tokens, then step 1 token at a time with KV cache
    prefix_out, kv_cache = transformer(x[:, :7, :], kv_cache=None)
    step_outs = [prefix_out]
    for t in range(7, 12):
        out_t, kv_cache = transformer(x[:, t : t + 1, :], kv_cache=kv_cache)
        step_outs.append(out_t)
    cached_out = torch.cat(step_outs, dim=1)

    assert torch.allclose(full_out, cached_out, atol=1e-5)

    # Strict temporal causality: perturbing future token must not affect past
    x_perturbed = x.clone()
    x_perturbed[:, 8:, :] += 100.0
    perturbed_out, _ = transformer(x_perturbed, kv_cache=None)
    assert torch.allclose(
        full_out[:, :8, :], perturbed_out[:, :8, :], atol=1e-6
    )


def test_model_log_prob_and_exact_intervention_clamping():
    torch.manual_seed(42)
    dag = CausalDAG.chain(3, node_names=["a", "b", "c"])
    model = CausalDAGModel(
        freq="1h",
        context_length=8,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[2],
        lags_seq=[1, 2, 3],
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_parallel_samples=10,
    )
    model.eval()

    batch = model.describe_inputs(batch_size=2).zeros()
    batch["past_target"] = torch.randn_like(batch["past_target"]) + 5.0
    batch["past_observed_values"] = torch.ones_like(
        batch["past_observed_values"]
    )
    future_target = torch.randn(2, 4, 3) + 5.0
    future_obs = torch.ones(2, 4, 3)

    # loss & log_prob consistency
    loss_mean = model.loss(
        **batch, future_target=future_target, future_observed_values=future_obs
    )
    assert loss_mean.shape == (2,)
    assert torch.isfinite(loss_mean).all()

    lp = model.log_prob(**batch, future_target=future_target)
    nll_sum = model.loss(
        **batch,
        future_target=future_target,
        future_observed_values=future_obs,
        future_only=True,
        aggregate_by=torch.sum,
    )
    assert torch.allclose(lp, -nll_sum, atol=1e-5)

    # Partial do() intervention: clamp node 0 at steps 0, 1 and node 1 at step 2
    interventions = torch.full((2, 4, 3), float("nan"))
    interventions[:, :2, 0] = 42.0
    interventions[:, 2, 1] = -7.5

    samples = model(
        **batch, future_interventions=interventions, num_parallel_samples=10
    )
    assert samples.shape == (2, 10, 4, 3)
    assert torch.all(samples[:, :, :2, 0] == 42.0)
    assert torch.all(samples[:, :, 2, 1] == -7.5)
    assert torch.isfinite(samples).all()


def test_strict_lag_adjacency_structural_zero_effect():
    """
    When `lag_adjacency` forbids edges from node 1 -> node 0 (both
    contemporaneously and across lags), intervening on node 1 must have
    EXACT ZERO effect on node 0's predictions across the entire horizon.
    """
    dag = CausalDAG(
        adjacency=[[0, 1], [0, 0]],  # contemporaneous: 0 -> 1 only
        lag_adjacency=[[1, 1], [0, 1]],  # lagged: 0 -> {0, 1}, 1 -> {1} only
        node_names=["control", "target"],
    )
    model = CausalDAGModel(
        freq="1h",
        context_length=6,
        prediction_length=5,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=[1, 2],
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        distr_outputs=NormalOutput(),
        scaling="std",
        num_parallel_samples=5,
    )
    model.eval()

    batch = model.describe_inputs(batch_size=2).zeros()
    batch["past_target"] = torch.randn_like(batch["past_target"]) + 2.0
    batch["past_observed_values"] = torch.ones_like(
        batch["past_observed_values"]
    )

    # Baseline rollout
    torch.manual_seed(123)
    samples_obs = model(**batch, future_interventions=None)

    # Intervene massively on descendant node 1 ("target"): node 0 must be unchanged!
    interv_target = torch.full((2, 5, 2), float("nan"))
    interv_target[:, :, 1] = 1e4
    torch.manual_seed(123)
    samples_do_target = model(**batch, future_interventions=interv_target)

    assert torch.allclose(
        samples_obs[:, :, :, 0], samples_do_target[:, :, :, 0], atol=1e-6
    )

    # Intervene on parent node 0 ("control"): node 1 MUST change!
    interv_control = torch.full((2, 5, 2), float("nan"))
    interv_control[:, :, 0] = 1e3
    torch.manual_seed(123)
    samples_do_control = model(**batch, future_interventions=interv_control)

    assert torch.all(samples_do_control[:, :, :, 0] == 1e3)
    assert not torch.allclose(
        samples_obs[:, :, :, 1], samples_do_control[:, :, :, 1], atol=1e-3
    )


def test_heterogeneous_distributions_per_node_scaling_and_missing_values():
    torch.manual_seed(7)
    dag = CausalDAG.from_edges(
        edges=[("temp", "demand"), ("demand", "orders")],
        node_names=["temp", "demand", "orders"],
    )
    model = CausalDAGModel(
        freq="1h",
        context_length=6,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=[1, 2],
        distr_outputs=[NormalOutput(), GammaOutput(), PoissonOutput()],
        scaling=["std", "mean", None],
        nonnegative_pred_samples=[False, True, True],
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_parallel_samples=8,
    )

    batch = model.describe_inputs(batch_size=2).zeros()
    batch["past_target"] = torch.stack(
        [
            torch.randn(2, model._past_length)
            * 5.0,  # Normal (can be negative)
            torch.rand(2, model._past_length) * 10.0 + 1.0,  # Gamma (> 0)
            torch.randint(0, 10, (2, model._past_length)).float(),  # Poisson
        ],
        dim=-1,
    )
    batch["past_observed_values"] = torch.ones_like(batch["past_target"])
    batch["past_observed_values"][0, 2, 1] = 0.0  # missing value in Gamma node

    future_target = torch.stack(
        [
            torch.randn(2, 4),
            torch.rand(2, 4) * 10.0 + 1.0,
            torch.randint(0, 10, (2, 4)).float(),
        ],
        dim=-1,
    )
    future_obs = torch.ones(2, 4, 3)
    future_obs[1, 1, 1] = 0.0
    future_target[1, 1, 1] = 0.0  # outside Gamma support, masked by obs=0!

    loss = model.loss(
        **batch, future_target=future_target, future_observed_values=future_obs
    )
    assert torch.isfinite(loss).all()
    loss.mean().backward()

    model.eval()
    samples = model(**batch)
    assert samples.shape == (2, 8, 4, 3)
    assert torch.isfinite(samples).all()
    assert (samples[:, :, :, 1] >= 0).all()
    assert (samples[:, :, :, 2] >= 0).all()


@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("use_validation_data", [False, True])
def test_estimator_constant_multivariate_and_serialization(
    use_rope: bool, use_validation_data: bool, tmp_path
):
    constant = get_dataset("constant")
    num_nodes = int(constant.metadata.feat_static_cat[0].cardinality)

    train_grouper = MultivariateGrouper(max_target_dim=num_nodes)
    test_grouper = MultivariateGrouper(
        num_test_dates=int(len(constant.test) / len(constant.train)),
        max_target_dim=num_nodes,
    )
    dataset_train = train_grouper(constant.train)
    dataset_test = test_grouper(constant.test)

    dag = CausalDAG.chain(num_nodes)
    estimator = CausalDAGEstimator(
        freq=constant.metadata.freq,
        prediction_length=constant.metadata.prediction_length,
        context_length=10,
        dag=dag,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        use_rope=use_rope,
        lags_seq=[1, 2, 3],
        batch_size=4,
        num_batches_per_epoch=2,
        num_parallel_samples=10,
        trainer_kwargs=dict(
            max_epochs=1,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )

    if use_validation_data:
        predictor = estimator.train(
            training_data=dataset_train, validation_data=dataset_test
        )
    else:
        predictor = estimator.train(training_data=dataset_train)

    with tempfile.TemporaryDirectory() as td:
        predictor.serialize(Path(td))
        predictor_copy = Predictor.deserialize(Path(td))

    assert predictor == predictor_copy

    # Observational prediction
    obs_forecasts = list(islice(predictor_copy.predict(dataset_test), 3))
    assert len(obs_forecasts) > 0
    for f in obs_forecasts:
        assert f.samples.shape == (
            10,
            constant.metadata.prediction_length,
            num_nodes,
        )
        assert np.isfinite(f.mean).all()

    # Interventional prediction via do()
    cf_dataset = do(
        dataset_test,
        interventions={0: 99.0},
        prediction_length=constant.metadata.prediction_length,
        dag=dag,
    )
    cf_forecasts = list(islice(predictor_copy.predict(cf_dataset), 3))
    for f in cf_forecasts:
        assert np.allclose(f.samples[:, :, 0], 99.0)


def test_estimator_with_features_and_chained_do(tmp_path):
    pl.seed_everything(42)
    freq = "1h"
    prediction_length = 6
    dag = CausalDAG.from_edges(
        edges=[("price", "sales"), ("promo", "sales")],
        node_names=["price", "promo", "sales"],
    )

    training_dataset = [
        {
            "start": pd.Period("2021-01-01 00:00:00", freq=freq),
            "target": np.ones((3, 120), dtype=np.float32),
            "feat_static_cat": np.array([0, 1], dtype=np.int64),
            "feat_static_real": np.array([42.0], dtype=np.float32),
            "feat_dynamic_real": np.ones((2, 120), dtype=np.float32),
            "__unused__": np.ones(3, dtype=np.float32),
        },
        {
            "start": pd.Period("2021-02-01 00:00:00", freq=freq),
            "target": np.ones((3, 100), dtype=np.float32) * 2.0,
            "feat_static_cat": np.array([1, 0], dtype=np.int64),
            "feat_static_real": np.array([1.0], dtype=np.float32),
            "feat_dynamic_real": np.ones((2, 100), dtype=np.float32),
            "__unused__": np.ones(5, dtype=np.float32),
        },
    ]
    prediction_dataset = [
        {
            **entry,
            "feat_dynamic_real": np.ones(
                (2, entry["target"].shape[1] + prediction_length),
                dtype=np.float32,
            ),
        }
        for entry in training_dataset
    ]

    estimator = CausalDAGEstimator(
        freq=freq,
        prediction_length=prediction_length,
        context_length=12,
        dag=dag,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        lags_seq=[1, 2, 24],
        num_feat_dynamic_real=2,
        num_feat_static_cat=2,
        num_feat_static_real=1,
        cardinality=[2, 2],
        batch_size=4,
        num_batches_per_epoch=2,
        num_parallel_samples=10,
        trainer_kwargs=dict(
            max_epochs=1,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )

    predictor = estimator.train(
        training_data=training_dataset,
        validation_data=training_dataset,
    )

    # Chain two do() calls using node names + partial NaN trajectory
    promo_traj = [1.0, 1.0, float("nan"), float("nan"), 0.0, 0.0]
    cf_ds = do(
        do(
            prediction_dataset,
            {"price": 15.0},
            prediction_length=prediction_length,
            dag=dag,
        ),
        {"promo": promo_traj},
        prediction_length=prediction_length,
        dag=dag,
    )
    forecasts = list(predictor.predict(cf_ds))
    assert len(forecasts) == 2
    for f in forecasts:
        assert np.allclose(f.samples[:, :, 0], 15.0)
        assert np.allclose(f.samples[:, :2, 1], 1.0)
        assert np.allclose(f.samples[:, 4:, 1], 0.0)


def test_stack_causal_fields_control_target_format(tmp_path):
    """
    Verify ``StackCausalFields`` helper for datasets with separate 1D
    ``control`` and ``target`` fields.
    """
    freq = "1D"
    T, H = 60, 5
    train_raw = [
        {
            "start": pd.Period("2022-01-01", freq=freq),
            "control": np.linspace(0.0, 1.0, T, dtype=np.float32),
            "target": np.linspace(1.0, 3.0, T, dtype=np.float32),
        }
    ]
    test_raw = [
        {
            "start": pd.Period("2022-01-01", freq=freq),
            "control": np.concatenate(
                [
                    np.linspace(0.0, 1.0, T, dtype=np.float32),
                    np.array(
                        [5.0, 5.0, np.nan, np.nan, 10.0], dtype=np.float32
                    ),
                ]
            ),
            "target": np.linspace(1.0, 3.0, T, dtype=np.float32),
        }
    ]

    stack_tx = StackCausalFields(fields=["control", "target"])
    train_ds = stack_tx.apply(train_raw, is_train=True)
    test_ds = stack_tx.apply(test_raw, is_train=False)

    estimator = CausalDAGEstimator(
        freq=freq,
        prediction_length=H,
        context_length=10,
        dag=CausalDAG.control_target(),
        lags_seq=[1, 2, 7],
        batch_size=2,
        num_batches_per_epoch=2,
        num_parallel_samples=8,
        trainer_kwargs=dict(
            max_epochs=1,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )
    predictor = estimator.train(train_ds)
    forecasts = list(predictor.predict(test_ds))
    assert len(forecasts) == 1
    f = forecasts[0]
    assert f.samples.shape == (8, H, 2)
    assert np.allclose(f.samples[:, :2, 0], 5.0)
    assert np.allclose(f.samples[:, 4, 0], 10.0)


def test_synthetic_scm_causal_effect_recovery(tmp_path):
    """
    End-to-end causal inference test on a synthetic temporal SCM:

        C_t ~ Normal(0, 1)
        Y_t = 0.4 * Y_{t-1} + 3.0 * C_t + Normal(0, 0.15)

    After training CausalDAGEstimator (Causal Transformer), intervening
    do(C = +2.0) vs do(C = -2.0) should recover the positive causal effect
    on Y at step 0 (~3.0 * 4.0 = 12.0) and across the forecast horizon.
    """
    pl.seed_everything(42)
    rng = np.random.default_rng(42)

    freq = "1h"
    T = 180
    H = 6
    num_series = 12

    def make_series():
        c = rng.normal(0.0, 1.0, size=T).astype(np.float32)
        y = np.zeros(T, dtype=np.float32)
        eps = rng.normal(0.0, 0.15, size=T).astype(np.float32)
        for t in range(T):
            prev_y = y[t - 1] if t > 0 else 0.0
            y[t] = 0.4 * prev_y + 3.0 * c[t] + eps[t]
        return np.stack([c, y], axis=0)

    dataset = [
        {
            "start": pd.Period("2022-01-01 00:00:00", freq=freq),
            "target": make_series(),
        }
        for _ in range(num_series)
    ]

    dag = CausalDAG.control_target(
        control_name="control",
        target_name="target",
        lag_adjacency=[[1, 1], [0, 1]],
    )
    estimator = CausalDAGEstimator(
        freq=freq,
        prediction_length=H,
        context_length=16,
        dag=dag,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        distr_outputs=[NormalOutput(), NormalOutput()],
        scaling=[None, None],
        lags_seq=[1, 2, 3],
        time_features=[],
        lr=5e-3,
        batch_size=16,
        num_batches_per_epoch=25,
        num_parallel_samples=50,
        trainer_kwargs=dict(
            max_epochs=12,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )

    predictor = estimator.train(dataset)

    test_subset = dataset[:4]
    fcst_high = list(
        predictor.predict(
            do(test_subset, {"control": 2.0}, prediction_length=H, dag=dag)
        )
    )
    fcst_low = list(
        predictor.predict(
            do(test_subset, {"control": -2.0}, prediction_length=H, dag=dag)
        )
    )

    # Check exact clamping on control node
    for fh, fl in zip(fcst_high, fcst_low):
        assert np.allclose(fh.samples[:, :, 0], 2.0)
        assert np.allclose(fl.samples[:, :, 0], -2.0)

    # True ATE at k=0: E[Y_0 | do(C=2)] - E[Y_0 | do(C=-2)] = 3.0 * (2 - (-2)) = 12.0
    ate_step0 = np.mean(
        [fh.mean[0, 1] - fl.mean[0, 1] for fh, fl in zip(fcst_high, fcst_low)]
    )
    assert 8.0 < ate_step0 < 16.0, (
        f"Expected step-0 ATE near 12.0, got {ate_step0:.2f}"
    )

    # Multi-step compounding effect: at steady state with AR(1)=0.4,
    # E[Y_k | do(C=2)] - E[Y_k | do(C=-2)] grows beyond 12.0 toward 12 / (1 - 0.4) = 20.0
    ate_last = np.mean(
        [
            fh.mean[-1, 1] - fl.mean[-1, 1]
            for fh, fl in zip(fcst_high, fcst_low)
        ]
    )
    assert ate_last > ate_step0, (
        f"Expected compounding temporal causal effect (ate_last={ate_last:.2f} > "
        f"ate_step0={ate_step0:.2f})"
    )


def test_dict_per_node_heads_including_bernoulli():
    """
    Verify dictionary-keyed per-node distribution heads including binary
    treatments (`BernoulliOutput`), positive continuous (`GammaOutput`),
    and count outcomes (`PoissonOutput`).
    """
    torch.manual_seed(0)
    dag = CausalDAG.from_edges(
        edges=[("demand", "promo"), ("demand", "sales"), ("promo", "sales")],
        node_names=["demand", "promo", "sales"],
    )
    model = CausalDAGModel(
        freq="1D",
        context_length=8,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=[1, 2],
        distr_outputs={
            "demand": NormalOutput(),
            "promo": BernoulliOutput(),
            "sales": PoissonOutput(),
        },
        scaling={"demand": "std", "promo": None, "sales": "mean"},
        nonnegative_pred_samples={"sales": True},
        node_loss_weights={"sales": 2.0},
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_parallel_samples=12,
    )

    batch = model.describe_inputs(batch_size=2).zeros()
    batch["past_target"] = torch.stack(
        [
            torch.randn(2, model._past_length),
            torch.randint(0, 2, (2, model._past_length)).float(),
            torch.randint(1, 20, (2, model._past_length)).float(),
        ],
        dim=-1,
    )
    batch["past_observed_values"] = torch.ones_like(batch["past_target"])
    future_target = torch.stack(
        [
            torch.randn(2, 4),
            torch.randint(0, 2, (2, 4)).float(),
            torch.randint(1, 20, (2, 4)).float(),
        ],
        dim=-1,
    )
    future_obs = torch.ones_like(future_target)

    loss = model.loss(
        **batch, future_target=future_target, future_observed_values=future_obs
    )
    assert torch.isfinite(loss).all()
    loss.mean().backward()

    model.eval()
    obs_samples = model(**batch)
    # Binary promo samples must strictly lie in {0.0, 1.0}
    promo_vals = obs_samples[:, :, :, 1]
    assert torch.all((promo_vals == 0.0) | (promo_vals == 1.0))

    # Intervene do(promo = 1.0)
    interventions = torch.full((2, 4, 3), float("nan"))
    interventions[:, :, 1] = 1.0
    cf_samples = model(**batch, future_interventions=interventions)
    assert torch.all(cf_samples[:, :, :, 1] == 1.0)


def test_simpsons_paradox_vs_conditional_deepar(tmp_path):
    """
    Demonstrate Simpson's Paradox under dynamic confounding:

        demand_t (Z_t) -> price_t (C_t) -> sales_t (Y_t)
             \\______________________________↗

    * Z_t = 0.6 * Z_{t-1} + N(0, 1.5^2)
    * C_t = max(2.0, 15.0 + 2.5 * Z_t + N(0, 1.5^2))
    * Y_t = 60.0 + 0.3 * (Y_{t-1} - 60.0) + 8.0 * Z_t - 1.5 * (C_t - 15.0) + N(0, 0.5^2)

    True causal ATE for do(price=20) - do(price=10) at step 0 is -15.0.
    * Naive conditional DeepAR (price as `feat_dynamic_real`, future Z unobserved)
      suffers Simpson's Paradox and predicts a POSITIVE effect (> 0)!
    * CausalDAGEstimator with per-node heads (`NormalOutput`, `GammaOutput`,
      `StudentTOutput`) models the full DAG and recovers the TRUE NEGATIVE effect!
    """
    pl.seed_everything(42)
    rng = np.random.default_rng(42)

    freq = "1h"
    T = 200
    H = 4
    num_series = 16
    start = pd.Period("2024-01-01 00:00:00", freq=freq)

    mv_data = []
    cond_data = []
    for _ in range(num_series):
        z = np.zeros(T, dtype=np.float32)
        c = np.zeros(T, dtype=np.float32)
        y = np.zeros(T, dtype=np.float32)
        eps_z = rng.normal(0.0, 1.5, size=T).astype(np.float32)
        eps_c = rng.normal(0.0, 1.5, size=T).astype(np.float32)
        eps_y = rng.normal(0.0, 0.5, size=T).astype(np.float32)
        for t in range(T):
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
        mv_data.append({"start": start, "target": np.stack([z, c, y], axis=0)})
        cond_data.append(
            {"start": start, "target": y, "feat_dynamic_real": c[None, :]}
        )

    mv_train, mv_test_tmpl = split(mv_data, offset=-H)
    mv_test_inputs = [
        inp for inp, _ in mv_test_tmpl.generate_instances(prediction_length=H)
    ][:6]

    cond_train, cond_test_tmpl = split(cond_data, offset=-H)
    cond_test_inputs = [
        inp
        for inp, _ in cond_test_tmpl.generate_instances(prediction_length=H)
    ][:6]

    # 1. Naive conditional DeepAR (price as known dynamic covariate)
    deepar = DeepAREstimator(
        freq=freq,
        prediction_length=H,
        context_length=12,
        num_feat_dynamic_real=1,
        lags_seq=[1, 2, 3],
        time_features=[],
        distr_output=NormalOutput(),
        lr=5e-3,
        batch_size=32,
        num_batches_per_epoch=25,
        num_parallel_samples=60,
        trainer_kwargs=dict(
            max_epochs=30,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )
    deepar_pred = deepar.train(cond_train)

    def set_future_price(entries, val: float):
        out = []
        for e in entries:
            e_copy = e.copy()
            fdr = np.asarray(e_copy["feat_dynamic_real"]).copy()
            fdr[0, -H:] = val
            e_copy["feat_dynamic_real"] = fdr
            out.append(e_copy)
        return out

    da_high = list(
        deepar_pred.predict(set_future_price(cond_test_inputs, 20.0))
    )
    da_low = list(
        deepar_pred.predict(set_future_price(cond_test_inputs, 10.0))
    )
    deepar_ate = float(
        np.mean([fh.mean[0] - fl.mean[0] for fh, fl in zip(da_high, da_low)])
    )

    # 2. CausalDAGEstimator with heterogeneous per-node heads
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
    causal = CausalDAGEstimator(
        freq=freq,
        prediction_length=H,
        context_length=12,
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
        num_batches_per_epoch=25,
        num_parallel_samples=60,
        trainer_kwargs=dict(
            max_epochs=30,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )
    causal_pred = causal.train(mv_train)

    c_high = list(
        causal_pred.predict(
            do(mv_test_inputs, {"price": 20.0}, prediction_length=H, dag=dag)
        )
    )
    c_low = list(
        causal_pred.predict(
            do(mv_test_inputs, {"price": 10.0}, prediction_length=H, dag=dag)
        )
    )
    causal_ate = float(
        np.mean(
            [fh.mean[0, 2] - fl.mean[0, 2] for fh, fl in zip(c_high, c_low)]
        )
    )

    # Simpson's Paradox: conditional DeepAR predicts the WRONG (positive) sign!
    assert deepar_ate > 2.0, (
        f"Expected conditional DeepAR to exhibit Simpson's Paradox (> +2.0), "
        f"got {deepar_ate:+.2f}"
    )
    # CausalDAG recovers the TRUE NEGATIVE causal effect (~ -15.0)!
    assert -22.0 < causal_ate < -8.0, (
        f"Expected CausalDAGEstimator to recover negative ATE near -15.0, "
        f"got {causal_ate:+.2f}"
    )


def test_counterfactual_consistency_axiom_all_distributions():
    """
    Pearl's Counterfactual Consistency Axiom: with no intervention
    (``future_interventions=None``), Abduction -> Action -> Prediction must
    reproduce the exact factual observed future trajectory across all
    continuous and discrete distribution heads.
    """
    torch.manual_seed(0)
    distr_list = [
        NormalOutput(),
        StudentTOutput(),
        LaplaceOutput(),
        GammaOutput(),
        BetaOutput(),
        BernoulliOutput(),
        PoissonOutput(),
        NegativeBinomialOutput(),
    ]
    scaling_list = [
        "std",
        "mean",
        "mean",
        "mean",
        None,
        None,
        "mean",
        None,
    ]
    num_nodes = len(distr_list)
    dag = CausalDAG.chain(num_nodes)

    model = CausalDAGModel(
        freq="1h",
        context_length=6,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=[1, 2],
        distr_outputs=distr_list,
        scaling=scaling_list,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_parallel_samples=4,
    )
    model.eval()

    batch = model.describe_inputs(batch_size=2).zeros()
    P = model._past_length
    H = 4
    batch["past_target"] = torch.stack(
        [
            torch.randn(2, P) * 2.0,  # Normal
            torch.randn(2, P) + 5.0,  # StudentT
            torch.randn(2, P) + 3.0,  # Laplace
            torch.rand(2, P) * 4.0 + 1.0,  # Gamma (> 0)
            torch.rand(2, P) * 0.6 + 0.2,  # Beta in (0, 1)
            torch.randint(0, 2, (2, P)).float(),  # Bernoulli
            torch.randint(1, 8, (2, P)).float(),  # Poisson
            torch.randint(1, 8, (2, P)).float(),  # NegativeBinomial
        ],
        dim=-1,
    )
    batch["past_observed_values"] = torch.ones_like(batch["past_target"])

    # Draw a factual trajectory directly from the model (ensures in-support
    # moderate quantiles so consistency is tested cleanly)
    with torch.no_grad():
        factual = model(**batch, num_parallel_samples=1)[:, 0, :, :]

        # Include tails beyond the precision of the CDF round trip.
        factual[0, -1, 0] = 1e4
        factual[1, -1, -1] = 10000

        # Level-3 counterfactual with NO intervention must recover factual!
        cf = model.counterfactual(
            **batch,
            future_target=factual,
            future_interventions=None,
            num_parallel_samples=4,
        )

    assert cf.shape == (2, 4, H, num_nodes)
    assert torch.isfinite(cf).all()
    for s in range(4):
        assert torch.allclose(cf[:, s, :, :], factual, atol=1e-3, rtol=1e-3)


def test_counterfactual_shock_preservation_and_partial_missing():
    """
    Verify that Level-3 counterfactual preserves unit-specific realized shocks
    (unlike Level-2 do() which draws fresh noise), while gracefully drawing
    fresh noise for unobserved (NaN) factual entries.
    """
    torch.manual_seed(11)
    dag = CausalDAG(
        adjacency=[[0, 1], [0, 0]],
        lag_adjacency=[[1, 1], [0, 1]],
        node_names=["control", "target"],
    )
    model = CausalDAGModel(
        freq="1h",
        context_length=6,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=[1, 2],
        distr_outputs={"control": NormalOutput(), "target": NormalOutput()},
        scaling={"control": None, "target": None},
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        num_parallel_samples=10,
    )
    model.eval()

    batch = model.describe_inputs(batch_size=1).zeros()
    batch["past_target"] = torch.randn_like(batch["past_target"])
    batch["past_observed_values"] = torch.ones_like(
        batch["past_observed_values"]
    )

    # Two worlds with the IDENTICAL past but opposite realized target shocks
    factual_high_shock = torch.tensor(
        [[[0.0, 2.5], [0.0, 2.5], [0.0, 2.5], [0.0, 2.5]]]
    )
    factual_low_shock = torch.tensor(
        [[[0.0, -2.5], [0.0, -2.5], [0.0, -2.5], [0.0, -2.5]]]
    )
    # Alternative scenario: do(control = 1.0)
    interv = torch.full((1, 4, 2), float("nan"))
    interv[:, :, 0] = 1.0

    with torch.no_grad():
        cf_hi = model.counterfactual(
            **batch,
            future_target=factual_high_shock,
            future_interventions=interv,
            num_parallel_samples=5,
        )
        cf_lo = model.counterfactual(
            **batch,
            future_target=factual_low_shock,
            future_interventions=interv,
            num_parallel_samples=5,
        )

    # Intervened control node is clamped to 1.0 in both worlds
    assert torch.all(cf_hi[:, :, :, 0] == 1.0)
    assert torch.all(cf_lo[:, :, :, 0] == 1.0)
    # Realized shock on target is strictly preserved under the intervention
    assert (cf_hi[:, :, 0, 1] > cf_lo[:, :, 0, 1]).all()
    # Continuous abduction is deterministic across parallel samples
    assert torch.allclose(cf_hi[:, 0], cf_hi[:, 1], atol=1e-5)

    # Strict lag_adjacency: intervening on descendant (target) leaves parent
    # (control) identical to its factual observation
    interv_desc = torch.full((1, 4, 2), float("nan"))
    interv_desc[:, :, 1] = 99.0
    with torch.no_grad():
        cf_desc = model.counterfactual(
            **batch,
            future_target=factual_high_shock,
            future_interventions=interv_desc,
            num_parallel_samples=3,
        )
    assert torch.allclose(
        cf_desc[:, :, :, 0],
        factual_high_shock[:, None, :, 0].expand(-1, 3, -1),
        atol=1e-4,
    )

    # Missing factual entry (NaN) falls back to fresh noise without crashing
    factual_with_nan = factual_high_shock.clone()
    factual_with_nan[0, 1, 1] = float("nan")
    with torch.no_grad():
        cf_nan = model.counterfactual(
            **batch,
            future_target=factual_with_nan,
            future_interventions=interv,
            num_parallel_samples=8,
        )
    assert torch.isfinite(cf_nan).all()
    assert cf_nan[0, :, 1, 1].std() > 0.0


def test_counterfactual_predictor_helper_and_serialization(tmp_path):
    """
    End-to-end test of the ``counterfactual()`` dataset helper through
    ``CausalDAGEstimator`` -> ``PyTorchPredictor`` -> serialize/deserialize
    using both full series and ``gluonts.dataset.split.split`` pairs.
    """
    pl.seed_everything(42)
    rng = np.random.default_rng(42)
    freq = "1h"
    T, H = 80, 4
    start = pd.Period("2024-01-01 00:00:00", freq=freq)

    dag = CausalDAG.from_edges(
        edges=[("promo", "price"), ("promo", "sales"), ("price", "sales")],
        node_names=["promo", "price", "sales"],
    )

    full_dataset = []
    for _ in range(4):
        promo = rng.binomial(1, 0.3, size=T).astype(np.float32)
        price = (
            (2.5 - 0.5 * promo + rng.normal(0, 0.15, size=T))
            .clip(0.5)
            .astype(np.float32)
        )
        sales = (
            8.0 + 0.8 * promo - 1.0 * price + rng.normal(0, 0.2, size=T)
        ).astype(np.float32)
        full_dataset.append(
            {"start": start, "target": np.stack([promo, price, sales], axis=0)}
        )

    train_ds, test_tmpl = split(full_dataset, offset=-H)
    test_pairs = list(test_tmpl.generate_instances(prediction_length=H))

    estimator = CausalDAGEstimator(
        freq=freq,
        prediction_length=H,
        context_length=12,
        dag=dag,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        distr_outputs={
            "promo": BernoulliOutput(),
            "price": GammaOutput(),
            "sales": StudentTOutput(),
        },
        scaling={"promo": None, "price": "mean", "sales": "mean"},
        lags_seq=[1, 2],
        time_features=[],
        batch_size=4,
        num_batches_per_epoch=4,
        num_parallel_samples=8,
        trainer_kwargs=dict(
            max_epochs=2,
            enable_progress_bar=False,
            logger=False,
            default_root_dir=str(tmp_path),
        ),
    )
    predictor = estimator.train(train_ds)

    with tempfile.TemporaryDirectory() as td:
        predictor.serialize(Path(td))
        predictor_copy = Predictor.deserialize(Path(td))
    assert predictor == predictor_copy

    # 1. Consistency via full_dataset with no intervention
    cf_obs_full = list(
        predictor_copy.predict(
            counterfactual(
                full_dataset,
                interventions=None,
                prediction_length=H,
                dag=dag,
            )
        )
    )
    for entry, fcst in zip(full_dataset, cf_obs_full):
        factual_tail = entry["target"][:, -H:].T  # (H, 3)
        assert np.allclose(fcst.mean, factual_tail, atol=1e-2, rtol=1e-2)

    # 2. Counterfactual intervention via split() (input, label) pairs
    cf_interv_pairs = list(
        predictor_copy.predict(
            counterfactual(
                test_pairs,
                interventions={"promo": 1.0, "price": 1.5},
                prediction_length=H,
                dag=dag,
            )
        )
    )
    assert len(cf_interv_pairs) == len(test_pairs)
    for fcst in cf_interv_pairs:
        assert fcst.samples.shape == (8, H, 3)
        assert np.allclose(fcst.samples[:, :, 0], 1.0)
        assert np.allclose(fcst.samples[:, :, 1], 1.5)
        assert np.isfinite(fcst.samples).all()

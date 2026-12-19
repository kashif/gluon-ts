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

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch

from gluonts.core.serde import dump_json, load_json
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
from gluonts.torch.distributions.studentT import StudentT
from gluonts.torch.model.causal_dag import (
    CausalDAG,
    CausalDAGEstimator,
    CausalDAGModel,
    CausalTransformer,
    StackCausalFields,
    abduct_noise,
    counterfactual,
    do,
    predict_from_noise,
)


def test_causal_dag_validation_and_topology():
    # Storage order differs from causal order. The lagged feedback edge
    # must not turn a valid contemporaneous chain into a cycle.
    dag = CausalDAG.from_edges(
        edges=[("price", "promo"), ("promo", "sales")],
        node_names=["sales", "price", "promo"],
        lag_edges=[("sales", "price")],
    )
    restored = load_json(dump_json(dag))
    assert restored.topological_order == [1, 2, 0]
    assert restored.parents("sales") == [2]
    assert restored.ancestors("sales") == [1, 2]
    assert restored.descendants("price") == [0, 2]
    assert restored.lag_parents("price") == [0]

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


def cache_transformer(use_rope, window, positional_encoding=None):
    return CausalTransformer(
        input_size=5,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.4,
        use_rope=use_rope,
        positional_encoding=positional_encoding,
        max_seq_len=window,
    ).eval()


@pytest.mark.parametrize("mode", ["rope", "sinusoidal", "nope"])
def test_positional_encoding_and_age(mode):
    estimator = CausalDAGEstimator(
        freq="1h",
        prediction_length=3,
        dag=CausalDAG.control_target(),
        positional_encoding=mode,
        time_features=[],
    )
    restored = load_json(dump_json(estimator))
    transformer = restored.create_lightning_module().model.transformer
    assert transformer.positional_encoding == mode
    assert hasattr(transformer, "pos_emb") == (mode == "sinusoidal")
    assert all(
        layer.attn.use_rope == (mode == "rope") for layer in transformer.layers
    )
    entry = {
        "start": pd.Period("2025-01-01", freq="h"),
        "target": np.zeros((2, 10), dtype=np.float32),
    }
    data = next(
        iter(restored.create_transformation().apply([entry], is_train=False))
    )
    np.testing.assert_allclose(
        data["time_feat"][0], np.log10(2 + np.arange(13)), rtol=1e-6
    )


def test_invalid_positional_encoding():
    with pytest.raises(ValueError, match="positional_encoding"):
        cache_transformer(True, 32, "none")


def reject_training_step(model, tokens, cache):
    model.train()
    with pytest.raises(RuntimeError, match="evaluation mode"):
        model(tokens, kv_cache=cache)
    model.eval()


@pytest.mark.parametrize(
    "use_rope,mode", [(True, None), (False, None), (True, "nope")]
)
@pytest.mark.parametrize("window", [4, 32])
def test_causal_transformer_kv_cache_and_causality(
    use_rope: bool, mode, window: int
):
    torch.manual_seed(0)
    transformer = cache_transformer(use_rope, window, mode)
    x = torch.randn(3, 12, 5)
    full_out, _ = transformer(x, kv_cache=None)

    # Prefill 7 tokens, then step 1 token at a time with KV cache
    prefix_out, kv_cache = transformer(x[:, :7, :], kv_cache=None)
    reject_training_step(transformer, x[:, 7:9], kv_cache)
    step_outs = [prefix_out]
    for t in range(7, 12):
        out_t, kv_cache = transformer(x[:, t : t + 1, :], kv_cache=kv_cache)
        step_outs.append(out_t)
        assert all(layer[0].size(2) <= window for layer in kv_cache)
    cached_out = torch.cat(step_outs, dim=1)
    assert torch.allclose(full_out, cached_out, atol=1e-5)

    # Multi-token incremental chunks must also match and stay bounded by window.
    chunk_cache = None
    chunk_outs = []
    for start, end in [(0, 5), (5, 8), (8, 12)]:
        out_c, chunk_cache = transformer(
            x[:, start:end, :], kv_cache=chunk_cache
        )
        chunk_outs.append(out_c)
        if start > 0:
            assert all(layer[0].size(2) <= window for layer in chunk_cache)
    assert torch.allclose(full_out, torch.cat(chunk_outs, dim=1), atol=1e-5)

    # Strict temporal causality: perturbing future token must not affect past
    x_perturbed = x.clone()
    x_perturbed[:, 8:, :] += 100.0
    perturbed_out, _ = transformer(x_perturbed, kv_cache=None)
    assert torch.allclose(
        full_out[:, :8, :], perturbed_out[:, :8, :], atol=1e-6
    )


def trainer_options(tmp_path, epochs):
    return dict(
        max_epochs=epochs,
        enable_progress_bar=False,
        logger=False,
        default_root_dir=str(tmp_path),
    )


def small_model(dag, *, lags_seq=None, **kwargs):
    return CausalDAGModel(
        freq="1h",
        context_length=6,
        prediction_length=4,
        dag=dag,
        num_feat_dynamic_real=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[1],
        lags_seq=lags_seq,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        **kwargs,
    ).eval()


def observed_batch(model, batch_size=2, past_target=None):
    batch = model.describe_inputs(batch_size=batch_size).zeros()
    if past_target is not None:
        batch["past_target"] = past_target
    batch["past_observed_values"].fill_(1)
    return batch


@pytest.fixture
def mediation_model():
    """Y = 3M - X + e_y, M = 2X + e_m, X = e_x, independent unit shocks."""
    dag = CausalDAG.from_edges(
        edges=[("x", "m"), ("m", "y"), ("x", "y")],
        node_names=["y", "x", "m"],
    )
    model = small_model(
        dag,
        scaling=None,
        distr_outputs=NormalOutput(),
        structural_num_layers=0,
        use_inverse_cdf=True,
        num_parallel_samples=8,
    )
    # Only current parents contribute. Set softplus(raw_scale) to one.
    with torch.no_grad():
        for head, slopes in zip(model.node_heads, [[-1, 3], [], [2]]):
            loc, scale = head.args_proj.proj
            loc.weight.zero_()
            loc.bias.zero_()
            if slopes:
                loc.weight[0, -len(slopes) :] = torch.tensor(slopes)
            scale.weight.zero_()
            scale.bias.fill_(np.log(np.expm1(1.0)))
    return model, observed_batch(model)


def mediation_nll(future):
    """Exact per-node negative log likelihood under the known equations."""
    y, x, m = future.unbind(-1)
    shocks = torch.stack([y - 3 * m + x, x, m - 2 * x], dim=-1)
    return 0.5 * (shocks.square() + np.log(2 * np.pi))


def test_joint_likelihood_and_masked_gradients(mediation_model):
    model, inputs = mediation_model
    future = torch.linspace(-1, 2, 24).reshape(2, 4, 3).requires_grad_()
    nll = mediation_nll(future)
    torch.testing.assert_close(
        model.log_prob(**inputs, future_target=future), -nll.sum((1, 2))
    )

    observed = torch.ones_like(future)
    observed[0, 1:, 0] = 0
    observed[1, :, 0] = 0
    loss = model.loss(
        **inputs,
        future_target=future,
        future_observed_values=observed,
        future_only=True,
    )
    expected = (nll * observed).sum(1) / observed.sum(1).clamp_min(1)
    torch.testing.assert_close(loss, expected.sum(1))
    # Include the gradients through X and M as parents of observed children.
    (expected_grad,) = torch.autograd.grad(expected.sum(), future)
    (actual_grad,) = torch.autograd.grad(loss.sum(), future)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_strict_lag_adjacency_structural_zero_effect():
    """
    When `lag_adjacency` forbids edges from node 1 -> node 0 (both
    contemporaneously and across lags), intervening on node 1 must have
    EXACT ZERO effect on node 0's predictions across the entire horizon.
    """
    torch.manual_seed(7)
    model = small_model(
        CausalDAG.control_target(lag_adjacency=[[1, 1], [0, 1]]),
        distr_outputs=NormalOutput(),
        scaling="std",
        num_parallel_samples=5,
    )

    batch = observed_batch(model)
    batch["past_target"].normal_().add_(2.0)

    # Baseline rollout
    torch.manual_seed(123)
    samples_obs = model(**batch, future_interventions=None)

    # Intervene massively on descendant node 1 ("target"): node 0 must be unchanged!
    interv_target = torch.full((2, model.prediction_length, 2), float("nan"))
    interv_target[:, :, 1] = 1e4
    torch.manual_seed(123)
    samples_do_target = model(**batch, future_interventions=interv_target)

    assert torch.allclose(
        samples_obs[:, :, :, 0], samples_do_target[:, :, :, 0], atol=1e-6
    )

    # Intervene on parent node 0 ("control"): node 1 MUST change!
    interv_control = torch.full((2, model.prediction_length, 2), float("nan"))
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
    model = small_model(
        dag,
        distr_outputs=[NormalOutput(), GammaOutput(), PoissonOutput()],
        scaling=["std", "mean", None],
        nonnegative_pred_samples=[False, True, True],
        num_parallel_samples=8,
    )

    batch = observed_batch(
        model,
        past_target=torch.stack(
            [
                torch.randn(2, model._past_length)
                * 5.0,  # Normal (can be negative)
                torch.rand(2, model._past_length) * 10.0 + 1.0,  # Gamma (> 0)
                torch.randint(
                    0, 10, (2, model._past_length)
                ).float(),  # Poisson
            ],
            dim=-1,
        ),
    )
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
    loss.mean().backward()
    for head in model.node_heads:
        grad = head.args_proj.proj[0].weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0

    samples = model(**batch)
    assert samples.shape == (2, 8, 4, 3)
    assert torch.isfinite(samples).all()
    assert (samples[:, :, :, 1] >= 0).all()
    assert (samples[:, :, :, 2] >= 0).all()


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
        trainer_kwargs=trainer_options(tmp_path, epochs=1),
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
            **train_raw[0],
            "control": np.concatenate(
                [
                    train_raw[0]["control"],
                    np.array([5, 5, np.nan, np.nan, 10], dtype=np.float32),
                ]
            ),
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
        trainer_kwargs=trainer_options(tmp_path, epochs=1),
    )
    predictor = estimator.train(train_ds)
    forecasts = list(predictor.predict(test_ds))
    assert len(forecasts) == 1
    f = forecasts[0]
    # Unknown controls must remain stochastic between fixed values.
    assert (f.samples[:, 2:4, 0].std(axis=0) > 0).all()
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
        trainer_kwargs=trainer_options(tmp_path, epochs=12),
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

    # The response accumulates as a geometric series. Check the whole
    # learned trajectory, allowing for estimation and sampling error.
    effect = np.mean(
        [hi.mean[:, 1] - lo.mean[:, 1] for hi, lo in zip(fcst_high, fcst_low)],
        axis=0,
    )
    expected = 12 * np.cumsum(0.4 ** np.arange(H))
    np.testing.assert_allclose(effect, expected, atol=4)
    assert effect[-1] > effect[0]


def test_sales_weight_scales_shared_gradient_with_binary_parent():
    torch.manual_seed(0)
    dag = CausalDAG.from_edges(
        edges=[("demand", "promo"), ("demand", "sales"), ("promo", "sales")],
        node_names=["demand", "promo", "sales"],
    )
    model = small_model(
        dag,
        distr_outputs={
            "demand": NormalOutput(),
            "promo": BernoulliOutput(),
            "sales": PoissonOutput(),
        },
        scaling={"demand": "std", "promo": None, "sales": "mean"},
        nonnegative_pred_samples={"sales": True},
        node_loss_weights={"sales": 2.0},
        num_parallel_samples=12,
    )

    batch = observed_batch(
        model,
        past_target=torch.stack(
            [
                torch.randn(2, model._past_length),
                torch.randint(0, 2, (2, model._past_length)).float(),
                torch.randint(1, 20, (2, model._past_length)).float(),
            ],
            dim=-1,
        ),
    )
    future_target = torch.stack(
        [
            torch.randn(2, 4),
            torch.randint(0, 2, (2, 4)).float(),
            torch.randint(1, 20, (2, 4)).float(),
        ],
        dim=-1,
    )
    # With all other likelihood terms masked out, doubling the sales
    # weight must double both its objective and its gradient.
    observed = torch.zeros_like(future_target)
    observed[..., 2] = 1
    loss = model.loss(
        **batch,
        future_target=future_target,
        future_observed_values=observed,
        future_only=True,
    )
    unweighted = small_model(
        dag,
        distr_outputs=model.distr_outputs,
        scaling=["std", None, "mean"],
    )
    unweighted.load_state_dict(model.state_dict())
    reference = unweighted.loss(
        **batch,
        future_target=future_target,
        future_observed_values=observed,
        future_only=True,
    )
    torch.testing.assert_close(loss, 2 * reference)
    loss.sum().backward()
    reference.sum().backward()
    torch.testing.assert_close(
        model.transformer.input_proj.weight.grad,
        2 * unweighted.transformer.input_proj.weight.grad,
    )

    obs_samples = model(**batch)
    # Both treatment states must occur.
    promo_vals = obs_samples[:, :, :, 1]
    assert set(promo_vals.unique().tolist()) == {0.0, 1.0}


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
        trainer_kwargs=trainer_options(tmp_path, epochs=30),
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
        trainer_kwargs=trainer_options(tmp_path, epochs=45),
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

    model = small_model(
        dag,
        structural_num_layers=0,
        distr_outputs=distr_list,
        scaling=scaling_list,
        num_parallel_samples=4,
    )

    P = model._past_length
    batch = observed_batch(
        model,
        past_target=torch.stack(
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
        ),
    )

    with torch.no_grad():
        # The first edge has zero effect. Changing the root at the last
        # step forces abduction and prediction for every descendant without
        # changing their true mechanisms or any lagged inputs.
        for projection in model.node_heads[1].args_proj.proj:
            projection.weight[:, -1].zero_()
        factual = model(**batch, num_parallel_samples=1)[:, 0]
        action = torch.full_like(factual, float("nan"))
        action[:, -1, 0] = factual[:, -1, 0] + 1
        cf = model.counterfactual(
            **batch, future_target=factual, future_interventions=action
        )
        expected = factual.clone()
        expected[:, -1, 0] += 1
        torch.testing.assert_close(
            cf, expected[:, None].expand_as(cf), atol=1e-3, rtol=1e-4
        )

        # Exact replay still matters when a tail CDF rounds to one.
        factual[0, -1, 0] = 1e4
        factual[1, -1, -1] = 10000
        replay = model.counterfactual(**batch, future_target=factual)
        torch.testing.assert_close(
            replay, factual[:, None].expand_as(replay), atol=0, rtol=0
        )


@torch.no_grad()
def test_missing_shock_is_resampled_only_where_needed(mediation_model):
    model, inputs = mediation_model
    factual = torch.zeros(2, 4, 3)
    factual[0, 1, 0] = float("nan")
    # The masked sentinel must have exactly the same semantics as NaN.
    mask = factual.isfinite().float()
    torch.manual_seed(33)
    draws = model.counterfactual(**inputs, future_target=factual)
    torch.manual_seed(33)
    masked = model.counterfactual(
        **inputs,
        future_target=factual.nan_to_num(nan=99),
        future_observed_values=mask,
    )
    torch.testing.assert_close(draws, masked)
    assert draws[0, :, 1, 0].std() > 0
    observed = mask[:, None].expand_as(draws).bool()
    # This SCM has no temporal effects. A missing outcome cannot perturb
    # its parents, other units, or later outcomes.
    torch.testing.assert_close(
        draws[observed], torch.zeros_like(draws[observed]), atol=1e-5, rtol=0
    )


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
        trainer_kwargs=trainer_options(tmp_path, epochs=2),
    )
    predictor = estimator.train(train_ds)

    path = tmp_path / "predictor"
    path.mkdir()
    predictor.serialize(path)
    predictor_copy = Predictor.deserialize(path)

    # Compare the actual forecast distribution across serialization.
    def sample_sales(net):
        torch.manual_seed(123)
        data = do([x for x, _ in test_pairs], {"promo": 1.0}, H, dag=dag)
        return np.stack([f.samples[..., 2] for f in net.predict(data)])

    np.testing.assert_allclose(
        sample_sales(predictor_copy), sample_sales(predictor)
    )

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
        np.testing.assert_equal(
            fcst.samples, np.broadcast_to(factual_tail, fcst.samples.shape)
        )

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


@torch.no_grad()
def test_paired_total_and_controlled_direct_effects(mediation_model):
    model, inputs = mediation_model
    dose = torch.tensor([[1.0, 0.0, -2.0, 3.0], [-1.0, 2.0, 0.0, 0.5]])

    def intervene(x, mediator=None):
        action = torch.full((2, 4, 3), float("nan"))
        action[..., 1] = x
        if mediator is not None:
            action[..., 2] = mediator
        torch.manual_seed(77)
        return model(**inputs, future_interventions=action)

    baseline = intervene(0)
    treated = intervene(dose)
    # Check the actual quantile pairing independently of Normal.sample().
    torch.manual_seed(77)
    u = torch.rand_like(baseline)
    shocks = torch.distributions.Normal(0, 1).icdf(u)
    torch.testing.assert_close(baseline[..., 2], shocks[..., 2])
    torch.testing.assert_close(
        baseline[..., 0], 3 * shocks[..., 2] + shocks[..., 0]
    )
    # Total effect 3*2 - 1 = 5. Holding M fixed reverses its sign.
    delta = dose[:, None, :].expand_as(baseline[..., 0])
    torch.testing.assert_close(treated[..., 0] - baseline[..., 0], 5 * delta)
    direct = intervene(dose, 0) - intervene(0, 0)
    torch.testing.assert_close(direct[..., 0], -delta)


@torch.no_grad()
def test_counterfactual_preserves_individual_mediated_shocks(mediation_model):
    model, inputs = mediation_model
    factual = torch.linspace(-0.8, 0.8, 24).reshape(2, 4, 3)
    y, x, m = factual.unbind(-1)
    action = torch.full_like(factual, float("nan"))
    action[0, 1:, 1] = 1
    action[1, :, 1] = -1
    action[1, 2, 2] = 0.5
    # Preserve each unit's own shocks, including when the mediator is set.
    x_cf = torch.where(action[..., 1].isnan(), x, action[..., 1])
    m_cf = m + 2 * (x_cf - x)
    m_cf[1, 2] = 0.5
    y_cf = y + 3 * (m_cf - m) - (x_cf - x)
    expected = torch.stack([y_cf, x_cf, m_cf], -1)
    actual = model.counterfactual(
        **inputs, future_target=factual, future_interventions=action
    )
    torch.testing.assert_close(actual, expected[:, None].expand_as(actual))


@torch.no_grad()
def test_counterfactual_intervention_screens_off_descendants():
    """
    In a chain 0 -> 1 -> 2 with lag edges 0 -> 1 and 1 -> 2, intervening on 0
    while clamping 1 to its factual trajectory severs incoming edges into 1
    and must preserve exact factual replay on 2 until the clamp is lifted.
    """
    torch.manual_seed(11)
    dag = CausalDAG.from_edges(
        num_nodes=3,
        edges=[(0, 1), (1, 2)],
        lag_edges=[(0, 1), (1, 2)],
    )
    model = small_model(
        dag, scaling=None, distr_outputs=NormalOutput(), num_parallel_samples=3
    )
    batch = observed_batch(model)
    factual = torch.zeros(2, 4, 3)
    factual[..., 1] = 5.0
    # Extreme tail value exposes any spurious CDF/icdf round-trip on node 2.
    factual[..., 2] = 1e4

    action = torch.full_like(factual, float("nan"))
    action[:, 0, 0] = 10.0
    action[..., 1] = factual[..., 1]
    # Release only the second series at t=2. Re-clamping at t=3 blocks
    # the current path but cannot undo the lagged effect of the release.
    action[1, 2, 1] = float("nan")
    paths = model.counterfactual(
        **batch, future_target=factual, future_interventions=action
    )
    assert torch.isfinite(paths).all()
    replayed = paths[..., 2] == factual[:, None, :, 2]
    expected = torch.tensor([[True] * 4, [True, True, False, False]])
    torch.testing.assert_close(replayed, expected[:, None].expand_as(replayed))
    assert (paths[1, :, 3, 1] == factual[1, 3, 1]).all()


def test_discrete_abduction_under_changed_probability():
    """Given X=0 at p=.5, raising p to .75 switches half the units."""
    torch.manual_seed(13)
    observed = torch.zeros(1, 1)
    factual = torch.distributions.Bernoulli(probs=observed + 0.5)
    changed = torch.distributions.Bernoulli(probs=observed + 0.75)
    noise = abduct_noise(factual, observed, torch.ones_like(observed), 4096)
    assert (predict_from_noise(factual, noise) == 0).all()
    assert predict_from_noise(changed, noise).mean().item() == pytest.approx(
        0.5, abs=0.04
    )


@pytest.mark.parametrize(
    "use_rope,mode", [(True, None), (False, None), (True, "nope")]
)
@pytest.mark.parametrize("window", [3, 32])
@torch.no_grad()
def test_shared_cache_matches_independent_future_paths(use_rope, mode, window):
    """Branch a factual pass into distinct futures without leaking its suffix."""
    torch.manual_seed(38)
    model = cache_transformer(use_rope, window, mode)
    batch, streams, samples, context, steps = 2, 3, 4, 7, 10
    factual = torch.randn(batch * streams, context + steps, 5)
    _, full_cache = model(factual)
    cache = model.decode_cache(
        full_cache, context, samples, streams, steps + 1
    )
    # The context is a view, independent of the number of branches.
    for layer, (key, value, _) in zip(cache, full_cache):
        assert layer.prefix_key.data_ptr() == key.data_ptr()
        assert layer.prefix_value.data_ptr() == value.data_ptr()
    prefix = factual[:, :context].reshape(batch, streams, context, 5)
    prefix = prefix.repeat_interleave(samples, dim=0).flatten(0, 1)
    future = torch.randn(batch * samples * streams, steps, 5)
    expected, _ = model(torch.cat([prefix, future], dim=1))
    for t in range(steps):
        if t == 2:
            # Reject an unrelated token without corrupting the live cache.
            reject_training_step(model, -future[:, t : t + 1], cache)
        actual, cache = model(future[:, t : t + 1], kv_cache=cache)
        torch.testing.assert_close(actual[:, 0], expected[:, context + t])


@torch.no_grad()
def test_seasonal_history_enters_only_at_the_matching_forecast_step():
    torch.manual_seed(44)
    model = small_model(
        CausalDAG.from_edges(num_nodes=1),
        scaling=None,
        distr_outputs=NormalOutput(),
        lags_seq=[12],
        use_inverse_cdf=True,
    )
    inputs = observed_batch(model, batch_size=1)
    # The changed value is outside the six-step attention window.
    # At the third forecast step it is exactly twelve steps old.
    torch.manual_seed(8)
    baseline = model(**inputs, num_parallel_samples=4)
    inputs["past_target"][:, -10, 0] = 10
    torch.manual_seed(8)
    changed = model(**inputs, num_parallel_samples=4)
    torch.testing.assert_close(changed[:, :, :2], baseline[:, :, :2])
    assert not torch.allclose(changed[:, :, 2], baseline[:, :, 2])


@pytest.mark.parametrize("lags_seq", [None, [2, 12]])
@torch.no_grad()
def test_shared_lag_streams_preserve_exclusions_and_reuse_factual_pass(
    lags_seq,
):
    torch.manual_seed(128)
    dag = CausalDAG.from_edges(
        num_nodes=3,
        edges=[(0, 2)],
        lag_edges=[(0, 0), (0, 1), (2, 2)],
    )
    model = small_model(
        dag, scaling=None, distr_outputs=NormalOutput(), lags_seq=lags_seq
    )
    inputs = observed_batch(model)
    inputs["past_target"].normal_()
    factual = model(**inputs, num_parallel_samples=1)[:, 0]
    action = torch.full_like(factual, float("nan"))
    action[..., 2] = 8
    calls = []
    handle = model.transformer.register_forward_pre_hook(
        lambda _, args: calls.append(args[0].shape[:2])
    )
    try:
        result = model.counterfactual(
            **inputs,
            future_target=factual,
            future_interventions=action,
            num_parallel_samples=3,
        )
    finally:
        handle.remove()
    # Two distinct lag masks. One factual pass, then only new tokens.
    assert calls == [(4, 9)] + [(12, 1)] * 3
    torch.testing.assert_close(
        result[..., :2], factual[:, None, :, :2].expand(-1, 3, -1, -1)
    )
    # Exercise the encoder directly through natural sampling as well.
    torch.manual_seed(55)
    original = model(**inputs, num_parallel_samples=3)
    inputs["past_target"][..., 2] += 100
    torch.manual_seed(55)
    changed = model(**inputs, num_parallel_samples=3)
    torch.testing.assert_close(original[..., :2], changed[..., :2])
    assert not torch.allclose(original[..., 2], changed[..., 2])


def test_log_probability_ignores_training_weights_and_beta(mediation_model):
    reference, inputs = mediation_model
    weighted = small_model(
        reference.dag,
        scaling=None,
        structural_num_layers=0,
        distr_outputs=NormalOutput(beta=0.5),
        node_loss_weights=[0, 2, 3],
    )
    weighted.load_state_dict(reference.state_dict())
    with torch.no_grad():
        for net in (weighted, reference):
            net.node_heads[1].args_proj.proj[1].bias.fill_(2)
    future = torch.linspace(-1, 1, 24).reshape(2, 4, 3)
    targets = dict(
        future_target=future,
        future_observed_values=torch.ones_like(future),
        future_only=True,
    )
    assert not torch.allclose(
        weighted.loss(**inputs, **targets), reference.loss(**inputs, **targets)
    )
    torch.testing.assert_close(
        weighted.log_prob(**inputs, future_target=future),
        reference.log_prob(**inputs, future_target=future),
    )


@pytest.mark.parametrize(
    "weights", [[0, 0], [1, float("nan")], [1, float("inf")], [-1, 2]]
)
def test_reject_invalid_training_objective(weights):
    with pytest.raises(ValueError, match="node_loss_weights"):
        CausalDAGEstimator(
            freq="1h",
            prediction_length=3,
            dag=CausalDAG.control_target(),
            node_loss_weights=weights,
        )


def test_missing_parent_excludes_only_incomplete_families(mediation_model):
    model, inputs = mediation_model
    future = torch.linspace(-1, 1, 24).reshape(2, 4, 3)
    observed = torch.ones_like(future)
    observed[0, 0, 2] = 0  # missing M removes M and Y, leaves X
    observed[1, 1, 1] = 0  # missing X removes all three terms
    terms = mediation_nll(future)
    terms[0, 0, [0, 2]] = 0
    terms[1, 1] = 0
    for fill in [float("nan"), 1e6]:
        actual = model.loss(
            **inputs,
            future_target=future.masked_fill(observed == 0, fill),
            future_observed_values=observed,
            future_only=True,
            aggregate_by=torch.sum,
        )
        torch.testing.assert_close(actual, terms.sum((1, 2)))


def test_rare_count_abduction_stays_within_the_observed_atom():
    # Both probabilities are far smaller than 1e-6, in opposite tails.
    counts = torch.tensor([[0.0, 12.0]])
    rate = torch.tensor([[20.0, 1.0]])
    dist = torch.distributions.Poisson(rate)
    noise = abduct_noise(dist, counts, torch.ones_like(counts), 512)
    assert (noise.std(0) > 0).all()
    replay = predict_from_noise(dist, noise)
    torch.testing.assert_close(replay.float(), counts.expand_as(replay))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_student_t_tail_shocks_survive_intervention(dtype):
    df = torch.tensor([[2.01, 3.0, 30.0]], dtype=dtype)
    shocks = torch.tensor([[-1e5, -1e3, -50.0]], dtype=dtype)
    if dtype == torch.float64:
        shocks *= 1e4
    noise = abduct_noise(StudentT(df), shocks, torch.ones_like(shocks))
    # Changing the conditional location and scale preserves each unit's shock.
    changed = StudentT(df, loc=7.0, scale=2.5)
    torch.testing.assert_close(
        predict_from_noise(changed, noise), 7 + 2.5 * shocks
    )


def test_student_t_extreme_lower_tail():
    # For df=2 the inverse has a closed form even where scipy.stats.t.ppf
    # can overflow. Include an ordinary quantile in the same batch.
    u = torch.tensor([1e-300, 1e-250, 0.25], dtype=torch.float64)
    expected = (2 * u - 1) / torch.sqrt(2 * u * (1 - u))
    torch.testing.assert_close(predict_from_noise(StudentT(2.0), u), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quantile_boundaries_stay_finite_and_ordered(dtype):
    u = torch.tensor([0.0, 1.0], dtype=dtype)
    zero = torch.tensor(0.0, dtype=dtype)
    one = torch.tensor(1.0, dtype=dtype)
    for dist in [
        torch.distributions.Normal(zero, one),
        torch.distributions.Laplace(zero, one),
        StudentT(torch.tensor(2.01, dtype=dtype), zero, one),
    ]:
        q = predict_from_noise(dist, u)
        assert torch.isfinite(q).all()
        assert q[0] < 0 < q[1]
        torch.testing.assert_close(-q[0], q[1])

    # Lower-tail StudentT observation whose CDF underflows to 0.0 must still
    # abduct and predict a finite negative value (not +inf).
    high_df = StudentT(torch.tensor(30.0, dtype=dtype), zero, one)
    outlier = torch.tensor([[-1e4]], dtype=dtype)
    noise = abduct_noise(high_df, outlier, torch.ones_like(outlier), 2)
    pred = predict_from_noise(high_df, noise)
    assert torch.isfinite(pred).all() and (pred < 0).all()


def test_lead_time_aligns_validation_and_counterfactual_horizons():
    dag = CausalDAG.control_target()
    estimator = CausalDAGEstimator(
        freq="1h",
        prediction_length=3,
        lead_time=2,
        context_length=4,
        lags_seq=[1],
        dag=dag,
        distr_outputs=NormalOutput(),
        scaling=None,
    )
    module = estimator.create_lightning_module()
    transform = estimator.create_transformation()
    entry = {
        "start": pd.Period("2025-01-01", freq="h"),
        "target": np.arange(30, dtype=np.float32).reshape(2, 15),
    }
    validation = transform + estimator._create_instance_splitter(
        module, "validation"
    )
    window = next(iter(validation.apply([entry], is_train=True)))
    np.testing.assert_array_equal(
        window["future_target"], entry["target"][:, -3:].T
    )
    np.testing.assert_array_equal(
        window["past_target"][-1], entry["target"][:, -6]
    )
    predictor = estimator.create_predictor(transform, module)
    query = counterfactual(
        [entry], {"target": [4, 5, 6]}, 3, dag=dag, lead_time=2
    )
    forecast = next(predictor.predict(query))
    assert forecast.start_date == entry["start"] + 12
    np.testing.assert_array_equal(
        forecast.samples[..., 1],
        np.broadcast_to([4, 5, 6], forecast.samples.shape[:2]),
    )
    np.testing.assert_array_equal(forecast.samples[:, 0, 0], 12)


def test_binary_tail_loss_and_gradient():
    logits = torch.tensor([-24.0, 24.0], requires_grad=True)
    loss = BernoulliOutput().loss(torch.tensor([0.0, 1.0]), (logits,))
    loss.sum().backward()
    tail = torch.tensor([-24.0, -24.0], dtype=torch.float64)
    torch.testing.assert_close(
        loss, torch.log1p(tail.exp()).float(), atol=0, rtol=1e-6
    )
    expected = torch.sigmoid(tail).float() * torch.tensor([1.0, -1.0])
    torch.testing.assert_close(logits.grad, expected, atol=0, rtol=1e-6)


def test_binary_rare_event_replay():
    dist = BernoulliOutput().distribution((torch.tensor([[24., -24.]]),))
    observed = torch.tensor([[0., 1.]])
    noise = abduct_noise(dist, observed, torch.ones_like(observed))
    assert noise[0, 0] <= torch.sigmoid(torch.tensor(-24.0)).double()
    torch.testing.assert_close(
        predict_from_noise(dist, noise).float(), observed
    )

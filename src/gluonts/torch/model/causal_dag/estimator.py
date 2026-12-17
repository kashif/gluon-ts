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

from typing import Any, Dict, Iterable, List, Optional, Union

import torch

from gluonts.core.component import validated
from gluonts.dataset.common import Dataset
from gluonts.dataset.field_names import FieldName
from gluonts.dataset.loader import as_stacked_batches
from gluonts.dataset.stat import calculate_dataset_statistics
from gluonts.itertools import Cyclic
from gluonts.time_feature import (
    TimeFeature,
    time_features_from_frequency_str,
)
from gluonts.torch.distributions import DistributionOutput, StudentTOutput
from gluonts.torch.model.estimator import PyTorchLightningEstimator
from gluonts.torch.model.predictor import PyTorchPredictor
from gluonts.transform import (
    AddAgeFeature,
    AddObservedValuesIndicator,
    AddTimeFeatures,
    AsNumpyArray,
    Chain,
    DummyValueImputation,
    ExpectedNumInstanceSampler,
    InstanceSampler,
    InstanceSplitter,
    MissingValueImputation,
    RemoveFields,
    SetField,
    TestSplitSampler,
    Transformation,
    ValidationSplitSampler,
    VstackFeatures,
)

from .dag import CausalDAG, NodeRef
from .lightning_module import CausalDAGLightningModule
from .module import resolve_loss_weights
from .transform import (
    FACTUAL_TARGET_FIELD,
    INTERVENTIONS_FIELD,
    EnsureInterventions,
)
from .transformer import resolve_positional_encoding

CORE_INPUT_NAMES = [
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "past_target",
    "past_observed_values",
    "future_time_feat",
]

PREDICTION_INPUT_NAMES = CORE_INPUT_NAMES + [
    "future_interventions",
    "future_factual_target",
]

TRAINING_INPUT_NAMES = CORE_INPUT_NAMES + [
    "future_target",
    "future_observed_values",
]


class CausalDAGEstimator(PyTorchLightningEstimator):
    """
    Estimator for training a temporal Structural Causal Model
    (``CausalDAGModel``) over a ``K``-node ``CausalDAG``.

    Models an arbitrary temporal causal DAG over multivariate targets of
    shape ``(K, T)`` with a pre-norm Causal Transformer (RoPE by default and KV-caching)
    and per-node probabilistic structural heads, supporting observational
    forecasting, Pearl's ``do()`` interventions, and Level-3 counterfactuals
    at inference time.

    Parameters
    ----------
    freq
        Frequency of the data to train on and predict.
    prediction_length
        Length of the prediction horizon.
    dag
        ``CausalDAG`` defining the ``K`` endogenous variables and their
        contemporaneous (and optional lagged) causal edges.
    context_length
        Number of past time steps used as context before predicting
        (default: ``prediction_length``).
    d_model
        Embedding / hidden width of the ``CausalTransformer`` (default: ``64``).
    nhead
        Number of attention heads (default: ``4``).
    num_layers
        Number of causal transformer blocks (default: ``2``).
    dim_feedforward
        Hidden width of the transformer feed-forward sublayer
        (default: ``128``).
    dropout
        Dropout rate applied inside the transformer (default: ``0.1``).
    activation
        Feed-forward activation: ``"gelu"``, ``"relu"``, or ``"silu"``
        (default: ``"gelu"``).
    use_rope
        Whether to use Rotary Positional Embeddings instead of sinusoidal
        positional encodings (default: ``True``).
    positional_encoding
        Explicit mode: ``"rope"``, ``"sinusoidal"``, or ``"nope"`` (NoPE).
        Overrides ``use_rope`` when supplied. NoPE keeps time features,
        lagged inputs and the causal attention mask.
    rope_base
        Base wavelength for RoPE frequencies (default: ``10000.0``).
    max_seq_len
        Maximum sequence / KV-cache length (default: ``2048``).
    distr_outputs
        Single ``DistributionOutput`` shared by all nodes or a list of ``K``
        per-node ``DistributionOutput`` instances (default: ``StudentTOutput()``).
    scaling
        Single scaling mode (``"mean"``, ``"std"``, or ``None``) or a list of
        ``K`` per-node scaling modes (default: ``"mean"``).
    default_scale
        Optional default scale for ``MeanScaler``.
    structural_hidden_dim
        Hidden dimension for the per-node structural MLP heads.
    structural_num_layers
        Number of hidden MLP layers in each node's structural head
        (default: ``1``; set to ``0`` for a direct linear projection).
    structural_dropout
        Dropout rate inside structural heads.
    node_loss_weights
        Finite, non-negative training weights by node, with at least one
        positive weight. These do not change the joint log probability.
    lags_seq
        Optional additional history at 1-based offsets from the prediction
        step, e.g. [12, 24] for monthly seasonality. The previous observation
        is always the token input. By default no extra lags are stacked.
    time_features
        Calendar features, inferred from the frequency by default. An
        empty list disables calendar features. The log-scaled series age
        is always included, even with NoPE.
    num_feat_dynamic_real
        Number of dynamic real features in the data.
    num_feat_static_cat
        Number of static categorical features in the data.
    num_feat_static_real
        Number of static real features in the data.
    cardinality
        Number of values of each static categorical feature.
    embedding_dimension
        Dimension of the embeddings for categorical features.
    num_parallel_samples
        Number of evaluation samples per time series during inference.
    use_inverse_cdf
        Sample from uniform quantiles during forecasting. Reset the seed
        before each scenario with the same batch order and sample count
        to share random draws. Requires inverse CDF support for all heads.
    nonnegative_pred_samples
        Whether to clamp sampled (non-intervened) predictions to be
        non-negative (single ``bool`` or list of ``K`` booleans).
    imputation_method
        Missing value imputation method for past/observed targets.
    lr
        Learning rate (default: ``1e-3``).
    weight_decay
        Weight decay (default: ``1e-8``).
    patience
        Patience parameter for ``ReduceLROnPlateau`` scheduler.
    batch_size
        Batch size for training and prediction (default: ``32``).
    num_batches_per_epoch
        Number of batches per training epoch (default: ``50``).
    trainer_kwargs
        Additional keyword arguments forwarded to ``pl.Trainer``.
    train_sampler
        Controls sampling of windows during training.
    validation_sampler
        Controls sampling of windows during validation.
    lead_time
        Number of steps skipped between the end of the context window and the
        start of the prediction window (default: ``0``). As in ``DeepAR``,
        the transition into the first forecast step spans ``lead_time + 1``
        steps.
    """

    @validated()
    def __init__(
        self,
        freq: str,
        prediction_length: int,
        dag: CausalDAG,
        context_length: Optional[int] = None,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_rope: bool = True,
        rope_base: float = 10000.0,
        max_seq_len: int = 2048,
        distr_outputs: Optional[
            Union[
                DistributionOutput,
                List[DistributionOutput],
                Dict[NodeRef, DistributionOutput],
            ]
        ] = None,
        scaling: Union[
            Optional[str], List[Optional[str]], Dict[NodeRef, Optional[str]]
        ] = "mean",
        default_scale: Optional[float] = None,
        structural_hidden_dim: Optional[int] = None,
        structural_num_layers: int = 1,
        structural_dropout: float = 0.0,
        node_loss_weights: Optional[
            Union[List[float], Dict[NodeRef, float]]
        ] = None,
        lags_seq: Optional[List[int]] = None,
        time_features: Optional[List[TimeFeature]] = None,
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        cardinality: Optional[List[int]] = None,
        embedding_dimension: Optional[List[int]] = None,
        num_parallel_samples: int = 100,
        nonnegative_pred_samples: Union[
            bool, List[bool], Dict[NodeRef, bool]
        ] = False,
        imputation_method: Optional[MissingValueImputation] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-8,
        patience: int = 10,
        batch_size: int = 32,
        num_batches_per_epoch: int = 50,
        trainer_kwargs: Optional[Dict[str, Any]] = None,
        train_sampler: Optional[InstanceSampler] = None,
        validation_sampler: Optional[InstanceSampler] = None,
        lead_time: int = 0,
        use_inverse_cdf: bool = False,
        positional_encoding: Optional[str] = None,
    ) -> None:
        if lead_time < 0:
            raise ValueError("lead_time must be non-negative")
        default_trainer_kwargs = {
            "max_epochs": 100,
            "gradient_clip_val": 10.0,
        }
        if trainer_kwargs is not None:
            default_trainer_kwargs.update(trainer_kwargs)
        super().__init__(
            trainer_kwargs=default_trainer_kwargs, lead_time=lead_time
        )

        self.freq = freq
        self.prediction_length = prediction_length
        self.dag = dag
        self.context_length = (
            context_length if context_length is not None else prediction_length
        )
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation
        self.positional_encoding = resolve_positional_encoding(
            use_rope, positional_encoding
        )
        self.use_rope = self.positional_encoding == "rope"
        self.rope_base = rope_base
        self.max_seq_len = max_seq_len
        self.distr_outputs: List[DistributionOutput] = (
            [StudentTOutput() for _ in range(dag.num_nodes)]
            if distr_outputs is None
            else dag.resolve_per_node(distr_outputs, name="distr_outputs")
        )
        self.scaling: List[Optional[str]] = dag.resolve_per_node(
            scaling, name="scaling"
        )
        self.default_scale = default_scale
        self.structural_hidden_dim = structural_hidden_dim
        self.structural_num_layers = structural_num_layers
        self.structural_dropout = structural_dropout
        self.node_loss_weights = resolve_loss_weights(dag, node_loss_weights)
        self.lags_seq = lags_seq
        self.time_features = (
            time_features
            if time_features is not None
            else time_features_from_frequency_str(self.freq)
        )
        self.num_feat_dynamic_real = num_feat_dynamic_real
        self.num_feat_static_cat = num_feat_static_cat
        self.num_feat_static_real = num_feat_static_real
        self.cardinality = (
            cardinality if cardinality and num_feat_static_cat > 0 else [1]
        )
        self.embedding_dimension = embedding_dimension
        self.num_parallel_samples = num_parallel_samples
        self.use_inverse_cdf = use_inverse_cdf
        self.nonnegative_pred_samples: List[bool] = [
            bool(flag)
            for flag in dag.resolve_per_node(
                nonnegative_pred_samples,
                name="nonnegative_pred_samples",
                default=False,
            )
        ]
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.batch_size = batch_size
        self.num_batches_per_epoch = num_batches_per_epoch

        default_dummy = self.distr_outputs[0].value_in_support
        self._dummy_value = default_dummy
        self.imputation_method = (
            imputation_method
            if imputation_method is not None
            else DummyValueImputation(default_dummy)
        )

        self.train_sampler = train_sampler or ExpectedNumInstanceSampler(
            num_instances=1.0, min_future=prediction_length + lead_time
        )
        self.validation_sampler = validation_sampler or ValidationSplitSampler(
            min_future=prediction_length + lead_time
        )

    @classmethod
    def derive_auto_fields(cls, train_iter):
        stats = calculate_dataset_statistics(train_iter)

        return {
            "num_feat_dynamic_real": stats.num_feat_dynamic_real,
            "num_feat_static_cat": len(stats.feat_static_cat),
            "cardinality": [len(cats) for cats in stats.feat_static_cat],
        }

    def create_transformation(self) -> Transformation:
        remove_field_names = []
        if self.num_feat_static_real == 0:
            remove_field_names.append(FieldName.FEAT_STATIC_REAL)
        if self.num_feat_dynamic_real == 0:
            remove_field_names.append(FieldName.FEAT_DYNAMIC_REAL)

        time_feat_inputs: List[str] = []
        time_feat_transforms: List[Transformation] = []
        if len(self.time_features) > 0:
            time_feat_transforms.append(
                AddTimeFeatures(
                    start_field=FieldName.START,
                    target_field=FieldName.TARGET,
                    output_field=FieldName.FEAT_TIME,
                    time_features=self.time_features,
                    pred_length=self.prediction_length + self.lead_time,
                )
            )
            time_feat_inputs.append(FieldName.FEAT_TIME)

        time_feat_transforms.append(
            AddAgeFeature(
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_AGE,
                pred_length=self.prediction_length + self.lead_time,
                log_scale=True,
            )
        )
        time_feat_inputs.append(FieldName.FEAT_AGE)

        if self.num_feat_dynamic_real > 0:
            time_feat_inputs.append(FieldName.FEAT_DYNAMIC_REAL)

        return Chain(
            [RemoveFields(field_names=remove_field_names)]
            + (
                [SetField(output_field=FieldName.FEAT_STATIC_CAT, value=[0])]
                if not self.num_feat_static_cat > 0
                else []
            )
            + (
                [
                    SetField(
                        output_field=FieldName.FEAT_STATIC_REAL, value=[0.0]
                    )
                ]
                if not self.num_feat_static_real > 0
                else []
            )
            + [
                AsNumpyArray(
                    field=FieldName.FEAT_STATIC_CAT,
                    expected_ndim=1,
                    dtype=int,
                ),
                AsNumpyArray(
                    field=FieldName.FEAT_STATIC_REAL,
                    expected_ndim=1,
                ),
                AsNumpyArray(
                    field=FieldName.TARGET,
                    expected_ndim=2,
                ),
                AddObservedValuesIndicator(
                    target_field=FieldName.TARGET,
                    output_field=FieldName.OBSERVED_VALUES,
                    imputation_method=self.imputation_method,
                ),
            ]
            + time_feat_transforms
            + [
                VstackFeatures(
                    output_field=FieldName.FEAT_TIME,
                    input_fields=time_feat_inputs,
                ),
                AsNumpyArray(FieldName.FEAT_TIME, expected_ndim=2),
            ]
        )

    def _create_instance_splitter(
        self, module: CausalDAGLightningModule, mode: str
    ) -> InstanceSplitter:
        assert mode in ["training", "validation", "test"]

        instance_sampler = {
            "training": self.train_sampler,
            "validation": self.validation_sampler,
            "test": TestSplitSampler(),
        }[mode]

        ts_fields = [FieldName.FEAT_TIME, FieldName.OBSERVED_VALUES]
        if mode == "test":
            ts_fields.extend([INTERVENTIONS_FIELD, FACTUAL_TARGET_FIELD])

        return InstanceSplitter(
            target_field=FieldName.TARGET,
            is_pad_field=FieldName.IS_PAD,
            start_field=FieldName.START,
            forecast_start_field=FieldName.FORECAST_START,
            instance_sampler=instance_sampler,
            past_length=module.model._past_length,
            future_length=self.prediction_length,
            lead_time=self.lead_time,
            time_series_fields=ts_fields,
            dummy_value=self._dummy_value,
        )

    def create_training_data_loader(
        self,
        data: Dataset,
        module: CausalDAGLightningModule,
        shuffle_buffer_length: Optional[int] = None,
        **kwargs,
    ) -> Iterable:
        data = Cyclic(data).stream()
        instances = self._create_instance_splitter(module, "training").apply(
            data, is_train=True
        )
        return as_stacked_batches(
            instances,
            batch_size=self.batch_size,
            shuffle_buffer_length=shuffle_buffer_length,
            field_names=TRAINING_INPUT_NAMES,
            output_type=torch.tensor,
            num_batches_per_epoch=self.num_batches_per_epoch,
        )

    def create_validation_data_loader(
        self,
        data: Dataset,
        module: CausalDAGLightningModule,
        **kwargs,
    ) -> Iterable:
        instances = self._create_instance_splitter(module, "validation").apply(
            data, is_train=True
        )
        return as_stacked_batches(
            instances,
            batch_size=self.batch_size,
            field_names=TRAINING_INPUT_NAMES,
            output_type=torch.tensor,
        )

    def create_lightning_module(self) -> CausalDAGLightningModule:
        return CausalDAGLightningModule(
            lr=self.lr,
            weight_decay=self.weight_decay,
            patience=self.patience,
            model_kwargs={
                "freq": self.freq,
                "context_length": self.context_length,
                "prediction_length": self.prediction_length,
                "dag": self.dag,
                "num_feat_dynamic_real": (
                    1 + self.num_feat_dynamic_real + len(self.time_features)
                ),
                "num_feat_static_real": max(1, self.num_feat_static_real),
                "num_feat_static_cat": max(1, self.num_feat_static_cat),
                "cardinality": self.cardinality,
                "embedding_dimension": self.embedding_dimension,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
                "dim_feedforward": self.dim_feedforward,
                "dropout": self.dropout,
                "activation": self.activation,
                "use_rope": self.use_rope,
                "positional_encoding": self.positional_encoding,
                "rope_base": self.rope_base,
                "max_seq_len": self.max_seq_len,
                "distr_outputs": self.distr_outputs,
                "scaling": self.scaling,
                "default_scale": self.default_scale,
                "structural_hidden_dim": self.structural_hidden_dim,
                "structural_num_layers": self.structural_num_layers,
                "structural_dropout": self.structural_dropout,
                "node_loss_weights": self.node_loss_weights,
                "lags_seq": self.lags_seq,
                "num_parallel_samples": self.num_parallel_samples,
                "use_inverse_cdf": self.use_inverse_cdf,
                "nonnegative_pred_samples": self.nonnegative_pred_samples,
            },
        )

    def create_predictor(
        self,
        transformation: Transformation,
        module: CausalDAGLightningModule,
    ) -> PyTorchPredictor:
        ensure_interventions = EnsureInterventions(
            num_nodes=self.dag.num_nodes,
            prediction_length=self.prediction_length,
            lead_time=self.lead_time,
            field=INTERVENTIONS_FIELD,
        )
        ensure_factual_target = EnsureInterventions(
            num_nodes=self.dag.num_nodes,
            prediction_length=self.prediction_length,
            lead_time=self.lead_time,
            field=FACTUAL_TARGET_FIELD,
        )
        prediction_splitter = self._create_instance_splitter(module, "test")

        return PyTorchPredictor(
            input_transform=transformation
            + ensure_interventions
            + ensure_factual_target
            + prediction_splitter,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=module,
            batch_size=self.batch_size,
            prediction_length=self.prediction_length,
            lead_time=self.lead_time,
            device="auto",
        )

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

import math
from typing import (
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn

from gluonts.core.component import validated
from gluonts.model import Input, InputSpec
from gluonts.torch.distributions import DistributionOutput, StudentTOutput
from gluonts.torch.modules.feature import FeatureEmbedder
from gluonts.torch.scaler import MeanScaler, NOPScaler, Scaler, StdScaler
from gluonts.torch.util import (
    lagged_sequence_values,
    take_last,
    unsqueeze_expand,
    weighted_average,
)

from .counterfactual import abduct_noise, predict_from_noise
from .dag import CausalDAG, NodeRef
from .transformer import CausalTransformer, KVCache


class _StructuralHead(nn.Module):
    """
    Per-node structural equation head mapping ``[h_{t, j}, X_{t, Pa(j)}]`` to
    distribution arguments for node ``j``.

    When ``num_layers > 0`` and ``num_parents > 0``, a direct linear skip
    connection from the contemporaneous parent values is concatenated with
    the MLP output before the distribution parameter projection so both
    linear structural effects and nonlinear context-parent interactions
    converge rapidly.
    """

    def __init__(
        self,
        d_model: int,
        num_parents: int,
        distr_output: DistributionOutput,
        hidden_dim: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 0:
            raise ValueError(
                f"`structural_num_layers` must be >= 0, got {num_layers}."
            )

        self.num_layers = num_layers
        in_features = d_model + num_parents

        layers: List[nn.Module] = []
        curr_dim = in_features
        if num_layers > 0:
            hid = hidden_dim if hidden_dim is not None else in_features
            for _ in range(num_layers):
                layers.append(nn.Linear(curr_dim, hid))
                layers.append(nn.GELU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                curr_dim = hid

        self.mlp: nn.Module = (
            nn.Sequential(*layers) if layers else nn.Identity()
        )
        proj_in = curr_dim + (
            num_parents if num_layers > 0 and num_parents > 0 else 0
        )
        self.args_proj = distr_output.get_args_proj(proj_in)

    def forward(
        self, h: torch.Tensor, parent_vals: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, ...]:
        if parent_vals is not None:
            x = torch.cat((h, parent_vals), dim=-1)
        else:
            x = h
        out = self.mlp(x)
        if self.num_layers > 0 and parent_vals is not None:
            out = torch.cat((out, parent_vals), dim=-1)
        return self.args_proj(out)


def _normalize_scaling_mode(mode: Optional[str]) -> Optional[str]:
    if mode is None or mode == "none":
        return None
    if mode in ("mean", "std"):
        return mode
    raise ValueError(
        f"Unsupported scaling mode {mode!r}. "
        "Choose from 'mean', 'std', 'none', or None."
    )


def _build_scaler(
    mode: Optional[str], default_scale: Optional[float] = None
) -> Scaler:
    if mode == "mean":
        return MeanScaler(dim=1, keepdim=True, default_scale=default_scale)
    if mode == "std":
        return StdScaler(dim=1, keepdim=True)
    return NOPScaler(dim=1, keepdim=True)


def resolve_loss_weights(dag: CausalDAG, weights) -> List[float]:
    resolved = dag.resolve_per_node(
        1.0 if weights is None else weights,
        name="node_loss_weights",
        default=1.0,
    )
    if any(not math.isfinite(w) or w < 0 for w in resolved) or not any(
        resolved
    ):
        raise ValueError(
            "node_loss_weights must be finite and non-negative with at least one positive weight"
        )
    return [float(w) for w in resolved]


class _Encoding(NamedTuple):
    hidden: torch.Tensor
    cache: KVCache
    static: torch.Tensor
    log_loc: torch.Tensor
    log_scale: torch.Tensor
    loc: torch.Tensor
    scale: torch.Tensor


class CausalDAGModel(nn.Module):
    """
    Temporal Structural Causal Model (SCM) over a ``K``-node ``CausalDAG``.

    Models the joint distribution of ``K`` endogenous time-series variables
    with:

    * A pre-norm decoder-only ``CausalTransformer`` with KV-caching and a
      choice of rotary (default), sinusoidal or no positional encoding.
    * Per-node probabilistic distribution heads (e.g., ``StudentTOutput``,
      ``NormalOutput``, ``GammaOutput``, ``PoissonOutput``, etc.) evaluated in
      topological order of the contemporaneous DAG.
    * Per-node scaling (``"mean"``, ``"std"``, or ``None``).
    * Optional strict lagged causal graph constraints (``dag.lag_adjacency``)
      that guarantee zero causal effect from non-ancestors across time.
    * Interventional ``do()`` inference via ``future_interventions``: any
      non-NaN entry ``future_interventions[b, k, j] = v`` cuts incoming edges
      to node ``j`` at horizon step ``k``, clamps :math:`X_{T+k, j} = v`, and
      propagates the causal effect to contemporaneous descendants and future
      time steps.

    Parameters
    ----------
    freq
        Frequency string of the time series. Seasonal offsets are opt-in.
    context_length
        Number of past time steps used as context.
    prediction_length
        Number of future time steps to forecast.
    dag
        ``CausalDAG`` defining the ``K`` endogenous variables and their
        contemporaneous (and optional lagged) causal edges.
    num_feat_dynamic_real
        Number of dynamic real features (including time/age features).
    num_feat_static_real
        Number of static real features.
    num_feat_static_cat
        Number of static categorical features.
    cardinality
        Cardinalities of the static categorical features.
    embedding_dimension
        Optional embedding dimensions for static categorical features.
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
        Single ``DistributionOutput`` (shared across all nodes) or a list of
        ``K`` ``DistributionOutput`` objects (one per node). Defaults to
        ``StudentTOutput()`` for all nodes.
    scaling
        Single scaling mode (``"mean"``, ``"std"``, or ``None``) or a list of
        ``K`` per-node scaling modes.
    default_scale
        Optional default scale for ``MeanScaler``.
    structural_hidden_dim
        Hidden width of the per-node structural MLP head. If ``None``,
        defaults to ``d_model``.
    structural_num_layers
        Number of hidden MLP layers in each node's structural head. Use ``0``
        for a direct linear projection.
    structural_dropout
        Dropout rate inside structural heads.
    node_loss_weights
        Finite, non-negative training weights by node, with at least one
        positive weight. These do not change the joint log probability.
    lags_seq
        Optional additional history at 1-based offsets from the prediction
        step, e.g. [12, 24] for monthly seasonality. The previous observation
        is always the token input. By default no extra lags are stacked.
    num_parallel_samples
        Default number of Monte Carlo sample paths to draw in ``forward``.
    use_inverse_cdf
        Sample from uniform quantiles during forecasting. Reset the seed
        before each scenario with the same batch order and sample count
        to share random draws. Requires inverse CDF support for all heads.
    nonnegative_pred_samples
        Whether to clamp sampled (non-intervened) outputs to be non-negative.
        Can be a single ``bool`` or a list of ``K`` booleans.
    """

    _support: torch.Tensor
    _lag_mask: torch.Tensor
    _stream_eye: torch.Tensor

    @validated()
    def __init__(
        self,
        freq: str,
        context_length: int,
        prediction_length: int,
        dag: CausalDAG,
        num_feat_dynamic_real: int,
        num_feat_static_real: int,
        num_feat_static_cat: int,
        cardinality: List[int],
        embedding_dimension: Optional[List[int]] = None,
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
        num_parallel_samples: int = 100,
        nonnegative_pred_samples: Union[
            bool, List[bool], Dict[NodeRef, bool]
        ] = False,
        use_inverse_cdf: bool = False,
        positional_encoding: Optional[str] = None,
    ) -> None:
        super().__init__()
        if context_length < 1:
            raise ValueError(
                f"`context_length` must be >= 1, got {context_length}."
            )
        if prediction_length < 1:
            raise ValueError(
                f"`prediction_length` must be >= 1, got {prediction_length}."
            )

        self.dag = dag
        self.num_nodes = dag.num_nodes
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_feat_dynamic_real = num_feat_dynamic_real
        self.num_feat_static_real = num_feat_static_real
        self.num_feat_static_cat = num_feat_static_cat
        if num_parallel_samples < 1:
            raise ValueError("num_parallel_samples must be positive")
        self.num_parallel_samples = num_parallel_samples
        self.use_inverse_cdf = use_inverse_cdf

        # Per-node distribution outputs
        if distr_outputs is None:
            self.distr_outputs: List[DistributionOutput] = [
                StudentTOutput() for _ in range(self.num_nodes)
            ]
        else:
            self.distr_outputs = dag.resolve_per_node(
                distr_outputs, name="distr_outputs"
            )

        for idx, d_out in enumerate(self.distr_outputs):
            if d_out.event_shape != ():
                raise ValueError(
                    f"Node {idx} distribution output must be scalar "
                    f"(event_shape == ()), got {d_out.event_shape}."
                )

        # Per-node scaling
        resolved_scaling = dag.resolve_per_node(scaling, name="scaling")
        self._scaler_modes = [
            _normalize_scaling_mode(m) for m in resolved_scaling
        ]

        self.scalers: List[Scaler] = [
            _build_scaler(mode, default_scale=default_scale)
            for mode in self._scaler_modes
        ]

        # Per-node non-negativity flags
        self._nonnegative_flags = [
            bool(flag)
            for flag in dag.resolve_per_node(
                nonnegative_pred_samples,
                name="nonnegative_pred_samples",
                default=False,
            )
        ]

        self._node_loss_weights = resolve_loss_weights(dag, node_loss_weights)
        self.register_buffer(
            "_support",
            torch.tensor(
                [d.value_in_support for d in self.distr_outputs],
                dtype=torch.float32,
            ),
            persistent=False,
        )

        # The shifted sequence already supplies the previous observation.
        # Optional features are indexed relative to that sequence.
        if any(lag < 1 for lag in lags_seq or []):
            raise ValueError("Lag indices must be positive.")
        self.lags_seq = [0] + [
            lag - 1 for lag in dict.fromkeys(lags_seq or []) if lag > 1
        ]

        # Static categorical embedder
        self.embedding_dimension = (
            embedding_dimension
            if embedding_dimension is not None
            else [min(50, (cat + 1) // 2) for cat in cardinality]
        )
        self.embedder = FeatureEmbedder(
            cardinalities=cardinality,
            embedding_dims=self.embedding_dimension,
        )

        # Distinct node heads can share a history encoder when they see
        # exactly the same lag parents. Keep stream order deterministic.
        self.num_streams = 1
        if dag.has_lag_constraints:
            parents = [
                tuple(dag.lag_parents(j)) for j in range(self.num_nodes)
            ]
            streams = list(dict.fromkeys(parents))
            self.num_streams = len(streams)
            self._stream_index = [streams.index(p) for p in parents]
            mask = [[i in p for i in range(self.num_nodes)] for p in streams]
            self.register_buffer(
                "_lag_mask", torch.tensor(mask), persistent=False
            )
            self.register_buffer(
                "_stream_eye", torch.eye(self.num_streams), persistent=False
            )

        # Build causal transformer
        self.d_model = d_model
        self.input_size = self._compute_input_size()
        self.transformer = CausalTransformer(
            input_size=self.input_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            use_rope=use_rope,
            positional_encoding=positional_encoding,
            rope_base=rope_base,
            max_seq_len=max_seq_len,
        )

        # Build per-node structural heads
        head_hidden = (
            structural_hidden_dim
            if structural_hidden_dim is not None
            else self.d_model
        )
        self.node_heads = nn.ModuleList(
            [
                _StructuralHead(
                    d_model=self.d_model,
                    num_parents=len(self.dag.parents(j)),
                    distr_output=self.distr_outputs[j],
                    hidden_dim=head_hidden,
                    num_layers=structural_num_layers,
                    dropout=structural_dropout,
                )
                for j in range(self.num_nodes)
            ]
        )

    @property
    def _past_length(self) -> int:
        return self.context_length + max(self.lags_seq)

    def _compute_input_size(self) -> int:
        base = (
            self.num_nodes * len(self.lags_seq)
            + sum(self.embedding_dimension)
            + self.num_feat_static_real
            + 2 * self.num_nodes  # log_abs_loc and log_scale per node
            + self.num_feat_dynamic_real
        )
        if self.dag.has_lag_constraints:
            base += self.num_streams  # one-hot history stream indicator
        return base

    def describe_inputs(self, batch_size: int = 1) -> InputSpec:
        return InputSpec(
            {
                "feat_static_cat": Input(
                    shape=(batch_size, self.num_feat_static_cat),
                    dtype=torch.long,
                ),
                "feat_static_real": Input(
                    shape=(batch_size, self.num_feat_static_real),
                    dtype=torch.float,
                ),
                "past_time_feat": Input(
                    shape=(
                        batch_size,
                        self._past_length,
                        self.num_feat_dynamic_real,
                    ),
                    dtype=torch.float,
                ),
                "past_target": Input(
                    shape=(batch_size, self._past_length, self.num_nodes),
                    dtype=torch.float,
                ),
                "past_observed_values": Input(
                    shape=(batch_size, self._past_length, self.num_nodes),
                    dtype=torch.float,
                ),
                "future_time_feat": Input(
                    shape=(
                        batch_size,
                        self.prediction_length,
                        self.num_feat_dynamic_real,
                    ),
                    dtype=torch.float,
                ),
            },
            torch.zeros,
        )

    def _scale_context(
        self,
        context: torch.Tensor,
        observed_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scaled_parts = []
        loc_parts = []
        scale_parts = []
        for j in range(self.num_nodes):
            scaled_j, loc_j, scale_j = self.scalers[j](
                context[:, :, j : j + 1],
                observed_context[:, :, j : j + 1],
            )
            scaled_parts.append(scaled_j)
            loc_parts.append(loc_j)
            scale_parts.append(scale_j)
        return (
            torch.cat(scaled_parts, dim=-1),
            torch.cat(loc_parts, dim=-1),
            torch.cat(scale_parts, dim=-1),
        )

    def _node_loc_scale(
        self,
        j: int,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        mode = self._scaler_modes[j]
        if mode is None:
            return None, None
        if mode == "mean":
            return None, scale[:, :, j]
        return loc[:, :, j], scale[:, :, j]

    def _build_static_components(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded_cat = self.embedder(feat_static_cat)
        base_static = torch.cat((embedded_cat, feat_static_real), dim=-1)
        log_abs_loc = loc.squeeze(1).abs().log1p()
        log_scale = scale.squeeze(1).log()
        return base_static, log_abs_loc, log_scale

    def _assemble_transformer_inputs(
        self,
        lags: torch.Tensor,  # (B, L, K, num_lags)
        time_feat: torch.Tensor,  # (B, L, D_time)
        base_static: torch.Tensor,  # (B, D_base_static)
        log_abs_loc: torch.Tensor,  # (B, K)
        log_scale: torch.Tensor,  # (B, K)
    ) -> torch.Tensor:
        bsz, seq_len, num_nodes, num_lags = lags.shape
        if not self.dag.has_lag_constraints:
            lags_flat = lags.reshape(bsz, seq_len, num_nodes * num_lags)
            static_feat = torch.cat(
                (base_static, log_abs_loc, log_scale), dim=-1
            )
            expanded_static = unsqueeze_expand(
                static_feat, dim=1, size=seq_len
            )
            return torch.cat((lags_flat, expanded_static, time_feat), dim=-1)

        groups = self.num_streams
        mask = self._lag_mask.to(dtype=lags.dtype)
        masked = lags.unsqueeze(1) * mask[None, :, None, :, None]
        static = torch.cat(
            (
                base_static[:, None].expand(-1, groups, -1),
                log_abs_loc[:, None] * mask,
                log_scale[:, None] * mask,
                self._stream_eye.to(dtype=lags.dtype).expand(bsz, -1, -1),
            ),
            dim=-1,
        )
        combined = torch.cat(
            (
                masked.flatten(-2),
                static[:, :, None].expand(-1, -1, seq_len, -1),
                time_feat[:, None].expand(-1, groups, -1, -1),
            ),
            dim=-1,
        )
        return combined.flatten(0, 1)

    def _run_transformer(
        self,
        lags: torch.Tensor,
        time_feat: torch.Tensor,
        base_static: torch.Tensor,
        log_abs_loc: torch.Tensor,
        log_scale: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        bsz, seq_len = lags.shape[0], lags.shape[1]
        transformer_in = self._assemble_transformer_inputs(
            lags=lags,
            time_feat=time_feat,
            base_static=base_static,
            log_abs_loc=log_abs_loc,
            log_scale=log_scale,
        )
        h, new_cache = self.transformer(transformer_in, kv_cache=kv_cache)
        if self.dag.has_lag_constraints:
            h = h.reshape(bsz, self.num_streams, seq_len, -1)
        return h, new_cache

    def _node_hidden(self, h: torch.Tensor, j: int) -> torch.Tensor:
        if self.dag.has_lag_constraints:
            return h[:, self._stream_index[j], :, :]
        return h

    def _node_distribution(
        self,
        j: int,
        hidden: torch.Tensor,
        parents: Optional[torch.Tensor],
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.distributions.Distribution:
        params = self.node_heads[j](self._node_hidden(hidden, j), parents)
        node_loc, node_scale = self._node_loc_scale(j, loc, scale)
        return self.distr_outputs[j].distribution(
            params, loc=node_loc, scale=node_scale
        )

    def _encode(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: Optional[torch.Tensor] = None,
    ) -> _Encoding:
        context = past_target[:, -self.context_length :, :]
        observed_context = past_observed_values[:, -self.context_length :, :]

        scaled_context, loc, scale = self._scale_context(
            context, observed_context
        )
        future_len = future_time_feat.shape[1]
        if future_len > 1:
            assert future_target is not None
            scaled_future_prefix = (
                future_target[:, : future_len - 1, :] - loc
            ) / scale
            seq_input = torch.cat(
                (scaled_context, scaled_future_prefix), dim=1
            )
        else:
            seq_input = scaled_context

        if len(self.lags_seq) == 1:
            lags = seq_input.unsqueeze(-1)
        else:
            prior_input = (
                past_target[:, : -self.context_length, :] - loc
            ) / scale
            lags = lagged_sequence_values(
                self.lags_seq, prior_input, seq_input, dim=1
            )

        time_feat = torch.cat(
            (
                take_last(past_time_feat, dim=1, num=self.context_length - 1),
                future_time_feat,
            ),
            dim=1,
        )

        base_static, log_abs_loc, log_scale = self._build_static_components(
            feat_static_cat=feat_static_cat,
            feat_static_real=feat_static_real,
            loc=loc,
            scale=scale,
        )
        hidden, cache = self._run_transformer(
            lags, time_feat, base_static, log_abs_loc, log_scale
        )
        return _Encoding(
            hidden, cache, base_static, log_abs_loc, log_scale, loc, scale
        )

    def _rollout(
        self,
        encoding: _Encoding,
        past_target: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_interventions: Optional[torch.Tensor] = None,
        abducted_noise: Optional[Sequence[torch.Tensor]] = None,
        num_parallel_samples: Optional[int] = None,
    ) -> torch.Tensor:
        if num_parallel_samples is None:
            num_parallel_samples = self.num_parallel_samples
        if num_parallel_samples < 1:
            raise ValueError("num_parallel_samples must be positive")

        # Draw once before any parameter-dependent sampling. Rejection
        # samplers otherwise consume different numbers of draws across worlds.
        if self.use_inverse_cdf and abducted_noise is None:
            abducted_noise = (
                past_target.new_empty(
                    past_target.shape[0] * num_parallel_samples,
                    self.prediction_length,
                    self.num_nodes,
                )
                .uniform_()
                .unbind(-1)
            )

        (
            hidden,
            cache,
            base_static,
            log_abs_loc,
            log_scale,
            loc,
            scale,
        ) = encoding
        # A teacher-forced encoding also contains factual horizon states.
        # The first forecast token is the last one shared by all scenarios.
        prefix = hidden[..., self.context_length - 1 : self.context_length, :]
        h_k = prefix.repeat_interleave(num_parallel_samples, dim=0)
        repeated_cache = self.transformer.decode_cache(
            cache,
            self.context_length,
            num_parallel_samples,
            self.num_streams,
            self.prediction_length,
        )
        repeated_loc = loc.repeat_interleave(num_parallel_samples, dim=0)
        repeated_scale = scale.repeat_interleave(num_parallel_samples, dim=0)
        repeated_base_static = base_static.repeat_interleave(
            num_parallel_samples, dim=0
        )
        repeated_log_abs_loc = log_abs_loc.repeat_interleave(
            num_parallel_samples, dim=0
        )
        repeated_log_scale = log_scale.repeat_interleave(
            num_parallel_samples, dim=0
        )
        repeated_time_feat = future_time_feat.repeat_interleave(
            num_parallel_samples, dim=0
        )
        # Historical lag values are shared too. Keep only generated
        # steps per sample instead of concatenating the full past each time.
        history = (
            (past_target - loc) / scale if len(self.lags_seq) > 1 else None
        )
        generated: List[torch.Tensor] = []

        repeated_interventions = (
            future_interventions.repeat_interleave(num_parallel_samples, dim=0)
            if future_interventions is not None
            else None
        )

        topo_order = self.dag.topological_order
        future_samples: List[torch.Tensor] = []

        for k in range(self.prediction_length):
            if k > 0:
                if history is None:
                    step_lags = generated[-1][:, None, :, None]
                else:
                    step_lags = torch.stack(
                        [
                            generated[k - 1 - lag]
                            if lag < k
                            else history[:, k - 1 - lag].repeat_interleave(
                                num_parallel_samples, 0
                            )
                            for lag in self.lags_seq
                        ],
                        dim=-1,
                    ).unsqueeze(1)
                h_k, repeated_cache = self._run_transformer(
                    lags=step_lags,
                    time_feat=repeated_time_feat[:, k : k + 1, :],
                    base_static=repeated_base_static,
                    log_abs_loc=repeated_log_abs_loc,
                    log_scale=repeated_log_scale,
                    kv_cache=repeated_cache,
                )

            raw_nodes: List[Optional[torch.Tensor]] = [None] * self.num_nodes
            scaled_nodes: List[Optional[torch.Tensor]] = [
                None
            ] * self.num_nodes

            for j in topo_order:
                parents_j = self.dag.parents(j)
                parent_vals = (
                    torch.cat(
                        [scaled_nodes[p] for p in parents_j],  # type: ignore[misc]
                        dim=-1,
                    )
                    if parents_j
                    else None
                )

                distr_j = self._node_distribution(
                    j, h_k, parent_vals, repeated_loc, repeated_scale
                )
                if abducted_noise is not None:
                    sample_j = predict_from_noise(
                        distr_j, abducted_noise[j][:, k : k + 1]
                    ).to(past_target.dtype)
                else:
                    sample_j = distr_j.sample()  # (B * S, 1)

                if self._nonnegative_flags[j]:
                    sample_j = torch.relu(sample_j)

                if repeated_interventions is not None:
                    interv_j = repeated_interventions[:, k : k + 1, j]
                    val_j = torch.where(
                        torch.isnan(interv_j), sample_j, interv_j
                    )
                else:
                    val_j = sample_j

                scaled_val_j = (
                    val_j - repeated_loc[:, :, j]
                ) / repeated_scale[:, :, j]
                raw_nodes[j] = val_j.unsqueeze(-1)
                scaled_nodes[j] = scaled_val_j.unsqueeze(-1)

            x_k_raw = torch.cat(raw_nodes, dim=-1)  # type: ignore[arg-type]
            x_k_scaled = torch.cat(scaled_nodes, dim=-1)  # type: ignore[arg-type]
            future_samples.append(x_k_raw)
            generated.append(x_k_scaled.squeeze(1))

        samples = torch.cat(future_samples, dim=1)
        return samples.reshape(
            -1, num_parallel_samples, self.prediction_length, self.num_nodes
        )

    def affected_mask(
        self,
        future_target: torch.Tensor,
        future_interventions: torch.Tensor,
        future_observed_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Propagate missing entries and changed clamps through the DAG."""
        missing = torch.isnan(future_target)
        if future_observed_values is not None:
            missing |= future_observed_values <= 0
        intervened = ~torch.isnan(future_interventions)
        affected = missing | (
            intervened & (future_interventions != future_target)
        )
        history = torch.zeros_like(affected[:, 0])
        for k in range(self.prediction_length):
            current = affected[:, k]
            for j in self.dag.topological_order:
                parent_affected = torch.zeros_like(current[:, j])
                for parent in self.dag.lag_parents(j):
                    parent_affected |= history[:, parent]
                for parent in self.dag.parents(j):
                    parent_affected |= current[:, parent]
                # Pearl's do() cuts incoming edges, so clamping a node to its
                # factual value screens off its descendants from upstream changes.
                current[:, j] |= parent_affected & ~intervened[:, k, j]
            history |= current
        return affected

    @torch.no_grad()
    def counterfactual(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: torch.Tensor,
        future_observed_values: Optional[torch.Tensor] = None,
        future_interventions: Optional[torch.Tensor] = None,
        num_parallel_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute Pearl Level-3 counterfactual trajectories via
        **Abduction -> Action -> Prediction**.

        Given a factual observed horizon ``future_target`` (shape
        ``(B, prediction_length, K)``), recovers each node's exogenous noise
        ``u`` under the factual conditional distributions, applies any finite
        ``future_interventions`` (mutilating incoming causal edges), and
        unrolls the DAG forward while holding the abducted exogenous noise
        fixed.

        Parameters
        ----------
        feat_static_cat
            Shape ``(B, num_feat_static_cat)``.
        feat_static_real
            Shape ``(B, num_feat_static_real)``.
        past_time_feat
            Shape ``(B, past_length, num_feat_dynamic_real)``.
        past_target
            Shape ``(B, past_length, K)``.
        past_observed_values
            Shape ``(B, past_length, K)``.
        future_time_feat
            Shape ``(B, prediction_length, num_feat_dynamic_real)``.
        future_target
            Factual observed horizon of shape ``(B, prediction_length, K)``.
            ``NaN`` entries are treated as unobserved (fresh exogenous noise
            is drawn for those entries).
        future_observed_values
            Optional binary mask of shape ``(B, prediction_length, K)``. If
            ``None``, inferred from ``~torch.isnan(future_target)``.
        future_interventions
            Optional alternative scenario of shape
            ``(B, prediction_length, K)`` where ``NaN`` keeps the node
            unintervened and finite values apply Pearl's ``do()`` operator.
        num_parallel_samples
            Number of counterfactual trajectories per batch element (relevant
            when discrete or unobserved nodes require posterior noise
            sampling).

        Returns
        -------
        torch.Tensor
            Counterfactual trajectories of shape
            ``(B, num_parallel_samples, prediction_length, K)``.
        """
        if num_parallel_samples is None:
            num_parallel_samples = self.num_parallel_samples
        if num_parallel_samples < 1:
            raise ValueError("num_parallel_samples must be positive")

        if future_observed_values is None:
            obs = (~torch.isnan(future_target)).to(dtype=future_target.dtype)
        else:
            obs = future_observed_values * (~torch.isnan(future_target)).to(
                dtype=future_target.dtype
            )

        safe_future_target = torch.where(obs > 0, future_target, self._support)

        encoding = self._encode(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat,
            safe_future_target,
        )
        h_future = encoding.hidden[..., -self.prediction_length :, :]
        scaled_factual = (safe_future_target - encoding.loc) / encoding.scale
        u_nodes: List[torch.Tensor] = []
        for j in range(self.num_nodes):
            parents_j = self.dag.parents(j)
            parent_vals = (
                scaled_factual[:, :, parents_j] if parents_j else None
            )
            distr_j = self._node_distribution(
                j, h_future, parent_vals, encoding.loc, encoding.scale
            )
            u_j = abduct_noise(
                distr=distr_j,
                observed_value=safe_future_target[:, :, j],
                observed_mask=obs[:, :, j],
                num_samples=num_parallel_samples,
            )
            u_nodes.append(u_j)

        # Replay unaffected observations exactly. Tail probabilities can
        # saturate, so even an unchanged distribution may lose the factual
        # value in a CDF/quantile round trip. Attention can use any earlier
        # step of a lag parent. Missing values also start a new trajectory.
        if future_interventions is None:
            future_interventions = torch.full_like(future_target, float("nan"))
        affected = self.affected_mask(
            future_target, future_interventions, obs
        )
        future_interventions = torch.where(
            affected, future_interventions, future_target
        )

        # Reuse the context already encoded in the factual pass.
        return self._rollout(
            encoding=encoding,
            past_target=past_target,
            future_time_feat=future_time_feat,
            future_interventions=future_interventions,
            abducted_noise=u_nodes,
            num_parallel_samples=num_parallel_samples,
        )

    @torch.no_grad()
    def forward(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_interventions: Optional[torch.Tensor] = None,
        future_factual_target: Optional[torch.Tensor] = None,
        num_parallel_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Produce observational (Level 1), interventional (Level 2), or
        counterfactual (Level 3) sample forecasts.

        Parameters
        ----------
        feat_static_cat
            Shape ``(B, num_feat_static_cat)``.
        feat_static_real
            Shape ``(B, num_feat_static_real)``.
        past_time_feat
            Shape ``(B, past_length, num_feat_dynamic_real)``.
        past_target
            Shape ``(B, past_length, K)``.
        past_observed_values
            Shape ``(B, past_length, K)``.
        future_time_feat
            Shape ``(B, prediction_length, num_feat_dynamic_real)``.
        future_interventions
            Optional tensor of shape ``(B, prediction_length, K)``. ``NaN``
            indicates natural/observational sampling; any finite value clamps
            that node via Pearl's ``do()`` operator and propagates the effect
            to contemporaneous descendants and future time steps.
        future_factual_target
            Optional factual observed horizon of shape
            ``(B, prediction_length, K)``. When provided and containing
            finite values, executes Pearl's Level-3 counterfactual algorithm
            (Abduction -> Action -> Prediction) instead of fresh sampling.
        num_parallel_samples
            Number of trajectories to draw per batch element.

        Returns
        -------
        torch.Tensor
            Sample trajectories of shape
            ``(B, num_parallel_samples, prediction_length, K)``.
        """
        if (
            future_factual_target is not None
            and not torch.isnan(future_factual_target).all()
        ):
            return self.counterfactual(
                feat_static_cat=feat_static_cat,
                feat_static_real=feat_static_real,
                past_time_feat=past_time_feat,
                past_target=past_target,
                past_observed_values=past_observed_values,
                future_time_feat=future_time_feat,
                future_target=future_factual_target,
                future_observed_values=None,
                future_interventions=future_interventions,
                num_parallel_samples=num_parallel_samples,
            )

        encoding = self._encode(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat[:, :1],
        )
        return self._rollout(
            encoding=encoding,
            past_target=past_target,
            future_time_feat=future_time_feat,
            future_interventions=future_interventions,
            abducted_noise=None,
            num_parallel_samples=num_parallel_samples,
        )

    def loss(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: torch.Tensor,
        future_observed_values: torch.Tensor,
        future_only: bool = False,
        aggregate_by: Callable = torch.mean,
    ) -> torch.Tensor:
        """Weighted training objective, excluding incomplete local families.

        Each output controls its loss space. For ordinary continuous NLL,
        the context-only affine transform adds log(scale) to the loss but
        leaves parameter gradients unchanged. Keep discrete observations
        on their original support and preserve explicit beta weighting.
        """
        return self._score(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat,
            future_target,
            future_observed_values,
            future_only,
            aggregate_by,
            likelihood=False,
        )

    def _score(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: torch.Tensor,
        future_observed_values: torch.Tensor,
        future_only: bool = False,
        aggregate_by: Callable = torch.mean,
        *,
        likelihood: bool,
    ) -> torch.Tensor:
        if aggregate_by not in (torch.sum, torch.mean):
            raise ValueError("aggregate_by must be torch.sum or torch.mean")
        # Masked placeholders must not become teacher-forced future lags.
        future_target = torch.where(
            future_observed_values > 0, future_target, self._support
        )
        encoding = self._encode(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat,
            future_target,
        )
        h, loc, scale = encoding.hidden, encoding.loc, encoding.scale
        context_target = take_last(
            past_target, dim=1, num=self.context_length - 1
        )
        target_seq = torch.cat((context_target, future_target), dim=1)
        context_observed = take_last(
            past_observed_values, dim=1, num=self.context_length - 1
        )
        observed_seq = torch.cat(
            (context_observed, future_observed_values), dim=1
        )
        scaled_target_seq = (target_seq - loc) / scale

        if future_only:
            h = h[..., -self.prediction_length :, :]
            target_seq = target_seq[:, -self.prediction_length :, :]
            observed_seq = observed_seq[:, -self.prediction_length :, :]
            scaled_target_seq = scaled_target_seq[
                :, -self.prediction_length :, :
            ]

        total_loss: Optional[torch.Tensor] = None
        for j in range(self.num_nodes):
            weight_j = 1.0 if likelihood else self._node_loss_weights[j]
            if weight_j == 0.0:
                continue

            parents_j = self.dag.parents(j)
            parent_vals = (
                scaled_target_seq[:, :, parents_j] if parents_j else None
            )

            obs_j = observed_seq[:, :, j]
            if parents_j:
                # A conditional density needs each of its current parents.
                # Other families at the same time can still be scored.
                obs_j = obs_j * (observed_seq[:, :, parents_j] > 0).all(-1)
            safe_target_j = torch.where(
                obs_j > 0, target_seq[:, :, j], self._support[j]
            )
            if likelihood:
                # Training losses may include beta weighting or other scores.
                distribution = self._node_distribution(
                    j, h, parent_vals, loc, scale
                )
                node_nll = -distribution.log_prob(safe_target_j)
            else:
                params = self.node_heads[j](
                    self._node_hidden(h, j), parent_vals
                )
                loc_j, scale_j = self._node_loc_scale(j, loc, scale)
                node_nll = self.distr_outputs[j].loss(
                    target=safe_target_j,
                    distr_args=params,
                    loc=loc_j,
                    scale=scale_j,
                )

            if aggregate_by is torch.sum:
                masked_nll = torch.where(
                    obs_j > 0, node_nll * obs_j, torch.zeros_like(node_nll)
                )
                node_loss = masked_nll.sum(dim=1)
            else:
                node_loss = weighted_average(node_nll, weights=obs_j, dim=1)

            weighted_node_loss = weight_j * node_loss
            total_loss = (
                weighted_node_loss
                if total_loss is None
                else total_loss + weighted_node_loss
            )

        assert total_loss is not None
        return total_loss

    def log_prob(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the exact joint log-probability of ``future_target`` under
        the temporal causal DAG.
        """
        return -self._score(
            likelihood=True,
            feat_static_cat=feat_static_cat,
            feat_static_real=feat_static_real,
            past_time_feat=past_time_feat,
            past_target=past_target,
            past_observed_values=past_observed_values,
            future_time_feat=future_time_feat,
            future_target=future_target,
            future_observed_values=torch.ones_like(future_target),
            future_only=True,
            aggregate_by=torch.sum,
        )

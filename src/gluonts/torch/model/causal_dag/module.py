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

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from gluonts.core.component import validated
from gluonts.model import Input, InputSpec
from gluonts.time_feature import get_lags_for_frequency
from gluonts.torch.distributions import DistributionOutput, StudentTOutput
from gluonts.torch.modules.feature import FeatureEmbedder
from gluonts.torch.scaler import MeanScaler, NOPScaler, Scaler, StdScaler
from gluonts.torch.util import (
    lagged_sequence_values,
    take_last,
    unsqueeze_expand,
    weighted_average,
)

from .backbone import (
    CausalTransformerConfig,
    TemporalBackbone,
    TemporalBackboneConfig,
)
from .dag import CausalDAG, NodeRef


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
        backbone_dim: int,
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

        self.num_parents = num_parents
        self.num_layers = num_layers
        in_features = backbone_dim + num_parents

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

        self.mlp: nn.Module = nn.Sequential(*layers) if layers else nn.Identity()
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


class CausalDAGModel(nn.Module):
    """
    Temporal Structural Causal Model (SCM) over a ``K``-node ``CausalDAG``.

    This generalizes Causal DeepAR from a 2-node RNN (``control -> target``)
    to an arbitrary ``K``-node temporal causal DAG with:

    * A pluggable causal sequence backbone (defaulting to a pre-norm
      ``CausalTransformerBackbone`` with RoPE and KV-caching, or an
      ``RNNBackbone`` for LSTM/GRU parity).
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
        Frequency string of the time series (used for default lags).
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
    backbone
        Pluggable ``TemporalBackboneConfig``. Defaults to
        ``CausalTransformerConfig()``.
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
        defaults to ``backbone.output_size``.
    structural_num_layers
        Number of hidden MLP layers in each node's structural head. Use ``0``
        for a direct linear projection (matching original CausalDeepAR).
    structural_dropout
        Dropout rate inside structural heads.
    node_loss_weights
        Optional list of ``K`` non-negative loss weights per node.
    lags_seq
        List of 1-indexed lag indices (e.g., ``[1, 2, 24]``).
    num_parallel_samples
        Default number of Monte Carlo sample paths to draw in ``forward``.
    nonnegative_pred_samples
        Whether to clamp sampled (non-intervened) outputs to be non-negative.
        Can be a single ``bool`` or a list of ``K`` booleans.
    """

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
        backbone: Optional[TemporalBackboneConfig] = None,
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
        self.num_parallel_samples = num_parallel_samples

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

        # Per-node loss weights
        if node_loss_weights is None:
            self._node_loss_weights = [1.0] * self.num_nodes
        else:
            resolved_weights = dag.resolve_per_node(
                node_loss_weights, name="node_loss_weights", default=1.0
            )
            if any(w < 0.0 for w in resolved_weights):
                raise ValueError("`node_loss_weights` must be non-negative.")
            self._node_loss_weights = [float(w) for w in resolved_weights]

        # Lags (convert 1-indexed lags to 0-indexed shifted lags for lagged_sequence_values)
        raw_lags = (
            lags_seq
            if lags_seq is not None
            else get_lags_for_frequency(freq_str=freq)
        )
        if not raw_lags or any(l < 1 for l in raw_lags):
            raise ValueError(
                f"`lags_seq` must be a non-empty list of positive integers, "
                f"got {raw_lags}."
            )
        self.lags_seq = [l - 1 for l in raw_lags]
        self.past_length = self.context_length + max(self.lags_seq)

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

        # Optional lagged causal mask buffer
        if self.dag.has_lag_constraints:
            assert self.dag.lag_adjacency is not None
            # lag_mask[j, i] = 1 if node i's past can influence node j
            lag_mask = torch.tensor(
                self.dag.lag_adjacency, dtype=torch.float32
            ).transpose(0, 1)  # (K_dst, K_src)
            self.register_buffer("_lag_mask", lag_mask, persistent=False)
            self.register_buffer(
                "_node_eye",
                torch.eye(self.num_nodes, dtype=torch.float32),
                persistent=False,
            )

        # Build pluggable causal temporal backbone
        backbone_config = (
            backbone if backbone is not None else CausalTransformerConfig()
        )
        self.backbone_input_size = self._compute_backbone_input_size()
        self.backbone: TemporalBackbone = backbone_config.build(
            self.backbone_input_size
        )

        # Build per-node structural heads
        head_hidden = (
            structural_hidden_dim
            if structural_hidden_dim is not None
            else self.backbone.output_size
        )
        self.node_heads = nn.ModuleList(
            [
                _StructuralHead(
                    backbone_dim=self.backbone.output_size,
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

    def _compute_backbone_input_size(self) -> int:
        base = (
            self.num_nodes * len(self.lags_seq)
            + sum(self.embedding_dimension)
            + self.num_feat_static_real
            + 2 * self.num_nodes  # log_abs_loc and log_scale per node
            + self.num_feat_dynamic_real
        )
        if self.dag.has_lag_constraints:
            base += self.num_nodes  # one-hot target node indicator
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

    def _assemble_backbone_inputs(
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
            expanded_static = unsqueeze_expand(static_feat, dim=1, size=seq_len)
            return torch.cat((lags_flat, expanded_static, time_feat), dim=-1)

        # Strict lagged causal graph mode: one masked stream per destination node j.
        # _lag_mask has shape (K_dst, K_src)
        mask = self._lag_mask.to(dtype=lags.dtype)
        # (B, K_dst, L, K_src, num_lags)
        masked_lags = lags.unsqueeze(1) * mask[None, :, None, :, None]
        masked_lags_flat = masked_lags.reshape(
            bsz, num_nodes, seq_len, num_nodes * num_lags
        )

        # Mask per-node loc/scale stats too so non-lag-parents cannot leak via scaler
        masked_loc = log_abs_loc.unsqueeze(1) * mask[None, :, :]  # (B, K, K)
        masked_scale = log_scale.unsqueeze(1) * mask[None, :, :]  # (B, K, K)
        exp_base_static = unsqueeze_expand(base_static, dim=1, size=num_nodes)
        node_eye = self._node_eye.to(dtype=lags.dtype).unsqueeze(0).expand(
            bsz, -1, -1
        )
        per_node_static = torch.cat(
            (exp_base_static, masked_loc, masked_scale, node_eye), dim=-1
        )
        exp_per_node_static = unsqueeze_expand(
            per_node_static, dim=2, size=seq_len
        )
        exp_time_feat = unsqueeze_expand(time_feat, dim=1, size=num_nodes)

        # (B, K_dst, L, D_in) -> (B * K_dst, L, D_in)
        combined = torch.cat(
            (masked_lags_flat, exp_per_node_static, exp_time_feat), dim=-1
        )
        return combined.reshape(bsz * num_nodes, seq_len, -1)

    def _run_backbone(
        self,
        lags: torch.Tensor,
        time_feat: torch.Tensor,
        base_static: torch.Tensor,
        log_abs_loc: torch.Tensor,
        log_scale: torch.Tensor,
        state: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        bsz, seq_len = lags.shape[0], lags.shape[1]
        backbone_in = self._assemble_backbone_inputs(
            lags=lags,
            time_feat=time_feat,
            base_static=base_static,
            log_abs_loc=log_abs_loc,
            log_scale=log_scale,
        )
        h, new_state = self.backbone(backbone_in, state=state)
        if self.dag.has_lag_constraints:
            h = h.reshape(bsz, self.num_nodes, seq_len, -1)
        return h, new_state

    def _node_hidden(self, h: torch.Tensor, j: int) -> torch.Tensor:
        if self.dag.has_lag_constraints:
            return h[:, j, :, :]
        return h

    def _prepare_sequence_inputs(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_target: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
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

        prior_input = (
            past_target[:, : -self.context_length, :] - loc
        ) / scale

        lags = lagged_sequence_values(
            self.lags_seq, prior_input, seq_input, dim=1
        )

        time_feat = torch.cat(
            (
                take_last(
                    past_time_feat, dim=1, num=self.context_length - 1
                ),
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
        return (
            lags,
            time_feat,
            base_static,
            log_abs_loc,
            log_scale,
            loc,
            scale,
        )

    def forward(
        self,
        feat_static_cat: torch.Tensor,
        feat_static_real: torch.Tensor,
        past_time_feat: torch.Tensor,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        future_time_feat: torch.Tensor,
        future_interventions: Optional[torch.Tensor] = None,
        num_parallel_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Produce interventional or observational sample forecasts.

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
        num_parallel_samples
            Number of Monte Carlo trajectories to draw per batch element.

        Returns
        -------
        torch.Tensor
            Sample trajectories of shape
            ``(B, num_parallel_samples, prediction_length, K)``.
        """
        if num_parallel_samples is None:
            num_parallel_samples = self.num_parallel_samples

        # Prefill context + first future step (k = 0)
        (
            lags,
            time_feat,
            base_static,
            log_abs_loc,
            log_scale,
            loc,
            scale,
        ) = self._prepare_sequence_inputs(
            feat_static_cat=feat_static_cat,
            feat_static_real=feat_static_real,
            past_time_feat=past_time_feat,
            past_target=past_target,
            past_observed_values=past_observed_values,
            future_time_feat=future_time_feat[:, :1, :],
            future_target=None,
        )
        h_prefix, state = self._run_backbone(
            lags=lags,
            time_feat=time_feat,
            base_static=base_static,
            log_abs_loc=log_abs_loc,
            log_scale=log_scale,
            state=None,
        )

        # Extract hidden representation for k = 0 and repeat for parallel sampling
        if self.dag.has_lag_constraints:
            h_k = h_prefix[:, :, -1:, :].repeat_interleave(
                num_parallel_samples, dim=0
            )
            group_size = self.num_nodes
        else:
            h_k = h_prefix[:, -1:, :].repeat_interleave(
                num_parallel_samples, dim=0
            )
            group_size = 1

        repeated_state = self.backbone.repeat_state(
            state, num_parallel_samples, group_size=group_size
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
        repeated_past_scaled = (
            (past_target - loc) / scale
        ).repeat_interleave(num_parallel_samples, dim=0)

        repeated_interventions = (
            future_interventions.repeat_interleave(num_parallel_samples, dim=0)
            if future_interventions is not None
            else None
        )

        topo_order = self.dag.topological_order
        future_samples: List[torch.Tensor] = []

        for k in range(self.prediction_length):
            if k > 0:
                step_lags = lagged_sequence_values(
                    self.lags_seq,
                    repeated_past_scaled[:, :-1, :],
                    repeated_past_scaled[:, -1:, :],
                    dim=1,
                )
                h_k, repeated_state = self._run_backbone(
                    lags=step_lags,
                    time_feat=repeated_time_feat[:, k : k + 1, :],
                    base_static=repeated_base_static,
                    log_abs_loc=repeated_log_abs_loc,
                    log_scale=repeated_log_scale,
                    state=repeated_state,
                )

            raw_nodes: List[Optional[torch.Tensor]] = [None] * self.num_nodes
            scaled_nodes: List[Optional[torch.Tensor]] = [None] * self.num_nodes

            for j in topo_order:
                h_j = self._node_hidden(h_k, j)  # (B * S, 1, d_backbone)
                parents_j = self.dag.parents(j)
                parent_vals = (
                    torch.cat(
                        [scaled_nodes[p] for p in parents_j],  # type: ignore[misc]
                        dim=-1,
                    )
                    if parents_j
                    else None
                )

                params_j = self.node_heads[j](h_j, parent_vals)
                loc_j, scale_j = self._node_loc_scale(
                    j, repeated_loc, repeated_scale
                )
                distr_j = self.distr_outputs[j].distribution(
                    params_j, loc=loc_j, scale=scale_j
                )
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
            repeated_past_scaled = torch.cat(
                (repeated_past_scaled, x_k_scaled), dim=1
            )

        samples = torch.cat(future_samples, dim=1)
        return samples.reshape(
            -1, num_parallel_samples, self.prediction_length, self.num_nodes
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
        """
        Compute the joint negative log-likelihood over the temporal causal DAG
        using teacher forcing.

        Returns a 1D tensor of shape ``(B,)``.
        """
        (
            lags,
            time_feat,
            base_static,
            log_abs_loc,
            log_scale,
            loc,
            scale,
        ) = self._prepare_sequence_inputs(
            feat_static_cat=feat_static_cat,
            feat_static_real=feat_static_real,
            past_time_feat=past_time_feat,
            past_target=past_target,
            past_observed_values=past_observed_values,
            future_time_feat=future_time_feat,
            future_target=future_target,
        )

        h, _ = self._run_backbone(
            lags=lags,
            time_feat=time_feat,
            base_static=base_static,
            log_abs_loc=log_abs_loc,
            log_scale=log_scale,
            state=None,
        )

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
            if self.dag.has_lag_constraints:
                h = h[:, :, -self.prediction_length :, :]
            else:
                h = h[:, -self.prediction_length :, :]
            target_seq = target_seq[:, -self.prediction_length :, :]
            observed_seq = observed_seq[:, -self.prediction_length :, :]
            scaled_target_seq = scaled_target_seq[
                :, -self.prediction_length :, :
            ]

        total_loss: Optional[torch.Tensor] = None
        for j in range(self.num_nodes):
            weight_j = self._node_loss_weights[j]
            if weight_j == 0.0:
                continue

            h_j = self._node_hidden(h, j)
            parents_j = self.dag.parents(j)
            parent_vals = (
                scaled_target_seq[:, :, parents_j] if parents_j else None
            )

            params_j = self.node_heads[j](h_j, parent_vals)
            obs_j = observed_seq[:, :, j]
            raw_target_j = target_seq[:, :, j]
            safe_target_j = torch.where(
                obs_j > 0,
                raw_target_j,
                torch.full_like(
                    raw_target_j, self.distr_outputs[j].value_in_support
                ),
            )
            loc_j, scale_j = self._node_loc_scale(j, loc, scale)
            node_nll = self.distr_outputs[j].loss(
                target=safe_target_j,
                distr_args=params_j,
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
        return -self.loss(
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

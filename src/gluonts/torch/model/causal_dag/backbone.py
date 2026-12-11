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
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gluonts.core.component import equals, validated


def _repeat_batch_tensor(
    tensor: torch.Tensor,
    batch_dim: int,
    repeats: int,
    group_size: int = 1,
) -> torch.Tensor:
    """
    Repeat a tensor along ``batch_dim`` by ``repeats``.

    When ``group_size > 1``, ``tensor.shape[batch_dim]`` is assumed to be
    ``B * group_size`` (e.g. ``B * K`` node streams), and repetition is
    performed at the batch-item granularity so the resulting layout is
    ``(B * repeats * group_size)`` ordered as ``(b, s, g)``.
    """
    if repeats == 1:
        return tensor
    if group_size == 1:
        return tensor.repeat_interleave(repeats, dim=batch_dim)

    shape = list(tensor.shape)
    total = shape[batch_dim]
    assert total % group_size == 0
    batch_size = total // group_size
    new_shape = (
        shape[:batch_dim]
        + [batch_size, group_size]
        + shape[batch_dim + 1 :]
    )
    expanded = tensor.reshape(new_shape).repeat_interleave(
        repeats, dim=batch_dim
    )
    final_shape = (
        shape[:batch_dim]
        + [batch_size * repeats * group_size]
        + shape[batch_dim + 1 :]
    )
    return expanded.reshape(final_shape)


def _get_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }
    if name not in activations:
        raise ValueError(
            f"Unsupported activation {name!r}. "
            f"Choose from {sorted(activations.keys())}."
        )
    return activations[name]()


def _apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Apply rotary position embedding to ``x`` of shape ``(B, H, L, D)``.
    ``cos`` and ``sin`` have shape ``(1, 1, L, D // 2)``.
    """
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class TemporalBackbone(nn.Module):
    """
    Abstract interface for causal sequence backbones used by
    ``CausalDAGModel``.

    Any autoregressive sequence model (Causal Transformer, LSTM, GRU, SSM,
    etc.) can be plugged into ``CausalDAGModel`` by subclassing
    ``TemporalBackbone`` and pairing it with a ``@validated()``
    ``TemporalBackboneConfig``.
    """

    @property
    def output_size(self) -> int:
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """
        Encode an input sequence causally.

        Parameters
        ----------
        x
            Input tensor of shape ``(B, L, input_size)``.
        state
            Optional recurrent state or KV cache returned from a previous
            call.

        Returns
        -------
        Tuple[torch.Tensor, Any]
            ``(outputs, new_state)`` where ``outputs`` has shape
            ``(B, L, output_size)``.
        """
        raise NotImplementedError

    def repeat_state(
        self,
        state: Any,
        repeats: int,
        group_size: int = 1,
    ) -> Any:
        """
        Repeat cached state along the batch dimension for parallel Monte Carlo
        rollouts during inference.
        """
        raise NotImplementedError


class TemporalBackboneConfig:
    """
    Serializable factory/configuration for a ``TemporalBackbone``.

    Subclasses should decorate ``__init__`` with ``@validated()`` so that
    ``PyTorchPredictor.serialize`` / ``deserialize`` preserve the backbone
    configuration automatically.
    """

    def __eq__(self, other: object) -> bool:
        return equals(self, other)

    def build(self, input_size: int) -> TemporalBackbone:
        raise NotImplementedError


class _CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        use_rope: bool = True,
        rope_base: float = 10000.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.use_rope = use_rope
        self.rope_base = rope_base
        self.max_seq_len = max_seq_len

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_dropout = nn.Dropout(dropout)

        if self.use_rope:
            inv_freq = 1.0 / (
                rope_base
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / self.head_dim
                )
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotary_cos_sin(
        self,
        seq_len: int,
        offset: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            offset, offset + seq_len, device=device, dtype=torch.float32
        )
        freqs = torch.outer(positions, self.inv_freq)
        cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, int]]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).reshape(
            bsz, seq_len, 3, self.nhead, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        # (B, nhead, L, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos_offset = 0 if kv_cache is None else kv_cache[2]
        if self.use_rope:
            cos, sin = self._rotary_cos_sin(
                seq_len=seq_len,
                offset=pos_offset,
                device=x.device,
                dtype=x.dtype,
            )
            q = _apply_rotary_pos_emb(q, cos, sin)
            k = _apply_rotary_pos_emb(k, cos, sin)

        if kv_cache is not None:
            past_k, past_v, _ = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            if k.shape[2] > self.max_seq_len:
                k = k[:, :, -self.max_seq_len :, :]
                v = v[:, :, -self.max_seq_len :, :]

        new_cache = (k, v, pos_offset + seq_len)

        past_len = k.shape[2] - seq_len
        dropout_p = self.dropout if self.training else 0.0

        if past_len == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=False
            )
        else:
            q_pos = torch.arange(seq_len, device=x.device)[:, None] + past_len
            k_pos = torch.arange(k.shape[2], device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )

        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(attn_out)), new_cache


class _CausalTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_rope: bool = True,
        rope_base: float = 10000.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            use_rope=use_rope,
            rope_base=rope_base,
            max_seq_len=max_seq_len,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            _get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, int]]:
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class CausalTransformerBackbone(TemporalBackbone):
    """
    Pre-norm decoder-only Causal Transformer backbone with Rotary Positional
    Embeddings (RoPE) (or optional sinusoidal positional encoding) and
    KV-caching for fast autoregressive rollouts.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_rope: bool = True,
        rope_base: float = 10000.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"`d_model` ({d_model}) must be divisible by `nhead` ({nhead})."
            )
        head_dim = d_model // nhead
        if use_rope and head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim = d_model // nhead, "
                f"got {head_dim} (d_model={d_model}, nhead={nhead})."
            )

        self.input_size = input_size
        self.d_model = d_model
        self.use_rope = use_rope
        self.max_seq_len = max_seq_len

        self.input_proj = nn.Linear(input_size, d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                _CausalTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    use_rope=use_rope,
                    rope_base=rope_base,
                    max_seq_len=max_seq_len,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        if not use_rope:
            pe = self._build_sinusoidal_pe(max_seq_len, d_model)
            self.register_buffer("pos_emb", pe, persistent=False)

    @staticmethod
    def _build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        return pe

    @property
    def output_size(self) -> int:
        return self.d_model

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[List[Tuple[torch.Tensor, torch.Tensor, int]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, int]]]:
        h = self.input_proj(x)
        if not self.use_rope:
            offset = 0 if state is None else state[0][2]
            seq_len = h.shape[1]
            if offset + seq_len > self.max_seq_len:
                positions = (
                    torch.arange(
                        offset, offset + seq_len, device=h.device
                    )
                    % self.max_seq_len
                )
                pos = self.pos_emb[positions]
            else:
                pos = self.pos_emb[offset : offset + seq_len]
            h = h + pos.to(dtype=h.dtype).unsqueeze(0)
        h = self.input_dropout(h)

        new_state: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        for idx, layer in enumerate(self.layers):
            layer_cache = None if state is None else state[idx]
            h, updated_cache = layer(h, kv_cache=layer_cache)
            new_state.append(updated_cache)

        h = self.final_norm(h)
        return h, new_state

    def repeat_state(
        self,
        state: List[Tuple[torch.Tensor, torch.Tensor, int]],
        repeats: int,
        group_size: int = 1,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
        return [
            (
                _repeat_batch_tensor(k, 0, repeats, group_size=group_size),
                _repeat_batch_tensor(v, 0, repeats, group_size=group_size),
                pos_offset,
            )
            for k, v, pos_offset in state
        ]


class CausalTransformerConfig(TemporalBackboneConfig):
    """
    Configuration for ``CausalTransformerBackbone``.

    Parameters
    ----------
    d_model
        Transformer hidden/embedding dimension.
    nhead
        Number of attention heads.
    num_layers
        Number of causal transformer decoder layers.
    dim_feedforward
        Hidden dimension of the feedforward sublayer.
    dropout
        Dropout rate.
    activation
        Activation function (``"gelu"``, ``"relu"``, or ``"silu"``).
    use_rope
        Whether to use Rotary Positional Embeddings (RoPE). If ``False``,
        sinusoidal positional encodings are added to the projected inputs.
    rope_base
        Base wavelength for RoPE.
    max_seq_len
        Maximum KV-cache window length.
    """

    @validated()
    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_rope: bool = True,
        rope_base: float = 10000.0,
        max_seq_len: int = 2048,
    ) -> None:
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation
        self.use_rope = use_rope
        self.rope_base = rope_base
        self.max_seq_len = max_seq_len

    def build(self, input_size: int) -> CausalTransformerBackbone:
        return CausalTransformerBackbone(
            input_size=input_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation=self.activation,
            use_rope=self.use_rope,
            rope_base=self.rope_base,
            max_seq_len=self.max_seq_len,
        )


class RNNBackbone(TemporalBackbone):
    """
    Recurrent (LSTM / GRU) causal backbone providing parity with the original
    CausalDeepAR architecture.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 40,
        num_layers: int = 2,
        cell_type: str = "LSTM",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if cell_type not in ("LSTM", "GRU"):
            raise ValueError(
                f"`cell_type` must be 'LSTM' or 'GRU', got {cell_type!r}."
            )
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type
        self.dropout = dropout

        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    @property
    def output_size(self) -> int:
        return self.hidden_size

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        return self.rnn(x, state)

    def repeat_state(
        self,
        state: Any,
        repeats: int,
        group_size: int = 1,
    ) -> Any:
        if isinstance(state, tuple):
            return tuple(
                _repeat_batch_tensor(s, 1, repeats, group_size=group_size)
                for s in state
            )
        return _repeat_batch_tensor(state, 1, repeats, group_size=group_size)


class RNNBackboneConfig(TemporalBackboneConfig):
    """
    Configuration for ``RNNBackbone`` (LSTM or GRU).
    """

    @validated()
    def __init__(
        self,
        hidden_size: int = 40,
        num_layers: int = 2,
        cell_type: str = "LSTM",
        dropout: float = 0.1,
    ) -> None:
        if cell_type not in ("LSTM", "GRU"):
            raise ValueError(
                f"`cell_type` must be 'LSTM' or 'GRU', got {cell_type!r}."
            )
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type
        self.dropout = dropout

    def build(self, input_size: int) -> RNNBackbone:
        return RNNBackbone(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            cell_type=self.cell_type,
            dropout=self.dropout,
        )

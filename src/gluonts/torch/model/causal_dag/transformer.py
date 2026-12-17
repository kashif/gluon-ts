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
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DecodeCache:
    """One read-only prefix per item/stream, one suffix per trajectory."""

    def __init__(self, key, value, samples, groups, horizon):
        self.prefix_key = key
        self.prefix_value = value
        self.groups = groups
        self.samples = samples
        self.length = 0
        rows, heads, _, dim = key.shape
        shape = (rows * samples, heads, horizon - 1, dim)
        self.keys = key.new_empty(shape)
        self.values = value.new_empty(shape)

    @property
    def position(self):
        return self.prefix_key.size(2) + self.length

    def attend(self, q, k, v, window):
        # Decode order is (item, sample, stream). Treat samples as queries
        # against the same prefix, without broadcasting the keys or values.
        rows, heads, _, dim = q.shape
        groups, samples = self.groups, self.samples
        batch = rows // (samples * groups)

        def grouped(x):
            return (
                x.reshape(batch, samples, groups, heads, -1)
                .permute(0, 2, 3, 1, 4)
                .reshape(batch * groups, heads, samples, -1)
            )

        def flat(x):
            return (
                x.reshape(batch, groups, heads, samples, -1)
                .permute(0, 3, 1, 2, 4)
                .reshape(rows, heads, 1, -1)
            )

        # Once the window is full, replace the oldest slot. Keys already
        # encode positions, so attention is invariant to a joint permutation.
        slot = self.length % window
        self.keys[:, :, slot : slot + 1] = k
        self.values[:, :, slot : slot + 1] = v
        self.length += 1
        keys = self.keys[:, :, : self.length]
        values = self.values[:, :, : self.length]
        suffix = q @ keys.transpose(-2, -1)
        keep = window - keys.size(2)
        scale = dim**-0.5
        if keep == 0:
            return (suffix * scale).softmax(-1) @ values

        prefix = grouped(q) @ self.prefix_key[:, :, -keep:].transpose(-2, -1)
        # A single normalization across both pieces is essential.
        scores = torch.cat((flat(prefix), suffix), dim=-1)
        weights = (scores * scale).softmax(-1)
        left, right = weights.split([prefix.size(-1), keys.size(2)], dim=-1)
        return (
            flat(grouped(left) @ self.prefix_value[:, :, -keep:])
            + right @ values
        )


LayerCache = Union[Tuple[torch.Tensor, torch.Tensor, int], _DecodeCache]
KVCache = List[LayerCache]


def _offset(cache):
    if cache is None:
        return 0
    return cache.position if isinstance(cache, _DecodeCache) else cache[2]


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


class _CausalSelfAttention(nn.Module):
    inv_freq: torch.Tensor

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
        kv_cache: Optional[LayerCache] = None,
    ) -> Tuple[torch.Tensor, LayerCache]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).reshape(
            bsz, seq_len, 3, self.nhead, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos_offset = _offset(kv_cache)
        if self.use_rope:
            cos, sin = self._rotary_cos_sin(
                seq_len=seq_len,
                offset=pos_offset,
                device=x.device,
                dtype=x.dtype,
            )
            q = _apply_rotary_pos_emb(q, cos, sin)
            k = _apply_rotary_pos_emb(k, cos, sin)

        if isinstance(kv_cache, _DecodeCache):
            if seq_len != 1:
                raise ValueError(
                    "A branched cache decodes one token at a time"
                )
            out = kv_cache.attend(q, k, v, self.max_seq_len)
            out = out.transpose(1, 2).reshape(bsz, 1, self.d_model)
            return self.out_proj(out), kv_cache

        if kv_cache is not None:
            past_k, past_v, _ = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        # A multi-token chunk needs the left context of its first query,
        # even if those keys are evicted by its final query.
        if seq_len == 1:
            k = k[:, :, -self.max_seq_len :]
            v = v[:, :, -self.max_seq_len :]
        past_len = k.size(2) - seq_len
        dropout_p = self.dropout if self.training else 0.0

        if past_len == 0 and seq_len <= self.max_seq_len:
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
            attn_mask = (k_pos <= q_pos) & (k_pos > q_pos - self.max_seq_len)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )

        # Keep full prefill cache intact for decode_cache(), but cap
        # incremental caches to the sliding attention window.
        if kv_cache is not None and k.size(2) > self.max_seq_len:
            cached_k = k[:, :, -self.max_seq_len :].contiguous()
            cached_v = v[:, :, -self.max_seq_len :].contiguous()
        else:
            cached_k, cached_v = k, v
        new_cache = (cached_k, cached_v, pos_offset + seq_len)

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
        kv_cache: Optional[LayerCache] = None,
    ) -> Tuple[torch.Tensor, LayerCache]:
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


def resolve_positional_encoding(use_rope: bool, mode: Optional[str]) -> str:
    """Preserve the original boolean API when no explicit mode is given."""
    if mode is None:
        return "rope" if use_rope else "sinusoidal"
    if mode not in ("rope", "sinusoidal", "nope"):
        raise ValueError(
            "positional_encoding must be 'rope', 'sinusoidal', or 'nope'"
        )
    return mode


class CausalTransformer(nn.Module):
    """
    Pre-norm decoder-only Causal Transformer with Rotary Positional Embeddings
    (RoPE) and KV-caching by default. Set positional_encoding to "nope"
    for NoPE, or "sinusoidal" for absolute sinusoidal positions.
    """

    pos_emb: torch.Tensor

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
        positional_encoding: Optional[str] = None,
    ) -> None:
        super().__init__()
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        if d_model % nhead != 0:
            raise ValueError(
                f"`d_model` ({d_model}) must be divisible by `nhead` ({nhead})."
            )
        head_dim = d_model // nhead
        self.positional_encoding = resolve_positional_encoding(
            use_rope, positional_encoding
        )
        use_rope = self.positional_encoding == "rope"
        if use_rope and head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim = d_model // nhead, "
                f"got {head_dim} (d_model={d_model}, nhead={nhead})."
            )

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

        if self.positional_encoding == "sinusoidal":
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

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        if kv_cache is not None:
            self._require_eval_for_cache()
        h = self.input_proj(x)
        if self.positional_encoding == "sinusoidal":
            offset = _offset(kv_cache[0]) if kv_cache else 0
            seq_len = h.shape[1]
            if offset + seq_len > self.max_seq_len:
                positions = (
                    torch.arange(offset, offset + seq_len, device=h.device)
                    % self.max_seq_len
                )
                pos = self.pos_emb[positions]
            else:
                pos = self.pos_emb[offset : offset + seq_len]
            h = h + pos.to(dtype=h.dtype).unsqueeze(0)
        h = self.input_dropout(h)

        new_cache: KVCache = []
        for idx, layer in enumerate(self.layers):
            layer_cache = None if kv_cache is None else kv_cache[idx]
            h, updated_cache = layer(h, kv_cache=layer_cache)
            new_cache.append(updated_cache)

        h = self.final_norm(h)
        return h, new_cache

    def _require_eval_for_cache(self) -> None:
        if self.training:
            raise RuntimeError(
                "KV caching requires evaluation mode. Call eval()."
            )

    def decode_cache(
        self,
        cache: KVCache,
        context: int,
        samples: int,
        groups: int,
        horizon: int,
    ) -> KVCache:
        self._require_eval_for_cache()
        # Teacher forcing includes factual future tokens. Only the first
        # context tokens can be shared with an intervened trajectory.
        result: KVCache = []
        for layer in cache:
            assert isinstance(layer, tuple)
            key, value, _ = layer
            result.append(
                _DecodeCache(
                    key[:, :, :context],
                    value[:, :, :context],
                    samples,
                    groups,
                    min(horizon, self.max_seq_len + 1),
                )
            )
        return result

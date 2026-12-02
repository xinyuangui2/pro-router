"""NumPy forward pass of the verifier network.

The verifier has 67,329 parameters, so inference does not need PyTorch. This
module reproduces `prorouter.model.TransformerSeq.forward` for one sequence:
a linear projection, sinusoidal positions, post-norm transformer encoder
layers with GELU, mean pooling and a linear classifier.
`tests/test_verifier.py` checks it against the PyTorch module.
"""
from __future__ import annotations

import numpy as np

_LN_EPS = 1e-5


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz & Stegun 7.1.26; absolute error below 1.5e-7.
    sign = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
           + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-a * a))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + _LN_EPS) * w + b


def _self_attention(x: np.ndarray, p: dict, prefix: str, n_heads: int) -> np.ndarray:
    T, d = x.shape
    dh = d // n_heads
    qkv = x @ p[prefix + "self_attn.in_proj_weight"].T + p[prefix + "self_attn.in_proj_bias"]
    q, k, v = (m.reshape(T, n_heads, dh).transpose(1, 0, 2)
               for m in np.split(qkv, 3, axis=-1))
    att = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    att = att - att.max(axis=-1, keepdims=True)
    att = np.exp(att)
    att /= att.sum(axis=-1, keepdims=True)
    out = (att @ v).transpose(1, 0, 2).reshape(T, d)
    return out @ p[prefix + "self_attn.out_proj.weight"].T + p[prefix + "self_attn.out_proj.bias"]


def forward_logit(features: np.ndarray, p: dict, n_heads: int, n_layers: int) -> float:
    """Logit for one `[T, n_features]` sequence. `p` is the state dict as arrays."""
    x = features.astype(np.float32, copy=False)
    T = x.shape[0]
    h = x @ p["proj.weight"].T + p["proj.bias"]
    h = h + p["pe.pe"][:T]
    for i in range(n_layers):
        pre = f"encoder.layers.{i}."
        h = _layer_norm(h + _self_attention(h, p, pre, n_heads),
                        p[pre + "norm1.weight"], p[pre + "norm1.bias"])
        ff = _gelu(h @ p[pre + "linear1.weight"].T + p[pre + "linear1.bias"])
        ff = ff @ p[pre + "linear2.weight"].T + p[pre + "linear2.bias"]
        h = _layer_norm(h + ff, p[pre + "norm2.weight"], p[pre + "norm2.bias"])
    pooled = h.mean(axis=0)
    return float(pooled @ p["classifier.weight"][0] + p["classifier.bias"][0])

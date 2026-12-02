"""Turn token log-probabilities into the verifier's input.

The verifier reads one row per generated token:

    [chosen_logprob, max_prob, neg_entropy, position_frac]

`max_prob` and `neg_entropy` come from the top-k alternatives the server
returns for that token, renormalised. The released verifier was trained with
k = 20, so request `logprobs=True, top_logprobs=20` from an OpenAI-compatible
server (vLLM, llama.cpp, Ollama, OpenAI). A different k shifts the entropy
column and the scores with it.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

N_FEATURES = 4
FEATURE_NAMES = ("chosen_logprob", "max_prob", "neg_entropy", "position_frac")
TOP_LOGPROBS = 20


def from_token_logprobs(chosen: Sequence[float],
                        top: Sequence[Iterable[float]]) -> np.ndarray:
    """Build the `[T, 4]` feature array from raw numbers.

    `chosen[t]` is the log-probability of the token that was generated at
    step `t`. `top[t]` holds the log-probabilities of the top-k candidates at
    that step. If the chosen token is not among them, it is added, which is
    what vLLM does.
    """
    n = len(chosen)
    rows = np.zeros((n, N_FEATURES), dtype=np.float32)
    for t, (c, alts) in enumerate(zip(chosen, top)):
        lps = [float(a) for a in alts]
        c = float(c)
        if not lps or c < min(lps) - 1e-9:
            lps.append(c)
        probs = [math.exp(lp) for lp in lps]
        z = sum(probs)
        ent = 0.0
        if z > 0 and len(probs) > 1:
            ent = -sum((p / z) * math.log(p / z) for p in probs if p > 0)
        rows[t] = (c, max(probs), -ent, (t + 1) / n)
    return rows


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def from_openai(response_or_logprobs: Any) -> np.ndarray:
    """Build features from an OpenAI-style response.

    Accepts a chat completion, a legacy completion, one of their `choices`, or
    the `logprobs` field itself, as SDK objects or as plain dicts.
    """
    obj = response_or_logprobs
    choices = _get(obj, "choices")
    if choices:
        obj = choices[0]
    inner = _get(obj, "logprobs")
    if inner is not None:
        obj = inner

    content = _get(obj, "content")
    if content is not None:  # chat format
        chosen = [_get(tok, "logprob") for tok in content]
        top = [[_get(a, "logprob") for a in (_get(tok, "top_logprobs") or [])]
               for tok in content]
        return from_token_logprobs(chosen, top)

    token_logprobs = _get(obj, "token_logprobs")
    if token_logprobs is not None:  # legacy completions format
        tops = _get(obj, "top_logprobs") or [{}] * len(token_logprobs)
        pairs = [(c, list((alts or {}).values()))
                 for c, alts in zip(token_logprobs, tops) if c is not None]
        return from_token_logprobs([c for c, _ in pairs], [a for _, a in pairs])

    raise ValueError(
        "no token log-probabilities found. Request them with "
        f"logprobs=True, top_logprobs={TOP_LOGPROBS}.")


def as_features(x: Any) -> np.ndarray:
    """Coerce a `[T, 4]` array, a list of rows, or an OpenAI response."""
    if isinstance(x, np.ndarray):
        arr = x
    elif isinstance(x, (list, tuple)) and (len(x) == 0 or isinstance(x[0], (list, tuple, np.ndarray))):
        arr = np.asarray(x, dtype=np.float32)
    else:
        return from_openai(x)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1, N_FEATURES)
    return arr

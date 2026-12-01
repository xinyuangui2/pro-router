"""The token-aware verifier: score a small model's answer from its log-probabilities."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

from . import _nn
from .features import as_features

_BUNDLED = {"qwen2.5-vl-7b": "qwen2.5-vl-7b.npz"}
DEFAULT_PRETRAINED = "qwen2.5-vl-7b"


class Verifier:
    """A 2-layer transformer over per-token sampling features.

    `score` returns the estimated probability that the answer is correct.
    Inference runs in NumPy. Training (`prorouter.train.fit`) needs PyTorch.

        verifier = Verifier.from_pretrained()
        score = verifier.score(response)          # an OpenAI-style response
        ship = score >= verifier.threshold
    """

    def __init__(self, weights: dict, hparams: dict,
                 threshold: Optional[float] = None,
                 source_thresholds: Optional[dict] = None,
                 meta: Optional[dict] = None):
        self._w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.hparams = dict(hparams)
        self.threshold = threshold
        self.source_thresholds = dict(source_thresholds or {})
        self.meta = dict(meta or {})
        self._warned_len = False

    # ---- loading and saving -------------------------------------------------

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_PRETRAINED) -> "Verifier":
        """Load a verifier released with the package.

        `qwen2.5-vl-7b` is the verifier for Qwen2.5-VL-7B-Instruct answers.
        Its thresholds were fit on the paper's benchmark mix. Fit your own
        threshold with `prorouter.calibrate` before you rely on it.
        """
        if name not in _BUNDLED:
            raise ValueError(f"unknown verifier {name!r}; available: {sorted(_BUNDLED)}")
        return cls.load(Path(__file__).parent / "weights" / _BUNDLED[name])

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Verifier":
        """Load a `.npz` file written by `save`, or a PyTorch `.pt` checkpoint."""
        path = Path(path)
        if path.suffix == ".pt":
            return cls._load_torch(path)
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["__info__"]))
            weights = {k: z[k] for k in z.files if k != "__info__"}
        return cls(weights, info["hparams"], info.get("threshold"),
                   info.get("source_thresholds"), info.get("meta"))

    @classmethod
    def _load_torch(cls, path: Path) -> "Verifier":
        import torch
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        hp = dict(ckpt["hparams"])
        arch = hp.pop("arch", "TransformerSeq")
        if arch != "TransformerSeq":
            raise ValueError(f"{path}: unsupported architecture {arch!r}")
        weights = {k: v.numpy() for k, v in ckpt["state_dict"].items()}
        hp.setdefault("max_len", int(weights["pe.pe"].shape[0]))
        return cls(weights, hp, meta=ckpt.get("train_meta"))

    def save(self, path: Union[str, Path]) -> None:
        """Write weights, hyperparameters and thresholds to one `.npz` file."""
        info = {"hparams": self.hparams, "threshold": self.threshold,
                "source_thresholds": self.source_thresholds, "meta": self.meta}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            np.savez(fh, __info__=np.array(json.dumps(info)), **self._w)

    def state_dict(self) -> dict:
        """The weights as NumPy arrays, keyed like the PyTorch state dict."""
        return dict(self._w)

    @property
    def n_parameters(self) -> int:
        return int(sum(v.size for k, v in self._w.items() if k != "pe.pe"))

    @property
    def max_len(self) -> int:
        return int(self._w["pe.pe"].shape[0])

    # ---- scoring ------------------------------------------------------------

    def score(self, x: Any) -> float:
        """Probability that the answer is correct, in [0, 1].

        `x` is an OpenAI-style response with log-probabilities, or a `[T, 4]`
        feature array (see `prorouter.features`). An answer with no tokens
        scores 0.0, so it escalates.
        """
        feats = as_features(x)
        if feats.shape[0] == 0:
            return 0.0
        if feats.shape[0] > self.max_len:
            if not self._warned_len:
                warnings.warn(
                    f"answer has {feats.shape[0]} tokens; the verifier reads the "
                    f"first {self.max_len}", stacklevel=2)
                self._warned_len = True
            feats = feats[: self.max_len]
        logit = _nn.forward_logit(feats, self._w, self.hparams["n_heads"],
                                  self.hparams["n_layers"])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def score_batch(self, xs: Iterable[Any]) -> np.ndarray:
        return np.array([self.score(x) for x in xs], dtype=np.float64)

    def threshold_for(self, source: Optional[str] = None) -> float:
        """The threshold for `source`, or the global threshold."""
        if source is not None and source in self.source_thresholds:
            return float(self.source_thresholds[source])
        if self.threshold is None:
            raise ValueError(
                "this verifier has no threshold. Set `verifier.threshold` or "
                "fit one with `verifier.calibrate(...)`.")
        return float(self.threshold)

    def should_ship(self, x: Any, source: Optional[str] = None) -> bool:
        """True when the answer scores at or above the threshold."""
        return self.score(x) >= self.threshold_for(source)

    # ---- calibration --------------------------------------------------------

    def calibrate(self, traces: Sequence[Any], labels: Optional[Sequence[int]] = None, *,
                  ship_rate: Optional[float] = None,
                  min_accuracy: Optional[float] = None) -> float:
        """Fit and store the threshold on validation traces.

        Pass `ship_rate` to ship a fixed fraction (no labels needed), or
        `min_accuracy` with `labels` to ship as much as possible while the
        shipped answers stay that accurate.
        """
        from . import calibrate as C
        if (ship_rate is None) == (min_accuracy is None):
            raise ValueError("pass exactly one of ship_rate or min_accuracy")
        scores = self.score_batch(traces)
        if ship_rate is not None:
            self.threshold = C.threshold_for_ship_rate(scores, ship_rate)
        else:
            if labels is None:
                raise ValueError("min_accuracy needs labels")
            self.threshold = C.threshold_for_accuracy(scores, labels, min_accuracy)
        return self.threshold

    def __repr__(self) -> str:
        return (f"Verifier({self.n_parameters:,} parameters, "
                f"threshold={self.threshold})")

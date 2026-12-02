"""The pre-scorer: predict from the prompt alone whether the small model will be right.

It runs before generation. The Ray pipeline uses it to order the dispatch
buffer; `prorouter.Router` can use it to send unpromising requests directly
to the large model. It is much weaker than the verifier, which reads the
answer's log-probabilities.

Needs scikit-learn (`pip install prorouter[prescorer]`).
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

META_FEATURE_NAMES = ("n_images", "prompt_chars", "prompt_words")


def _meta(prompt: str, n_images: int) -> list:
    return [float(n_images), float(len(prompt)), float(len(prompt.split()))]


class PreScorer:
    """TF-IDF over the prompt plus three shape features, into logistic regression."""

    def __init__(self, vec, clf, meta_mu, meta_sd):
        self.vec, self.clf = vec, clf
        self.meta_mu = np.asarray(meta_mu, dtype=np.float32)
        self.meta_sd = np.asarray(meta_sd, dtype=np.float32)

    @classmethod
    def fit(cls, prompts: Sequence[str], labels: Sequence[int],
            n_images: Optional[Sequence[int]] = None, *,
            max_features: int = 20000, ngram_max: int = 2, seed: int = 0) -> "PreScorer":
        """Train on prompts and 0/1 labels (1 = the small model answered correctly)."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(labels).astype(int)
        if len(set(y.tolist())) < 2:
            raise ValueError("training needs both correct and incorrect examples")
        n_images = n_images if n_images is not None else [0] * len(prompts)
        vec = TfidfVectorizer(max_features=max_features,
                              ngram_range=(1, ngram_max), sublinear_tf=True)
        X_text = vec.fit_transform(prompts)
        meta = np.asarray([_meta(p, n) for p, n in zip(prompts, n_images)], dtype=np.float32)
        mu, sd = meta.mean(axis=0), meta.std(axis=0)
        self = cls(vec, None, mu, sd)
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
        clf.fit(self._matrix(X_text, meta), y)
        self.clf = clf
        return self

    def _matrix(self, X_text, meta):
        from scipy.sparse import csr_matrix, hstack
        z = (meta - self.meta_mu) / np.maximum(self.meta_sd, 1e-6)
        return hstack([X_text, csr_matrix(z)]).tocsr()

    def score_batch(self, prompts: Sequence[str],
                    n_images: Optional[Sequence[int]] = None) -> np.ndarray:
        n_images = n_images if n_images is not None else [0] * len(prompts)
        meta = np.asarray([_meta(p, n) for p, n in zip(prompts, n_images)], dtype=np.float32)
        X = self._matrix(self.vec.transform(prompts), meta.reshape(-1, 3))
        return self.clf.predict_proba(X)[:, 1]

    def score(self, prompt: str, n_images: int = 0) -> float:
        """Estimated probability that the small model answers `prompt` correctly."""
        return float(self.score_batch([prompt], [n_images])[0])

    def save(self, path: Union[str, Path]) -> None:
        """Write a pickle. `prorouter.serving.pre_router.model_scorer` reads the same file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"vec": self.vec, "clf": self.clf,
                         "meta_mu": self.meta_mu.tolist(),
                         "meta_sd": self.meta_sd.tolist()}, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PreScorer":
        """Load a pickle written by `save`. Only load files you trust."""
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        norm = blob.get("meta_norm") or {}
        mu = blob.get("meta_mu", norm.get("mu"))
        sd = blob.get("meta_sd", norm.get("sd"))
        if mu is None:
            mu, sd = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        return cls(blob["vec"], blob["clf"], mu, sd)

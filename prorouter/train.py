"""Train a verifier for your own small model. Needs PyTorch (`pip install prorouter[train]`).

A training example is one answer from the small model: its per-token features
and a 0/1 label for whether the answer was correct. A few hundred labelled
answers are enough to start. The released verifier was trained on 5,456.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np

from .calibrate import auroc
from .features import as_features
from .verifier import Verifier


def load_traces(path: Union[str, Path]) -> tuple:
    """Read a JSONL file of traces. Returns `(features, labels, sources)`.

    Each line holds `features` (a `[T, 4]` list) or `response` (an
    OpenAI-style response with log-probabilities), plus `label` (0 or 1, may
    be absent) and an optional `source`.
    """
    feats, labels, sources = [], [], []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        raw = r["features"] if "features" in r else r.get("response", r.get("logprobs"))
        feats.append(as_features(raw))
        labels.append(r.get("label"))
        sources.append(r.get("source"))
    return feats, labels, sources


def fit(traces: Sequence[Any], labels: Sequence[int], *,
        epochs: int = 30, lr: float = 5e-4, weight_decay: float = 0.01,
        batch_size: int = 64, val_fraction: float = 0.2, patience: int = 8,
        seed: int = 0, max_len: int = 1024, verbose: bool = False) -> Verifier:
    """Train a verifier and return it.

    The defaults are the paper's: binary cross-entropy, AdamW, 30 epochs,
    early stopping on an internal 80/20 split. The returned verifier has no
    threshold; call `verifier.calibrate(...)` on held-out traces.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from .model import SeqDataset, TransformerSeq, collate_pad

    recs = [{"features": f[:max_len], "label": int(y)}
            for f, y in ((as_features(t), y) for t, y in zip(traces, labels))
            if f.shape[0] > 0]
    if len({r["label"] for r in recs}) < 2:
        raise ValueError("training needs both correct and incorrect answers")

    order = np.random.default_rng(seed).permutation(len(recs))
    cut = max(1, int(round((1.0 - val_fraction) * len(recs))))
    tr = [recs[i] for i in order[:cut]]
    va = [recs[i] for i in order[cut:]] or tr

    torch.manual_seed(seed)
    model = TransformerSeq(max_len=max_len)
    tr_dl = DataLoader(SeqDataset(tr), batch_size=batch_size, shuffle=True,
                       collate_fn=collate_pad)
    va_dl = DataLoader(SeqDataset(va), batch_size=batch_size, shuffle=False,
                       collate_fn=collate_pad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for X, lens, y, _ in tr_dl:
            opt.zero_grad()
            loss = bce(model(X, lens), y)
            loss.backward()
            opt.step()
        model.eval()
        scores, ys = [], []
        with torch.inference_mode():
            for X, lens, y, _ in va_dl:
                scores.append(torch.sigmoid(model(X, lens)).numpy())
                ys.append(y.numpy())
        val_auroc = auroc(np.concatenate(scores), np.concatenate(ys))
        if np.isnan(val_auroc):
            val_auroc = 0.5
        if verbose:
            print(f"epoch {ep:>2d}  loss={loss.item():.4f}  val_auroc={val_auroc:.4f}")
        if val_auroc > best:
            best, bad = val_auroc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    hparams = {"n_features": 4, "d_model": 64, "n_heads": 4, "n_layers": 2,
               "d_ff": 128, "max_len": max_len}
    meta = {"n_train": len(tr), "n_internal_val": len(va), "seed": seed,
            "epochs": epochs, "best_internal_val_auroc": float(best)}
    return Verifier({k: v.numpy() for k, v in best_state.items()}, hparams, meta=meta)


def to_torch(verifier: Verifier):
    """Rebuild the PyTorch module from a `Verifier`, for fine-tuning or export."""
    import torch

    from .model import TransformerSeq
    hp = {k: v for k, v in verifier.hparams.items() if k != "arch"}
    model = TransformerSeq(**hp)
    model.load_state_dict({k: torch.from_numpy(np.array(v))
                           for k, v in verifier.state_dict().items()})
    return model.eval()


def save_torch_checkpoint(verifier: Verifier, path: Union[str, Path],
                          extra: Optional[dict] = None) -> None:
    """Write the `.pt` format the Ray serving pipeline loads (`--head`)."""
    import torch
    hp = dict(verifier.hparams, arch="TransformerSeq")
    torch.save({"state_dict": to_torch(verifier).state_dict(), "arch": "TransformerSeq",
                "hparams": hp, "train_meta": dict(verifier.meta, **(extra or {}))}, path)

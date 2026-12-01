"""Pro-Router: token-aware model routing.

Ask a small model first. Score its answer from the token log-probabilities it
already produced. Ship the answer, or escalate to a large model.

    from prorouter import Router, Endpoint

    router = Router(small=Endpoint(url_a, "small-model"),
                    large=Endpoint(url_b, "large-model"))
    result = router.chat([{"role": "user", "content": "..."}])

Public API:
    Verifier        score an answer from its log-probabilities (NumPy only)
    Router          two-endpoint router; Endpoint, RouteResult
    PreScorer       prompt-only prior (needs scikit-learn)
    features        log-probabilities -> the verifier's input
    calibrate       pick the ship-or-escalate threshold
    train           train a verifier for your own small model (needs PyTorch)
    serving         the Ray pipeline (needs Ray, vLLM and GPUs)
"""
__version__ = "0.2.0"

from . import calibrate, features
from .prescorer import PreScorer
from .router import Endpoint, Router, RouteResult
from .verifier import Verifier

__all__ = ["Verifier", "Router", "Endpoint", "RouteResult", "PreScorer",
           "features", "calibrate", "__version__"]

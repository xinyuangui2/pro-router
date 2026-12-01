"""Route between a small and a large model behind OpenAI-compatible endpoints.

The router asks the small model first and requests token log-probabilities.
The verifier scores the answer. The router ships the answer when the score
reaches the threshold, and otherwise asks the large model.

This is the simple, single-process router. For batched dispatch and
admission control across devices, see `prorouter.serving`.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

from .features import TOP_LOGPROBS, from_openai
from .verifier import Verifier


@dataclass
class Endpoint:
    """An OpenAI-compatible chat endpoint, called with the standard library.

        Endpoint("http://localhost:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct")
    """
    base_url: str
    model: str
    api_key: Optional[str] = None
    timeout: float = 300.0
    defaults: dict = field(default_factory=dict)

    def __call__(self, messages: list, **params: Any) -> dict:
        body = dict(self.defaults, **params)
        body.update(model=self.model, messages=messages)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"{self.model} at {self.base_url} returned "
                               f"HTTP {e.code}: {detail}") from e


Backend = Union[Endpoint, Callable[..., Any]]


@dataclass
class RouteResult:
    """The outcome of one routed request."""
    text: str
    tier: str                      # "small" or "large"
    score: Optional[float]         # verifier score of the small answer
    threshold: Optional[float]
    small_response: Any = None
    large_response: Any = None
    small_latency_s: float = 0.0
    large_latency_s: float = 0.0
    prescore: Optional[float] = None

    @property
    def escalated(self) -> bool:
        return self.tier == "large"

    @property
    def response(self) -> Any:
        """The raw response of the model whose answer was returned."""
        return self.large_response if self.escalated else self.small_response


def _text(response: Any) -> str:
    choices = response["choices"] if isinstance(response, dict) else response.choices
    choice = choices[0]
    msg = choice["message"] if isinstance(choice, dict) else choice.message
    content = msg["content"] if isinstance(msg, dict) else msg.content
    return content or ""


def _prompt_text(messages: list) -> tuple:
    """The text of the last user message, and the number of images in it."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content, 0
        parts = content or []
        text = " ".join(p.get("text", "") for p in parts if p.get("type") == "text")
        return text, sum(1 for p in parts if p.get("type") == "image_url")
    return "", 0


class Router:
    """Ask the small model first; escalate to the large model on a low verifier score.

        router = Router(
            small=Endpoint("http://edge:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
            large=Endpoint("http://cloud:8000/v1", "Qwen/Qwen2.5-VL-72B-Instruct"),
        )
        result = router.chat([{"role": "user", "content": "What is 17 * 23?"}])
        result.text, result.tier, result.score

    `small` and `large` are `Endpoint`s, or any callable
    `f(messages, **params)` that returns an OpenAI-style chat completion (an
    SDK object or a dict). The small backend must honour `logprobs` and
    `top_logprobs`.

    `threshold` overrides the verifier's own threshold. With a `prescorer`
    and `direct_below`, a request whose pre-score is under `direct_below`
    skips the small model.
    """

    def __init__(self, small: Backend, large: Backend,
                 verifier: Optional[Verifier] = None,
                 threshold: Optional[float] = None,
                 prescorer: Any = None, direct_below: Optional[float] = None,
                 top_logprobs: int = TOP_LOGPROBS):
        self.small, self.large = small, large
        self.verifier = verifier if verifier is not None else Verifier.from_pretrained()
        self.threshold = threshold
        self.prescorer, self.direct_below = prescorer, direct_below
        self.top_logprobs = top_logprobs
        self.stats = {"requests": 0, "shipped": 0, "escalated": 0, "direct": 0}

    @property
    def ship_rate(self) -> float:
        """Fraction of requests answered by the small model so far."""
        n = self.stats["requests"]
        return self.stats["shipped"] / n if n else 0.0

    def _threshold(self, source: Optional[str]) -> float:
        if self.threshold is not None:
            return float(self.threshold)
        return self.verifier.threshold_for(source)

    def chat(self, messages: list, source: Optional[str] = None,
             **params: Any) -> RouteResult:
        """Route one chat request. `params` go to both models (`max_tokens`, ...).

        `source` selects a per-source threshold when the verifier has one.
        """
        self.stats["requests"] += 1
        threshold = self._threshold(source)

        prescore = None
        if self.prescorer is not None and self.direct_below is not None:
            prescore = float(self.prescorer.score(*_prompt_text(messages)))
            if prescore < self.direct_below:
                self.stats["direct"] += 1
                t0 = time.perf_counter()
                large = self.large(messages, **params)
                return RouteResult(_text(large), "large", None, threshold,
                                   large_response=large, prescore=prescore,
                                   large_latency_s=time.perf_counter() - t0)

        t0 = time.perf_counter()
        small = self.small(messages, logprobs=True,
                           top_logprobs=self.top_logprobs, **params)
        small_s = time.perf_counter() - t0
        score = self.verifier.score(from_openai(small))
        if score >= threshold:
            self.stats["shipped"] += 1
            return RouteResult(_text(small), "small", score, threshold,
                               small_response=small, small_latency_s=small_s,
                               prescore=prescore)

        self.stats["escalated"] += 1
        t0 = time.perf_counter()
        large = self.large(messages, **params)
        return RouteResult(_text(large), "large", score, threshold,
                           small_response=small, large_response=large,
                           small_latency_s=small_s, prescore=prescore,
                           large_latency_s=time.perf_counter() - t0)

    async def achat(self, messages: list, source: Optional[str] = None,
                    **params: Any) -> RouteResult:
        """`chat` on a worker thread, for use inside an event loop."""
        return await asyncio.to_thread(self.chat, messages, source, **params)

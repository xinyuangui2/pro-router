"""Command line: `prorouter demo | score | chat | train | calibrate | patch-vllm`."""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Optional

import numpy as np

from . import __version__
from .router import Endpoint, Router
from .verifier import Verifier


# ---- demo -------------------------------------------------------------------

# (question, small-model answer, large-model answer, small-model confidence)
_DEMO = [
    ("What is the capital of France?", "Paris", "Paris", 0.998),
    ("What is 17 * 23?", "391", "391", 0.97),
    ("Translate 'good morning' to Spanish.", "Buenos días", "Buenos días", 0.99),
    ("How many moons does Mars have?", "Two", "Two: Phobos and Deimos.", 0.93),
    ("What is the 20th prime number?", "67", "71", 0.42),
    ("Which year did the Treaty of Westphalia end the Thirty Years' War?",
     "1658", "1648", 0.38),
    ("What is the derivative of x^x?", "x * x^(x-1)", "x^x * (ln x + 1)", 0.40),
    ("Name the author of 'One Hundred Years of Solitude'.",
     "Gabriel García Márquez", "Gabriel García Márquez", 0.995),
]


def _fake_logprobs(n_tokens: int, confidence: float, rng) -> dict:
    """Synthetic OpenAI-style logprobs: top-1 probability near `confidence`."""
    content = []
    for _ in range(n_tokens):
        p = float(min(0.9999, max(0.05, confidence + rng.normal(0, 0.03))))
        rest = [(1 - p) * 0.5 ** (i + 1) for i in range(19)]
        top = [{"token": f"t{i}", "logprob": math.log(max(q, 1e-12))}
               for i, q in enumerate([p] + rest)]
        content.append({"token": "t0", "logprob": top[0]["logprob"], "top_logprobs": top})
    return {"content": content}


def _demo_backends():
    rng = np.random.default_rng(0)
    table = {q: (small, large, conf) for q, small, large, conf in _DEMO}

    def small(messages, **params):
        answer, _, conf = table[messages[-1]["content"]]
        n = max(2, len(answer.split()) * 2)
        return {"choices": [{"message": {"role": "assistant", "content": answer},
                             "logprobs": _fake_logprobs(n, conf, rng)}]}

    def large(messages, **params):
        return {"choices": [{"message": {"role": "assistant",
                                         "content": table[messages[-1]["content"]][1]}}]}

    return small, large


def _cmd_demo(args) -> int:
    small, large = _demo_backends()
    router = Router(small=small, large=large)
    print("Pro-Router demo. Both models are built-in stand-ins with synthetic")
    print("log-probabilities, so this shows the routing flow, not real accuracy.")
    print(f"verifier: {router.verifier}\n")
    print(f"{'score':>6}  {'route':<9} {'question':<44} answer")
    for q, *_ in _DEMO:
        r = router.chat([{"role": "user", "content": q}])
        route = "ship" if not r.escalated else "escalate"
        qs = q if len(q) <= 42 else q[:39] + "..."
        print(f"{r.score:6.3f}  {route:<9} {qs:<44} {r.text}")
    s = router.stats
    print(f"\n{s['shipped']} of {s['requests']} answered by the small model "
          f"(ship rate {router.ship_rate:.0%}); {s['escalated']} escalated.")
    print("\nNext: point it at two real endpoints")
    print("  prorouter chat --small-url http://localhost:8000/v1 --small-model <small> \\")
    print("                 --large-url http://localhost:8001/v1 --large-model <large> \"your question\"")
    return 0


# ---- score / chat -----------------------------------------------------------

def _load_verifier(path: Optional[str]) -> Verifier:
    return Verifier.load(path) if path else Verifier.from_pretrained()


def _cmd_score(args) -> int:
    verifier = _load_verifier(args.verifier)
    raw = sys.stdin.read() if args.file == "-" else open(args.file).read()
    lines = [l for l in raw.splitlines() if l.strip()]
    try:
        docs = [json.loads(raw)]
    except json.JSONDecodeError:
        docs = [json.loads(l) for l in lines]
    for doc in docs:
        x = doc["features"] if isinstance(doc, dict) and "features" in doc else doc
        print(f"{verifier.score(x):.6f}")
    return 0


def _cmd_chat(args) -> int:
    verifier = _load_verifier(args.verifier)
    router = Router(
        small=Endpoint(args.small_url, args.small_model, args.small_api_key),
        large=Endpoint(args.large_url, args.large_model, args.large_api_key),
        verifier=verifier, threshold=args.threshold)
    r = router.chat([{"role": "user", "content": args.prompt}],
                    max_tokens=args.max_tokens, temperature=0.0)
    print(r.text)
    print(f"\n[{r.tier} model | verifier score {r.score:.3f} | threshold "
          f"{r.threshold:.3f} | small {r.small_latency_s:.2f}s"
          + (f", large {r.large_latency_s:.2f}s" if r.escalated else "") + "]",
          file=sys.stderr)
    return 0


# ---- train / calibrate ------------------------------------------------------

def _cmd_train(args) -> int:
    from . import calibrate as C
    from .train import fit, load_traces
    feats, labels, _ = load_traces(args.traces)
    keep = [i for i, y in enumerate(labels) if y is not None]
    feats, labels = [feats[i] for i in keep], [int(labels[i]) for i in keep]
    print(f"[train] {len(feats)} labelled traces, {np.mean(labels):.3f} correct")
    verifier = fit(feats, labels, epochs=args.epochs, seed=args.seed, verbose=True)
    print(f"[train] internal validation AUROC "
          f"{verifier.meta['best_internal_val_auroc']:.4f}")
    if args.ship_rate is not None:
        verifier.threshold = C.threshold_for_ship_rate(
            verifier.score_batch(feats), args.ship_rate)
        print(f"[train] threshold {verifier.threshold:.4f} ships about "
              f"{args.ship_rate:.0%} of the training traces")
    verifier.save(args.out)
    print(f"[train] wrote {args.out}")
    return 0


def _cmd_calibrate(args) -> int:
    from . import calibrate as C
    from .train import load_traces
    verifier = _load_verifier(args.verifier)
    feats, labels, _ = load_traces(args.traces)
    scores = verifier.score_batch(feats)
    labelled = all(y is not None for y in labels)
    if args.min_accuracy is not None:
        if not labelled:
            raise SystemExit("--min-accuracy needs a label on every trace")
        verifier.threshold = C.threshold_for_accuracy(scores, labels, args.min_accuracy)
    else:
        verifier.threshold = C.threshold_for_ship_rate(scores, args.ship_rate)
    if labelled:
        print(json.dumps(C.report(scores, labels, verifier.threshold), indent=1))
    else:
        print(json.dumps({"threshold": verifier.threshold,
                          "ship_rate": float((scores >= verifier.threshold).mean())},
                         indent=1))
    if args.out:
        verifier.source_thresholds = {}
        verifier.save(args.out)
        print(f"[calibrate] wrote {args.out}")
    return 0


def _cmd_patch_vllm(args) -> int:
    from .serving.patch_vllm import main as patch_main
    return patch_main(check=args.check, revert=args.revert, vllm_dir=args.vllm_dir)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="prorouter", description="Token-aware model routing.")
    ap.add_argument("--version", action="version", version=f"prorouter {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="route 8 questions between two stand-in models; no GPU, no network")
    p.set_defaults(fn=_cmd_demo)

    p = sub.add_parser("score", help="score an OpenAI-style response (JSON file or '-')")
    p.add_argument("file")
    p.add_argument("--verifier", help="a .npz or .pt verifier; default: the released one")
    p.set_defaults(fn=_cmd_score)

    p = sub.add_parser("chat", help="route one prompt between two OpenAI-compatible endpoints")
    p.add_argument("prompt")
    p.add_argument("--small-url", required=True)
    p.add_argument("--small-model", required=True)
    p.add_argument("--small-api-key")
    p.add_argument("--large-url", required=True)
    p.add_argument("--large-model", required=True)
    p.add_argument("--large-api-key")
    p.add_argument("--verifier")
    p.add_argument("--threshold", type=float)
    p.add_argument("--max-tokens", type=int, default=256)
    p.set_defaults(fn=_cmd_chat)

    p = sub.add_parser("train", help="train a verifier from labelled traces (needs PyTorch)")
    p.add_argument("--traces", required=True, help="JSONL: features or response, plus label")
    p.add_argument("--out", required=True, help="output .npz")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ship-rate", type=float,
                   help="also store the threshold that ships this fraction")
    p.set_defaults(fn=_cmd_train)

    p = sub.add_parser("calibrate", help="fit the threshold on validation traces")
    p.add_argument("--traces", required=True)
    p.add_argument("--verifier")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ship-rate", type=float)
    g.add_argument("--min-accuracy", type=float)
    p.add_argument("--out", help="write the verifier with the new threshold")
    p.set_defaults(fn=_cmd_calibrate)

    p = sub.add_parser("patch-vllm",
                       help="compute the verifier inside an installed vllm==0.19.1")
    p.add_argument("--check", action="store_true", help="report the state only")
    p.add_argument("--revert", action="store_true", help="restore stock vLLM")
    p.add_argument("--vllm-dir", help="a vLLM tree to patch instead of the installed one")
    p.set_defaults(fn=_cmd_patch_vllm)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

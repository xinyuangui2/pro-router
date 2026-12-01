"""Train and calibrate a verifier for your own small model.

Input: a JSONL file. Each line is {"response": <OpenAI-style response with
logprobs>, "label": 0 or 1}. Collect the responses with logprobs=True,
top_logprobs=20, and label each answer correct (1) or incorrect (0).

    pip install "prorouter[train]"
    python examples/03_train_your_own_verifier.py traces.jsonl my-verifier.npz
"""
import sys

from prorouter import calibrate
from prorouter.train import fit, load_traces

traces, labels, _ = load_traces(sys.argv[1])
cut = int(0.7 * len(traces))

verifier = fit(traces[:cut], labels[:cut], verbose=True)
verifier.calibrate(traces[cut:], labels[cut:], min_accuracy=0.9)

scores = verifier.score_batch(traces[cut:])
print(calibrate.report(scores, labels[cut:], verifier.threshold))
verifier.save(sys.argv[2])

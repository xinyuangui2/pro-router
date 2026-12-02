<p align="center">
  <img src="assets/logo.svg" width="440" alt="Pro-Router">
</p>

<p align="center">
  Answer with a small model. Escalate to a large model only when the answer looks wrong.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.28726">Paper (AAAI-27)</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#use-your-own-models">Your own models</a> ·
  <a href="reproduction/aaai27/">Paper reproduction</a>
</p>

---

Most requests do not need your largest model. Pro-Router sends each request to
a small model first, then decides whether to **ship** that answer or
**escalate** to the large model.

The decision comes from a **verifier**: a 67,329-parameter transformer that
reads the token log-probabilities the small model already produced. It needs
no second model, no extra generation pass and no GPU. Scoring a short answer
takes about a millisecond in NumPy.

## Quickstart

```bash
pip install git+https://github.com/xinyuangui2/pro-router
prorouter demo
```

The install needs only NumPy. The demo routes eight questions between two
built-in stand-in models, so it runs in a second with no GPU and no network:

```
 score  route     question                                     answer
 0.930  ship      What is the capital of France?               Paris
 0.918  ship      What is 17 * 23?                             391
 0.194  escalate  What is the 20th prime number?               71
 ...
```

### Route between two real endpoints

Any OpenAI-compatible server works (vLLM, llama.cpp, Ollama, a hosted API).
The small model must return log-probabilities.

```python
from prorouter import Router, Endpoint

router = Router(
    small=Endpoint("http://localhost:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
    large=Endpoint("http://localhost:8001/v1", "Qwen/Qwen2.5-VL-72B-Instruct"),
)

result = router.chat([{"role": "user", "content": "What is 17 * 23?"}])
result.text        # the answer
result.tier        # "small" or "large"
result.score       # verifier score of the small model's answer
router.ship_rate   # fraction answered by the small model so far
```

Or from the shell:

```bash
prorouter chat "What is 17 * 23?" \
  --small-url http://localhost:8000/v1 --small-model Qwen/Qwen2.5-VL-7B-Instruct \
  --large-url http://localhost:8001/v1 --large-model Qwen/Qwen2.5-VL-72B-Instruct
```

`small` and `large` also accept any function `f(messages, **params)` that
returns an OpenAI-style response, so you can pass an SDK client:

```python
small = lambda messages, **kw: client.chat.completions.create(
    model="my-small-model", messages=messages, **kw)
```

### Score an answer yourself

```python
from prorouter import Verifier

verifier = Verifier.from_pretrained()

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-7B-Instruct", messages=messages,
    logprobs=True, top_logprobs=20,
)
score = verifier.score(response)      # probability the answer is correct
if score >= verifier.threshold:
    ...                               # ship it
```

## Use your own models

The released verifier, `Verifier.from_pretrained()`, was trained on
Qwen2.5-VL-7B-Instruct answers. Its threshold was fit on the paper's benchmark
mix. **Scores and thresholds do not transfer** to another small model, prompt
style or answer length. For your own deployment, do one of these.

**Refit the threshold only.** Collect small-model responses on your traffic and
choose the fraction to ship. This needs no labels.

```python
verifier.calibrate(responses, ship_rate=0.6)
# or, with 0/1 correctness labels:
verifier.calibrate(responses, labels, min_accuracy=0.9)
verifier.save("my-verifier.npz")
```

**Train a verifier for your small model.** Label a few hundred answers as
correct or incorrect (the paper uses an LLM judge), then:

```python
from prorouter.train import fit          # pip install "prorouter[train]"

verifier = fit(responses, labels)        # runs on a CPU
verifier.calibrate(val_responses, val_labels, min_accuracy=0.9)
verifier.save("my-verifier.npz")
```

The same steps from the shell, on a JSONL file with one
`{"response": ..., "label": 0 or 1}` object per line:

```bash
prorouter train --traces train.jsonl --out my-verifier.npz
prorouter calibrate --traces val.jsonl --verifier my-verifier.npz \
  --min-accuracy 0.9 --out my-verifier.npz
```

## How it works

```
                    ┌─────────────┐
   request ────────▶│ pre-scorer  │  optional: a prior from the prompt alone
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │ small model │  answers, and returns token log-probabilities
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐  score < threshold   ┌─────────────┐
                    │  verifier   │─────────────────────▶│ large model │
                    └──────┬──────┘      escalate        └─────────────┘
                           ▼ ship
```

For each generated token the verifier reads four numbers: the log-probability
of the chosen token, the top probability, the negative entropy of the top-20
alternatives, and the position in the answer. A 2-layer transformer turns that
sequence into one probability that the answer is correct.

Other routing signals either run a second model on the GPU (a learned router or
an answer scorer) or spend extra generation passes (self-evaluation prompts).
The verifier reads a byproduct of decoding instead.

## What is in the package

| | | needs |
|---|---|---|
| `prorouter.Verifier` | score an answer; load, save, calibrate | NumPy |
| `prorouter.Router`, `Endpoint` | route between two OpenAI-compatible endpoints | NumPy |
| `prorouter.features` | log-probabilities to verifier input | NumPy |
| `prorouter.calibrate` | thresholds, AUROC, ship-rate reports | NumPy |
| `prorouter.train` | train a verifier | `prorouter[train]` |
| `prorouter.PreScorer` | prompt-only prior (TF-IDF + logistic regression) | `prorouter[prescorer]` |
| `prorouter.serving` | the Ray pipeline from the paper | `prorouter[serving]`, GPUs |

Runnable scripts for each of these are in [`examples/`](examples/).

### The Ray serving pipeline

`Router` handles one request at a time in one process. `prorouter.serving` is
the throughput-oriented pipeline from the paper: small and large models as Ray
actors on separate nodes, a scheduler with a pre-scorer-ordered buffer,
batched dispatch sized by each device's measured rate, and admission control
on KV-cache occupancy.

```bash
pip install "prorouter[serving] @ git+https://github.com/xinyuangui2/pro-router"

python -m prorouter.serving.run_pipeline --records requests.jsonl \
  --small-model Qwen/Qwen2.5-VL-7B-Instruct \
  --large-model Qwen/Qwen2.5-VL-72B-Instruct \
  --head reproduction/aaai27/weights/head.pt \
  --tau reproduction/aaai27/weights/tau.json --concurrency 256
```

It needs a running Ray cluster and stock `vllm==0.19.1`. `run_pipeline`
computes the verifier in the driver. The throughput harness can instead
compute it inside the vLLM sampler; see
[the in-engine verifier](reproduction/aaai27/README.md#the-in-engine-verifier). Placement, the GPU-light
smoke test and the remaining flags are described in
[reproduction/aaai27](reproduction/aaai27/README.md#run-the-pipeline). The
serving modules keep the names they were developed under: `draft` is the small
model, `target` is the large model, and `ACCEPT` / `REGEN` mean ship /
escalate.

## Results from the paper

Three small models routed against Qwen2.5-VL-72B over 15 benchmarks (text,
single-image and multi-image).

| | Qwen2.5-VL-7B | LLaVA-OV-7B | Pixtral-12B |
|---|---|---|---|
| Verifier AUROC (pooled test) | 0.805 | 0.753 | 0.685 |

| | |
|---|---|
| Routing signal latency | 2–3 ms, 19–28× faster than the cheapest baseline |
| End-to-end throughput vs. the best baseline signal | 1.16–1.28× |
| Throughput retained at 1000 ms one-way network latency | 90–96% |

Everything needed to reproduce the paper lives in
[`reproduction/aaai27/`](reproduction/aaai27/): the five-stage verifier
pipeline, the benchmark manifest, the released weights and the throughput
harness.

## Development

```bash
git clone https://github.com/xinyuangui2/pro-router && cd pro-router
pip install -e ".[dev]"
pytest
```

The tests need no GPU and no Ray. They cover the public API, check NumPy
inference against PyTorch, and run 23 scheduler tests against stub actors.

## Citing

```bibtex
@inproceedings{gui2027prorouter,
  title     = {Pro-Router: Token-Aware Progressive Model Routing with Adaptive
               Edge-Cloud Collaboration for Efficient Multimodal LLM Inference},
  author    = {Gui, Xinyuan and Wang, Shaowen and Sun, Sheng and Wang, Zijian
               and Yu, Zishu and Yang, Zheming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). No dataset
content or third-party model weights are redistributed.

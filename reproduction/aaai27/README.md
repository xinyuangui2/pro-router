# Reproducing the AAAI-27 paper

This folder holds everything specific to **Pro-Router: Token-Aware Progressive
Model Routing with Adaptive Edge-Cloud Collaboration for Efficient Multimodal
LLM Inference** ([arXiv](https://arxiv.org/abs/2608.28726)). The library
itself is the `prorouter` package at the repository root.

```
verifier/                 train and evaluate the verifier, end to end
  run_all.sh                the five-stage pipeline
  bench_mix_manifest.json   the benchmark mix, by dataset-native record id
  src/                      build records, extract features, judge, train, score, eval
  build_tau_table.py        per-source threshold table
train_prescorer.py        train the TF-IDF pre-scorer
run_throughput_bench.py   throughput / saturation / latency-injection harness
weights/                  the released verifier (head.pt) and threshold table (tau.json)
ablations/                the hidden-state head used in the ablation table
tools/                    the probe that produced the verify-prompt templates
```

## Install

Run every command below from the repository root unless it says otherwise.

```bash
pip install -e ".[serving]"
pip install -r reproduction/aaai27/requirements.txt
export HF_TOKEN=...          # dataset download
export OPENAI_API_KEY=...    # judge labels
```

Python 3.9+, `vllm==0.19.1`, `ray[default]`. `prorouter/serving/hardware.py`
autodetects GPU count, dtype and actor placement, so the same commands run on
one GPU or across a multi-node cluster.

## Results

From the paper. Three small models routed against a shared Qwen2.5-VL-72B
target, over 15 benchmarks spanning single-image, multi-image and text.

| | Qwen2.5-VL-7B | LLaVA-OV-7B | Pixtral-12B |
|---|---|---|---|
| Verifier AUROC (pooled test) | 0.805 | 0.753 | 0.685 |

| | |
|---|---|
| Routing signal latency | 2–3 ms, **19–28× faster** than the cheapest baseline |
| End-to-end throughput vs. best baseline signal | **1.16–1.28×** (up to 2.57× vs. the weakest) |
| vs. the same policy as a Ray Serve deployment graph | **1.77–1.79×** |
| Throughput retained at 1000 ms one-way network latency | **90–96%** |
| Largest deployment (3 cloud + 4 edge devices) | **5.8–6.9×** a single cloud device |

Ablations, on the same deployment:

| variant | AUROC (Qwen) | throughput | latency |
|---|---|---|---|
| **Pro-Router (full)** | **0.805** | **124 req/s** | **754 ms** |
| hidden states instead of sampling features (3584 dims/token) | 0.758 | 95 req/s | 932 ms |
| quantile summary + MLP instead of the sequence transformer | 0.691 | 118 req/s | 783 ms |
| without batched dispatch | 0.805 | 28 req/s | 1038 ms |
| without the KV-cache admission gate | 0.805 | 112 req/s | 1634 ms |

Both pipeline optimizations are load-bearing: one remote call per request
collapses throughput 4.4×, and removing the admission gate more than doubles
latency through KV-cache preemption.

## Train and evaluate the verifier

```bash
cd reproduction/aaai27/verifier && ./run_all.sh runs
```

Five stages: build records from the manifest, generate with the small model and
capture per-token features (**needs a GPU**), label with the judge, train the
verifier, evaluate. The benchmark is a five-source multimodal mix (ChartQA,
DocVQA, MathVista, MMBench, MMMU) pinned by dataset-native record id in
`bench_mix_manifest.json` (679 val / 682 test). No dataset content is
redistributed; stage 1 fetches it from the original sources.

No OpenAI key? Judge with a local OpenAI-compatible server instead:

```bash
JUDGE_BASE_URL=http://localhost:8001/v1 JUDGE_MODEL=Qwen/Qwen2.5-VL-32B-Instruct \
  ./run_all.sh runs
```

A weaker judge gives noisier labels, so the numbers move.

**Known drift:** the upstream DocVQA dataset changed after the manifest was
made. Stage 1 now skips DocVQA with a warning and builds 579 val / 582 test
records from the other four sources.

Results land in `runs/results/verifier_accuracy.json`. `SMOKE=1` caps stage 2 at
32 records per split for a fast path through all five stages; `LIMIT=N` sets
another cap.

Then train the pre-scorer on the same split:

```bash
python reproduction/aaai27/train_prescorer.py \
    --answers reproduction/aaai27/verifier/runs/features/bench_val_answers.jsonl \
    --labels  reproduction/aaai27/verifier/runs/labels/val.json \
    --out     prescorer.pkl
```

## Run the pipeline

```bash
python -m prorouter.serving.run_pipeline --records bench_test.jsonl \
  --small-model Qwen/Qwen2.5-VL-7B-Instruct \
  --large-model Qwen/Qwen2.5-VL-72B-Instruct \
  --head reproduction/aaai27/weights/head.pt \
  --tau reproduction/aaai27/weights/tau.json \
  --scorer prescorer.pkl --concurrency 256
```

Needs a running Ray cluster. For a GPU-light smoke test that still routes every
request through the verifier:

```bash
python -m prorouter.serving.run_pipeline --records bench_test.jsonl \
  --mock-large --force-cascade
```

**`--mock-large` on its own is not a smoke test.** The stub reports 0% GPU
utilization and an empty queue, so backpressure spills every request past the
small model and the verifier never executes, while the run still reports 0
errors. `--force-cascade` is what routes through it.

Throughput and scaling numbers come from the bench harness, which drives one
isolated configuration per invocation:

```bash
python reproduction/aaai27/run_throughput_bench.py --cell cascade_gate \
  --records bench_test.jsonl --label my_run --out-dir runs/
```

`--cell target_only` and `--cell draft_only` measure each tier alone, so the
pipeline's throughput can be checked against the sum of its parts.

## The in-engine verifier

With stock vLLM, the driver computes the verifier features from the top-20
log-probabilities. The in-engine verifier moves the features and the
ship-or-escalate decision into vLLM's sampler, so they are produced during
decoding. It changes 11 Python modules of `vllm==0.19.1` and needs no
recompilation. There are two ways to turn it on.

**At run time (recommended).** Set one environment variable:

```bash
PROROUTER_VLLM_INENGINE=1 python reproduction/aaai27/run_throughput_bench.py ...
```

The variable makes the patched vLLM available. `run_throughput_bench.py` then
requests the in-engine features and decision. `run_pipeline` always uses the
driver-side verifier, with or without the variable.

An import hook (`prorouter/serving/inengine.py`) applies the patch to the
vLLM source in memory when each module is imported. No file in the vLLM
installation changes. The hook also reaches the child processes that vLLM
starts. It refuses to run when vLLM is not version 0.19.1 or its source does
not match the patch.

**On disk.** `prorouter patch-vllm` writes the same change into the installed
vLLM with `git apply`. `--check` reports the state and `--revert` restores
stock vLLM. Run it on every node that hosts a small model.

Both ways run the same code: the patch is
`prorouter/serving/vllm_patch/in_engine_head.patch`.

**The two verifier paths are not numerically identical.** The driver computes
the entropy feature over the top-20 candidates, renormalised; the released
verifier was trained on that. The in-engine sampler computes it over the full
vocabulary. On 20 test records the entropy feature differed by up to 0.153 and
1 of 20 ship-or-escalate decisions changed.

### Notes from a clean run

A full run on one 8×A100 node (4 GPUs per tier) takes about 4 minutes for
`run_all.sh`. Things that look like failures and are not:

- At engine shutdown the log can show `resource_tracker ... KeyError: '/psm_...'`
  and `c10d ... recvValue` stack traces. They come after the summary, and the
  exit code is 0.
- Without `HF_TOKEN`, stage 1 warns about unauthenticated requests and
  continues.

On a managed Ray platform (Anyscale, for example), do not run `ray start` or
`ray stop` on the node: they collide with the platform's own Ray. Use the
platform's cluster with `--ray-address auto`, with this package installed in the
cluster's Python environment. If you need a separate environment, start a second
Ray head on non-default ports with its own temp directory and pass its address.

## Placement on a cluster

`prorouter/serving/launcher.py` holds two node-level resource keys, both empty
by default so placement is unconstrained until you name a resource your cluster
actually advertises:

```bash
DRAFT_RESOURCE=<small-model node label> \
TARGET_RESOURCE=<large-model node label> python -m prorouter.serving.run_pipeline ...
```

`--small-resource` / `--large-resource` override them for a single run. The
paper's deployment is one 8×A100 node for the 72B model and N 4×A10G nodes for
the small tier.

## Thresholds are per-deployment

`weights/tau.json` was calibrated for one model pair on one benchmark mix.
**It does not transfer.** Reused elsewhere it sits below the whole score
distribution, the router ships ~93% of requests, and the ship rate degenerates
to the small model's base rate. Recalibrate on your own validation split with
`verifier/build_tau_table.py` or `verifier/src/calibrate_tau.py`.
`run_pipeline` warns per source when the escalation rate leaves the 5–95% band.

## Naming

The paper and the serving code grew up at different times, so some names differ:

| paper | code |
|---|---|
| token-aware verifier | confidence head, `head`, `gate` |
| ship / escalate | `ACCEPT` / `REGEN` |
| small model (edge) | `draft` |
| large model (cloud) | `target` |
| routing | `cascade` |

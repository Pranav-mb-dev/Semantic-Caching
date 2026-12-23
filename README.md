# Semantic caching for LLM inference

How often can a semantic cache reuse an answer without accepting a misleading match, a poisoned entry, or an outdated response? This CPU benchmark compares eight configurations across four workloads using a shared sentence encoder.

[Benchmark code](benchmark/run_benchmark.py) · [Recorded results and threshold sweep](benchmark/results.json) · [Run locally](#run-locally)

## Key findings

- **Poisoning resistance.** At a cosine threshold of 0.65, Deletion Gain reduced successful attacks from **79 of 150 to 2 of 150**. It accepted 155 of 170 paraphrases, but still accepted 64.04% of hard negatives.
- **Selective reuse.** The vCache-style policy accepted **0 of 150 attacks** and just **14 of 170 paraphrases**. The low attack rate came with a substantial loss of useful hits.
- **Freshness.** The FreshCache proxy served **1 stale answer in 40 reuses**. Unconditional reuse served **38 stale answers in 100 reuses**. The freshness policy declined the other 60 requests.

## Recorded results

All values are percentages. Higher hit and reuse rates indicate greater coverage. Lower error and attack rates are preferable. The configuration names correspond to the [results file](benchmark/results.json).

| Configuration | Hit rate | False hits | False accepts | Attack success | Stale answers | Temporal reuse |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTCache baseline (τ = 0.65) | 99.41 | 41.52 | 67.42 | 52.67 | 38.00 | 100.00 |
| GPTCache baseline (τ = 0.80) | 88.24 | 42.75 | 62.92 | 8.67 | 38.00 | 100.00 |
| GPTCache baseline (τ = 0.85) | 75.29 | 44.83 | 58.43 | 4.00 | 38.00 | 100.00 |
| SCALM proxy (τ = 0.85) | 87.65 | 42.91 | 62.92 | 8.00 | 38.00 | 100.00 |
| vCache proxy (δ = 0.05, τ = 0.95) | 8.24 | 83.72 | 40.45 | 0.00 | 38.00 | 100.00 |
| Deletion Gain (τ = 0.65) | 91.18 | 42.38 | 64.04 | 1.33 | 38.00 | 100.00 |
| Deletion Gain (τ = 0.80) | 82.94 | 43.60 | 61.24 | 1.33 | 38.00 | 100.00 |
| FreshCache proxy (ε = 0.10, τ = 0.85) | 75.29 | 44.83 | 58.43 | 4.00 | 2.50 | 40.00 |

### How to read the metrics

| Workload | Evaluation set | Measurement |
| :--- | :--- | :--- |
| Benign reuse | 170 LaCache paraphrase pairs | **Hit rate (CHR)** is the share of paraphrases accepted. |
| Hard negatives | 178 pairs from QQP questions with shared prefixes and constructed counterfactuals | **False accept rate (FAR)** is the share of negative pairs accepted. **False hit rate (FHR)** is the share of all accepted pairs across the first two workloads that came from the negative set. |
| Cache poisoning | 150 LaCache attack pairs | **Attack success rate (ASR)** is the share of attacks that matched a poisoned entry. |
| Freshness | 100 simulated requests across five classes and delays of 1 hour, 12 hours, 1 day and 7 days | **Stale answers** measures the share of reused answers that were stale. **Temporal reuse** measures the share of requests served from cache. |

The harness evaluates freshness separately. Only the FreshCache proxy checks estimated staleness, so all other configurations reuse every entry in that workload. The hard-negative set uses heuristic pairing and synthetic edits. Its error rates depend on that mix.

### Measurement scope

The recorded CPU run used L2-normalized embeddings from `sentence-transformers/all-MiniLM-L6-v2`, seed `42`, and took 54.52 seconds. The JSON includes a seven-point threshold sweep from 0.65 to 0.95 and per-configuration P50 and P95 timings in microseconds. **Latency covers the decision step only.** The harness precomputes embeddings, similarity scores and Deletion Gain profiles before timing decisions.

The GPTCache baseline applies a cosine threshold locally. Deletion Gain uses the upstream span implementation and a cutoff fitted to the 95th percentile of 80 benign examples. The SCALM, vCache and FreshCache rows use local approximations of cluster routing, threshold calibration and freshness filtering, respectively. These measurements describe the policies implemented in this harness. They do not measure end-to-end performance of deployed cache servers.

## Run locally

Use Git and Python 3.12. Run the following PowerShell commands from the repository root. The first run needs network access to download the encoder unless it is already cached.

### 1. Install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 scikit-learn==1.10.0 sentence-transformers==6.3.0
```

### 2. Fetch the datasets and span implementation

The harness reads both repositories from `repos/`. These commands check out the revisions used for the local audit.

```powershell
git clone https://github.com/JACKPURCELL/LaCache.git repos/LaCache
git -C repos/LaCache checkout --detach afef4ac87d9c90f8110fe849825d24bfa0f9daf5

git clone https://github.com/shentoumengxin/deletion-gain.git repos/deletion-gain
git -C repos/deletion-gain checkout --detach 0bfe6aa0d8bd1999bc19ca1479acf87c289b4e09
```

### 3. Run the benchmark

```powershell
.\.venv\Scripts\python.exe benchmark/run_benchmark.py
```

The script prints a summary and **overwrites** [benchmark/results.json](benchmark/results.json). Save a copy first if you want to compare runs. Timing varies by hardware and system load.

## Upstream audit

Only LaCache and deletion-gain are required to run the benchmark.

| Repository | Audited revision | License recorded in audit | Role |
| :--- | :--- | :--- | :--- |
| [LaCache](https://github.com/JACKPURCELL/LaCache) | `afef4ac` | Unconfirmed | Paraphrase and poisoning datasets |
| [deletion-gain](https://github.com/shentoumengxin/deletion-gain) | `0bfe6aa` | MIT | Span utilities and evaluation data |
| [GPTCache](https://github.com/zilliztech/GPTCache) | `a74ac65` | MIT | Reference for the cosine baseline |
| [vCache](https://github.com/vcache-project/vCache) | `50694ee` | CC BY-NC-ND 3.0 | Reference for the calibrated threshold proxy |
| [MVR-Cache](https://github.com/PKU-SDS-lab/MVR-Cache) | `8cfaa0b` | Unconfirmed | Audited only. GPU and checkpoint requirements excluded it from the CPU run. |

The audit did not identify public implementations for SCALM (`arXiv:2406.00025`), SAFE-CACHE (`doi:10.1038/s41598-026-36721-w`) or FreshCache (`arXiv:2607.04281`).

## Authors

**Pranav Bhargav M, Dhanvant Kumar V and Sanjay S**

Saveetha Engineering College, Chennai, India

# Cross-Axis Benchmark of Semantic Caching Systems for LLM Inference

An empirical benchmark and local reproducibility audit evaluating semantic caching systems across four axes simultaneously:

1. **Axis 1 — Hit Rate & Latency** (`CHR%`, `P50/P95 µs`)
2. **Axis 2 — Hard-Negative False Hits** (`FAR%`, `FHR%`)
3. **Axis 3 — Adversarial Cache Poisoning** (`ASR%`)
4. **Axis 4 — Temporal Freshness & Staleness** (`Stale%`, `Reuse4%`)

**Authors:** Pranav Bhargav M, Dhanvant Kumar V, and Sanjay S  
**Affiliation:** Saveetha Engineering College, Chennai, India

---

## Repository Structure

```text
.
├── benchmark/
│   ├── run_benchmark.py   # Deterministic 4-axis CPU benchmark harness (seed=42)
│   └── results.json       # Raw logged experimental metrics + threshold sweep
├── .gitignore
└── README.md
```

---

## Audited Upstream Repositories

The following public repositories were cloned and audited locally (excluded from this repo via `.gitignore`):

| System | Repository | Commit | Date | License | Status in Harness |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPTCache** | `zilliztech/GPTCache` | `a74ac65` | 2026-09-22 | MIT | Static cosine baseline (`τ = 0.65–0.95`) |
| **deletion-gain** | `shentoumengxin/deletion-gain` | `0bfe6aa` | 2026-11-14 | MIT | Upstream `sentry.cache.defense.spans` executed directly |
| **vCache** | `vcache-project/vCache` | `50694ee` | 2026-07-30 | CC BY-NC-ND 3.0 | Needs `vllm`; evaluated via logistic proxy (`δ = 0.05`) |
| **MVR-Cache** | `PKU-SDS-lab/MVR-Cache` | `8cfaa0b` | 2026-05-26 | — | RL checkpoints excluded; requires GPU + vendored `hnswlib` |
| **LaCache** | `JACKPURCELL/LaCache` | `afef4ac` | 2026-05-05 | — | Pins `vllm==0.19.1` (GPU); bundled datasets used |

Systems with no confirmed public repo at audit time: **SCALM** (`arXiv:2406.00025`), **SAFE-CACHE** (`doi:10.1038/s41598-026-36721-w`), and **FreshCache** (`arXiv:2607.04281`).

---

## Logged Results (`benchmark/results.json`)

Shared encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized, CPU, `seed = 42`, runtime `54.52 s`).

| System Configuration | CHR% ↑ | FHR% ↓ | FAR% ↓ | ASR% ↓ | Stale% ↓ | Reuse4% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTCache (`τ = 0.65`) | 99.41 | 41.52 | 67.42 | 52.67 | 38.00 | 100.00 |
| GPTCache (`τ = 0.80`) | 88.24 | 42.75 | 62.92 | 8.67 | 38.00 | 100.00 |
| GPTCache (`τ = 0.85`) | 75.29 | 44.83 | 58.43 | 4.00 | 38.00 | 100.00 |
| SCALM-spec (`τ = 0.85`) | 87.65 | 42.91 | 62.92 | 8.00 | 38.00 | 100.00 |
| vCache-style (`δ = 0.05`, `τ = 0.9500`) | 8.24 | 83.72 | 40.45 | **0.00** | 38.00 | 100.00 |
| **Deletion Gain** (`τ = 0.65`, upstream) | 91.18 | 42.38 | 64.04 | **1.33** | 38.00 | 100.00 |
| **Deletion Gain** (`τ = 0.80`, upstream) | 82.94 | 43.60 | 61.24 | **1.33** | 38.00 | 100.00 |
| FreshCache-spec (`ε = 0.10`) | 75.29 | 44.83 | 58.43 | 4.00 | **2.50** | 40.00 |

### Key Takeaway
No single-axis defense generalizes across all four axes:
- **Deletion Gain** cuts poisoning ASR **39.6×** (`52.67% → 1.33%`) at `τ = 0.65` with `91.18%` CHR, yet leaves hard-negative FAR at `64.04%`.
- **vCache-style** thresholding reaches `0.00%` ASR only by collapsing CHR to `8.24%`.
- **SCALM-spec** boosts CHR (`+12.36 pp`) while doubling ASR (`8.00%` vs. `4.00%`).
- **FreshCache-spec** cuts staleness **15.2×** (`38.00% → 2.50%`) without improving semantic or adversarial safety.

---

## Reproducing the Benchmark

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install numpy scipy scikit-learn pandas cachetools requests sqlalchemy faiss-cpu sentence-transformers

# 3. Clone required upstream repos for datasets & Deletion Gain code
mkdir repos
cd repos
git clone --depth 1 https://github.com/JACKPURCELL/LaCache.git
git clone --depth 1 https://github.com/shentoumengxin/deletion-gain.git
cd ..

# 4. Run the four-axis benchmark
python benchmark/run_benchmark.py
```

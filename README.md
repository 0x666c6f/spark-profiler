# spark-profiler

Profile LLM inference on NVIDIA DGX Spark (GB10). Combine a CUDA trace, checkpoint headers and optional startup logs into a self-contained HTML dashboard, JSON report and SQLite summary. Offline analysis uses the Python 3.10+ standard library.

## Quickstart

Use Linux with a compatible hybrid MoE checkpoint. The weight model expects NemoChonk-style `params.json`, `consolidated.safetensors.index.json` and `consolidated-*.safetensors` shards. The default protection policy assumes 28 MoE layers.

```bash
pip install -e .
model=~/models/nemochonk
spark-prof weights --model-dir "$model"
spark-prof startup --log samples/nemochonk-8k-prefill/startup.txt
```

With NVIDIA Nsight Systems on PATH, replace `inference.py` with your local CUDA workload. Capture launches the command after `--` and waits for it to finish.

```bash
spark-prof capture --mode nsys --out-dir capture -- python inference.py
nsys export --type sqlite --output capture/profile.sqlite capture/profile.nsys-rep
spark-prof analyze --model-dir "$model" --trace capture/profile.sqlite --out-dir report
spark-prof serve --report-dir report
```

Open [the local dashboard](http://127.0.0.1:8787/report.html) or open `report/report.html` directly. The server binds to loopback and exposes the entire selected directory. Serve only trusted reports.

## Commands and modules

| Command | What it does |
| --- | --- |
| `analyze` | `trace_analyzer` reads Chrome trace JSON or Nsight SQLite, merges kernel intervals and attributes CPU gaps. `memory_budget` combines weight, KV and scratch estimates with Linux memory statistics. `cli` and `dashboard` write the three outputs. |
| `weights` | `weight_ledger` validates shard headers and models packed bytes by tensor, component and layer. Compare `--profile stock` with the default `prod`. |
| `startup` | `startup_parser` extracts phase boundaries, weight load times and FP3 markers from a timestamped server log. |
| `capture` | `collector` wraps `nsys` or `perf`. The default `sample` mode polls local metrics and memory and appends compact records to `telemetry.jsonl`. `vllm` also calls the local profiling start and stop endpoints. |
| `sensitivity` | Compare protection sets with optional local scores. `live` interprets measured scores and runtime layer IDs. |
| `serve` | Serve an existing report directory on port 8787 or a chosen `--port`. |
| `compare` | `monitoring` builds a side-by-side Spark A vs Spark B serving comparison from read-only Prometheus queries, saved snapshots or local telemetry. |

For prefill, pass the actual batch token count with `--tokens`. Analysis also discovers `prefill_profile.json`, `kernels.json` and `server_startup.log` beside the trace. Use `--startup-log` to select another log.

## Interpreting results

The GB10 bandwidth roofline divides **273 GB/s** by modeled active weight bytes per token. It assumes uniform expert routing and one weight pass, including the draft when enabled. KV reads, compute and scheduling can lower measured throughput.

The **PDL overlap guard** flags overlap above 2% of summed kernel time. Programmatic dependent launch can let kernels run concurrently. Use the union of intervals for GPU busy time and incremental wall time to estimate the effect of removing a kernel group. Overlap alone cannot identify the launch mechanism.

The eight opportunity detectors in `detectors.py` cover weight bandwidth, layer quantization sensitivity, LM head and multi-token prediction, expert routing and sparse W2 slots, GDP fusion and copies, SM121 tiling and activation math, PDL overlap, and unified memory pressure and cold load. Each finding includes evidence and an estimated impact.

When a report carries serving telemetry, two more detectors run. `mtp_concurrency_variance` flags acceptance spread ≥10 pp across concurrency buckets. `long_prefill_ram` flags a `>8K` p95 TTFT above 4× the `<1K` p95, or MemAvailable below 20 GiB.

### Protection Lab

Compare the cost of retaining selected experts in MXFP4 while packing others in FP3. `--protect-layers` uses zero-based MoE ordinals. `--candidate` uses global layer indices, including positions occupied by non-expert layers.

```bash
spark-prof sensitivity --model-dir "$model" --protect-layers 0,1,26,27 --candidate 6,8,10,65,67
```

Supply `--scores scores.json` for local sensitivity ranking, for example `{"6":{"nmse":0.002}}`. Local reconstruction error cannot establish end-to-end quality. Optional `--measure report-audit` runs calibration and a GPU audit in the current Python environment. It requires a compatible vLLM build with Humming support, PyTorch, safetensors and GPU access.

## Serving telemetry and Spark A/B comparison

`spark_profiler/monitoring.py` uses only the standard library. Prometheus access is read-only: `GET /api/v1/label/__name__/values` and `GET /api/v1/query_range`, with series selected by the `target` label. The `vllm:*` metric family is tried first, with automatic fallback to `tensorfold:*`.

```bash
spark-prof compare --prom-url http://127.0.0.1:9090 --node-a spark-a --node-b spark-b \
  --label-a "Spark A (W25 v3)" --label-b "Spark B (Baseline MXFP4)" --window 1h --step 30s --out-dir report-ab
# Offline: reuse saved snapshots (snapshot-a.json, snapshot-b.json or a report.json)
spark-prof compare --snapshot-a report-ab/snapshot-a.json --snapshot-b old/snapshot-b.json --out-dir report-ab2
# Add a weights / KV / scratch split: --memory-a analyze-report/report.json (or {"weights_gib":..,"kv_gib":..,"scratch_gib":..})
```

Each side is resolved in this order: `--snapshot-x`, then `--telemetry-x` (local JSON/JSONL or a `capture` directory), then Prometheus. Missing or idle nodes produce an inactive summary with a reason; they never cause an error. `compare` writes `report.json`, a self-contained `report.html`, `snapshot-a.json`, `snapshot-b.json` and `summary.sqlite` (`ab_deltas`, `mtp_buckets` and `ttft_segments` tables).

`analyze` accepts the same telemetry: `--prom-url` with `--node spark-a`, or `--telemetry PATH`. Add `--ab-compare` (with `--node-b` or `--snapshot-b`) to embed the A/B view. The dashboard gains a *Serving telemetry* or *Spark A / B* tab. In analyze, host RAM is paired with the `memory_budget` weights / KV / scratch split.

| Panel | What it reports |
| --- | --- |
| MTP acceptance | `accepted / drafted` overall and per concurrency bucket: `c1` (0 < running ≤ 1), `c4` (2–5), `c8+` (≥ 6). Gives samples, totals, acceptance %, per-bucket stdev, cross-bucket `spread_pp`, and a verdict separating MTP variance from kernel regressions. Each step's counter delta is aligned with `avg_over_time(num_requests_running)`. When short requests are invisible to the gauge, the step falls back to `max_over_time`, then to Little's law (Δ`request_inference_time_seconds_sum` / Δt). `concurrency_basis` records which basis was used. |
| Adaptive MoE router | `active_k` mean/min/max/p95, `nominal_k` (default 10, `--nominal-k`), `pruning_rate_pct = 100·(1 − active_k/nominal_k)` and `distinct_experts_per_step` mean/max. Read from `(vllm\|tensorfold):moe_*active_k*` / `*distinct_experts*` gauges or `_sum`/`_count` pairs, or from local records. If absent: `available: false` plus a `reason`, shown as "Not exposed on this node". |
| TTFT by prompt length + host RAM | Count, p50, p95 and mean (ms) for `<1K` (<1024), `1K–8K` (1024–8192) and `>8K` tokens. `source: "request_samples"` is exact per request. `source: "prometheus_range_estimate"` splits each step's TTFT histogram delta by that step's prompt-length mix, interpolated inside the prompt-token buckets. Paired with MemAvailable, MemTotal, used and minimum available GiB, plus a weights / KV / scratch / other breakdown. |
| A/B | TTFT (overall and per segment), TPOT, generation tok/s (window and busy steps), MTP (overall and per bucket), MoE router, KV cache usage and host RAM. Each row has a `Δ (A vs B)` badge: `(A − B)/|B|`, coloured where lower or higher is unambiguously better. |

Local telemetry records (JSONL, a JSON list, or `{"records"|"requests"|"samples"|"steps": [...]}`) can mix these kinds:

```json
{"prompt_tokens": 9000, "ttft_ms": 812, "tpot_ms": 11.5}
{"running": 4, "accepted": 61, "drafted": 100, "generation_tokens": 420, "seconds": 30}
{"active_k": [6, 7, 6.5], "distinct_experts": 48, "nominal_k": 10}
{"kind": "snapshot", "ts": 1797700000.0, "metrics": {"vllm:num_requests_running": 2, "vllm:time_to_first_token_seconds_bucket": {"0.1": 3, "inf": 4}}}
```

Aliases such as `prompt_len`, `usage.prompt_tokens`, `ttft_s`, `num_requests_running` and `moe_active_k` are accepted. Snapshot records are what `capture --mode sample` writes; existing `*.metrics` and `*.meminfo` capture files are parsed directly too.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests reconstruct a trace from compact JSON Lines and create a temporary sparse checkpoint on a filesystem that supports sparse files. No GPU, downloaded weights or running server is required.

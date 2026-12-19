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
| `capture` | `collector` wraps `nsys` or `perf`. The default `sample` mode polls local metrics and memory. `vllm` also calls the local profiling start and stop endpoints. |
| `sensitivity` | Compare protection sets with optional local scores. `live` interprets measured scores and runtime layer IDs. |
| `serve` | Serve an existing report directory on port 8787 or a chosen `--port`. |

For prefill, pass the actual batch token count with `--tokens`. Analysis also discovers `prefill_profile.json`, `kernels.json` and `server_startup.log` beside the trace. Use `--startup-log` to select another log.

## Interpreting results

The GB10 bandwidth roofline divides **273 GB/s** by modeled active weight bytes per token. It assumes uniform expert routing and one weight pass, including the draft when enabled. KV reads, compute and scheduling can lower measured throughput.

The **PDL overlap guard** flags overlap above 2% of summed kernel time. Programmatic dependent launch can let kernels run concurrently. Use the union of intervals for GPU busy time and incremental wall time to estimate the effect of removing a kernel group. Overlap alone cannot identify the launch mechanism.

The eight opportunity detectors in `detectors.py` cover weight bandwidth, layer quantization sensitivity, LM head and multi-token prediction, expert routing and sparse W2 slots, GDP fusion and copies, SM121 tiling and activation math, PDL overlap, and unified memory pressure and cold load. Each finding includes evidence and an estimated impact.

### Protection Lab

Compare the cost of retaining selected experts in MXFP4 while packing others in FP3. `--protect-layers` uses zero-based MoE ordinals. `--candidate` uses global layer indices, including positions occupied by non-expert layers.

```bash
spark-prof sensitivity --model-dir "$model" --protect-layers 0,1,26,27 --candidate 6,8,10,65,67
```

Supply `--scores scores.json` for local sensitivity ranking, for example `{"6":{"nmse":0.002}}`. Local reconstruction error cannot establish end-to-end quality. Optional `--measure report-audit` runs calibration and a GPU audit in the current Python environment. It requires a compatible vLLM build with Humming support, PyTorch, safetensors and GPU access.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests reconstruct a trace from compact JSON Lines and create a temporary sparse checkpoint on a filesystem that supports sparse files. No GPU, downloaded weights or running server is required.

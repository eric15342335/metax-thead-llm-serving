# DeepSeek V4 Flash preview checkpoint: eager-mode profiler capture

2026-10-27, 8 x C550, vLLM 0.28.0.

Eager-mode (no CUDA graphs) profiler capture of the DeepSeek V4 Flash preview checkpoint on 27 October 2026 at 20:48, kept because the batch-1 roofline report cites its traces and AllReduce tables.

Files: `allreduce-rank0.csv`, `allreduce-rank1.csv`, `allreduce-rank2.csv`, `allreduce-rank3.csv`, `allreduce-rank4.csv`, `allreduce-rank5.csv`, `allreduce-rank6.csv`, `allreduce-rank7.csv`, `allreduce-summary.csv`, `profile_capture_eager_20261027_2048.sh`, `profiler_out_0.txt`, `profiler_out_1.txt`, `profiler_out_2.txt`, `profiler_out_3.txt`, `profiler_out_4.txt`, `profiler_out_5.txt`, `profiler_out_6.txt`, `profiler_out_7.txt`. `run.yaml` holds the metadata.

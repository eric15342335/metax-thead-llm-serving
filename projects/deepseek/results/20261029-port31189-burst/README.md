# Short request burst — 29 October 2026

Server on SSH 31189: DeepSeek V4 Flash preview W8A8, TP8, max model length 1,048,576, max sequences 16, batch tokens 4096, GPU memory utilization 0.85 and full decode graphs. The RAM keeper PID 14738 held the verified checkpoint; weights loaded from it in 21.92 seconds. Server startup reported 1,766,776 KV tokens and maximum concurrency 1.68 at full model length.

Sent 100 short requests simultaneously using `seq 1 100 | xargs -P 100 -n 1` and `curl --max-time 180`; [request.json](request.json) contains the request (11 prompt tokens, maximum 16 output tokens, thinking off). The 100 requests returned HTTP 200 in four seconds; all 100 responses answered `2` and stopped. The one-second [metrics samples](metrics.txt) observed up to 83 waiting. This is a short-request queue and smoke test, not an OOM or accuracy test for 100 full-length prompts. The 103 raw files were copied from `/root/deepseek-w8a8/burst-20261029-1543` with `lib/xfer.sh` and verified by size and SHA-256.

Earlier tests on the same model stack found wrong answers for concurrent 32K prompts and an empty answer for a roughly 1M prompt. Those limitations remain unresolved.

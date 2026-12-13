# Optimization research prompts and reports — 29 October 2026

Four read-only Codex research agents ran from the local computer on 29 October
2026. The checked, combined result is
[optimization-research-20261029.md](../20261029-glm-5.3-flash-optimization-research.md).

| File | Content |
| --- | --- |
| context.md | Shared prompt: hardware, model, current deployment, measurements and report format |
| brief-parallelism.md, report-parallelism.md | Parallelism layouts; `gpt-6.1-sol`, reasoning effort xhigh |
| brief-speculative.md, report-speculative.md | Speculative decoding; `gpt-6-luna`, max |
| brief-optimizations.md, report-optimizations.md | Other runtime optimizations; `gpt-6-luna`, max |
| brief-platform.md, report-platform.md | Upstream, fork and PPU support evidence; `gpt-6-luna`, max |
| vendor-server-args.txt | The 528 `server_args` entries of the 29 October `--mem-fraction-static 0.86` launch, one `key = value` per line |

Each agent read `context.md` followed by its brief on standard input
(codex-cli 0.165.0):

```bash
cat context.md brief-NAME.md | codex exec -m MODEL -c 'model_reasoning_effort="EFFORT"' -c 'web_search="live"' -s read-only --skip-git-repo-check --color never -C DIR -o DIR/report-NAME.md -
```

The agents could search the web and read local files, but could not write
files or reach the servers. Paths inside the files point at the original
scratchpad copies. `vendor-server-args.txt` comes from the `server_args=` line
of `profile-retry-20261029.log` in
`long-results-retry-20261029.tar.gz`.

One missing space was inserted in `report-parallelism.md` ("about 22 GiB"); a
whitespace-stripped comparison with the original shows no other change. The
raw Codex transcripts are not included.

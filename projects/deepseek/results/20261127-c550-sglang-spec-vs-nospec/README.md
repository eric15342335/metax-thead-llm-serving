# DeepSeek C550: no speculative decoding vs. DSpark

One concurrency chart overlays two runs of deepseek-v4-flash-0731-w8a8 on 8x MetaX C550 (TP8, SGLang 0.5.19, BF16 KV):

- No speculative decoding: `../20261127-0731-c550-sglang` (1 to 384 clients)
- DSpark: `../20261127-0731-c550-sglang-dspark` (1 to 256 clients, `--max-running-requests 128`; levels above 128 carry an asterisk)

Files: `concurrency.png` / `.svg` (report layout), `story/concurrency.png` / `.svg` (1440 x 2560 story layout), `tables.md` in each. No context chart: `--series` draws the concurrency comparison only.

Tool: `lib/plot_bench.py`, SHA-256 `b50f4c12a1330e1964e43d250705d73df3f115598e77e9536ee1b3dce9fdbf5d`.

Commands, from the workspace root in PowerShell:

```powershell
$py = '.\.venv-benchmark-checks\Scripts\python.exe'
$both = @('projects/deepseek/results/20261127-0731-c550-sglang', 'projects/deepseek/results/20261127-0731-c550-sglang-dspark',
    '--series', 'No speculative decoding', '--series', 'DSpark', '--utc-offset-hours', '8',
    '--environment', '8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV', '--name', 'DeepSeek C550 with and without DSpark',
    '--ylim', 'output_tps=0,6000', '--ylim', 'decode_tps=-30,300', '--ylim', 'ttft_p50=0.1,300')
& $py lib/plot_bench.py @both --output projects/deepseek/results/20261127-c550-sglang-spec-vs-nospec
$story = $both[0..($both.IndexOf('--ylim') - 1)]  # stories drop --ylim
& $py lib/plot_bench.py @story --output projects/deepseek/results/20261127-c550-sglang-spec-vs-nospec/story --layout story
```

The `--ylim` values match the wide single-run charts of the same four 27 November runs, so those share y scales per metric for side-by-side comparison. Story charts are viewed one at a time, so they are drawn without `--ylim` and each scales to its own data.

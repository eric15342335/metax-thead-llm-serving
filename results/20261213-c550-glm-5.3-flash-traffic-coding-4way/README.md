# GLM-5.3-Flash: four speculative modes under coding traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

It compares these runs:

- [20261213-c550-glm-5.3-flash-dflash2-coding](../20261213-c550-glm-5.3-flash-dflash2-coding/README.md)
- [20261213-c550-glm-5.3-flash-dspark-g8-coding](../20261213-c550-glm-5.3-flash-dspark-g8-coding/README.md)
- [20261213-c550-glm-5.3-flash-mtp-coding](../20261213-c550-glm-5.3-flash-mtp-coding/README.md)
- [20261213-c550-glm-5.3-flash-nospec-coding](../20261213-c550-glm-5.3-flash-nospec-coding/README.md)

The chart is [concurrency.png](concurrency.png) ([SVG](concurrency.svg)); the tables are in [tables.md](tables.md). Both came from `lib/plot_bench.py` at commit 0555b26, run from the workspace root: `results/20261213-c550-glm-5.3-flash-nospec-coding results/20261213-c550-glm-5.3-flash-mtp-coding results/20261213-c550-glm-5.3-flash-dflash2-coding results/20261213-c550-glm-5.3-flash-dspark-g8-coding --series "No speculation" --series "MTP adaptive" --series "DFlash2 block 8" --series "DSpark gamma 8" --name "GLM-5.3-Flash W8A8 INT8 v2, coding traffic, batch 1 to 64" --environment "8x MetaX C550, TP8, INT8 KV, SGLang 0.5.21, max_running_requests=64" --output results/20261213-c550-glm-5.3-flash-traffic-coding-4way`.

Files: `concurrency.png`, `concurrency.svg`, `tables.md`. `run.yaml` holds the metadata.

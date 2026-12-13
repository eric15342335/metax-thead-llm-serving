# GLM-5.3-Flash: four speculative modes, batch 1 to 64

2026-12-13, 8 x C550, SGLang 0.5.21.

It compares these runs:

- [20261213-c550-glm-5.3-flash-dflash2-b1-64-082](../20261213-c550-glm-5.3-flash-dflash2-b1-64-082/README.md)
- [20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78](../20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78/README.md)
- [20261213-c550-glm-5.3-flash-mtp-b1-64](../20261213-c550-glm-5.3-flash-mtp-b1-64/README.md)
- [20261213-c550-glm-5.3-flash-nospec-b1-64](../20261213-c550-glm-5.3-flash-nospec-b1-64/README.md)

The chart is [concurrency.png](concurrency.png) ([SVG](concurrency.svg)); the tables are in [tables.md](tables.md). Both came from `lib/plot_bench.py` at commit 0555b26, run from the workspace root: `results/20261213-c550-glm-5.3-flash-nospec-b1-64 results/20261213-c550-glm-5.3-flash-mtp-b1-64 results/20261213-c550-glm-5.3-flash-dflash2-b1-64-082 results/20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78 --series "No speculation (0.76)" --series "MTP adaptive (0.76)" --series "DFlash2 block 8 (0.82)" --series "DSpark gamma 8 (0.78)" --name "GLM-5.3-Flash W8A8 INT8 v2, speculative decoding, batch 1 to 64" --environment "8x MetaX C550, TP8, INT8 KV, SGLang 0.5.21, max_running_requests=64" --output results/20261213-c550-glm-5.3-flash-spec-compare-4way`.

Files: `concurrency.png`, `concurrency.svg`, `tables.md`. `run.yaml` holds the metadata.

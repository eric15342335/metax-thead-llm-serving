# Retired GLM scripts

Records of what ran on the GLM server. Do not reuse or copy them; the duplicate check does not scan this folder.

| File | What it did | Use instead |
| --- | --- | --- |
| download.py, test_download.py | Downloaded the pinned GLM checkpoint (72 files) straight to the tenant share | The official `ms-hub download` CLI (see the DeepSeek runbook, "Download a model") |
| single-ppu-test.py | One-off single-PPU allocation test with the frozen launcher | Nothing current |
| short_stress.py | One-off bounded CPU, RAM and PPU exercise | Nothing current |

# Local MetaX runtime image transfer

Archive: `vllm-metax_0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027.tar`

Image tag: `local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027`

Image ID: `sha256:308e20994c1d8362b6af7b106cc6786bd58e0b5cd9c5d5a2c4c4128313135c97`

Contains Ubuntu 22.04, MACA SDK 3.9.1.6, vendor PyTorch 2.10.0,
vLLM 0.32.0, MetaX plugin 0.32.0 and source-built mcoplib 0.4.15.
No model weights were downloaded for this build.

After transfer, import it on a Docker host and check that the image ID matches the one above:

```sh
docker load --input vllm-metax_0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027.tar
docker image inspect local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027 --format '{{.Id}}'
```

Dependency consistency, native library imports, required operator registration,
and V4.1 configuration parsing passed locally, including a fresh-container check.
C550 GPU execution and host-driver compatibility have not been validated.
This mcoplib/vLLM combination remains experimental.

Package details:

| Component | Version |
| --- | --- |
| MACA SDK | 3.9.1.6 |
| vLLM | 0.32.0+empty |
| vLLM MetaX plugin | 0.32.0+maca3.9.1.6.torch2.10.0 |
| PyTorch | 2.10.0+metax3.9.0.8 |
| Triton | 3.6.0+metax3.9.0.8 |
| mcoplib | 0.4.15+maca3.9.1.6.torch2.10 |
| Python | 3.12.15 |
| OS / architecture | Ubuntu 22.04 / amd64 |

The complete installed package inventory is `runtime-environment.txt`.
The original shorter image tag and duplicate archive were removed during user-requested cleanup.

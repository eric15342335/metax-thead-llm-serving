$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
function Assert-DockerSuccess {
    if ($LASTEXITCODE -ne 0) { throw "Docker command failed: $LASTEXITCODE" }
}
$kernelExit = docker wait metax-v41-compiler-bounded-20261027
Assert-DockerSuccess
if ($kernelExit.Trim() -ne '0') { throw "Native compiler exited $kernelExit; retained without retry." }
docker cp metax-v41-compiler-bounded-20261027:/root/wheels (Join-Path $project 'native-wheels-20261027')
Assert-DockerSuccess
docker run --name metax-v41-final-check-20261027 --cpus 2 --memory 4g --memory-swap 5g --mount "type=bind,source=$project,target=/build-control,readonly" --entrypoint /bin/bash metax-v41:ubuntu22-runtime-tooling-20261027 /build-control/finalize-runtime.sh
Assert-DockerSuccess
docker cp metax-v41-final-check-20261027:/root/runtime-check.json (Join-Path $project 'runtime-check.json')
Assert-DockerSuccess
docker cp metax-v41-final-check-20261027:/root/runtime-environment.txt (Join-Path $project 'runtime-environment.txt')
Assert-DockerSuccess
docker commit --change 'ENV PATH=/opt/venv/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' --change 'ENV MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge CUDA_PATH=/root/cu-bridge/CUDA_DIR CUCC_CMAKE_ENTRY=2' --change 'ENV LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib' --change 'ENV USE_PRECOMPILED_KERNEL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' --change 'CMD ["-l"]' metax-v41-final-check-20261027 local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027
Assert-DockerSuccess
docker image inspect local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027 --format '{{.Id}}' | Set-Content (Join-Path $project 'completed-image-id.txt')
Assert-DockerSuccess

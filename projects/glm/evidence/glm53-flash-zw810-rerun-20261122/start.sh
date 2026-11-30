set -e
source /usr/local/PPU_SDK/envsetup.sh cuda
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset NCCL_ALGO
exec python3 -B -u launch_from_ram.py /root/glm-ppu-validation/model-ram-glm-20261122-143629 --port 8000 --mem-fraction-static 0.86 --enable-metrics

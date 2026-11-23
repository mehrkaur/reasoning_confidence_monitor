# source scripts/env.sh : load the module + venv and set the HF/offline variables (login node or job).
module load python/miniforge3_pytorch/2.11.0 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate base
export COT_ROOT=/work/nvme/bftu/mkaur2/cot_final
source "$COT_ROOT/venv/bin/activate"
export HF_HOME="$COT_ROOT/hf_home" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 PYTHONWARNINGS=ignore
# vLLM on DeltaAI (see DEV_LOG 2026-11-22 22:50):
# - c10d init hangs on the node's external IP; all processes are on one node, so use loopback.
# - FlashInfer's sampler JIT-compiles against the loaded CUDA 13.1 toolkit, which doesn't match torch's cu130
#   headers. Use vLLM's PyTorch top-k/top-p sampler instead (same distribution).
# - Keep JIT caches out of $HOME.
export VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$COT_ROOT/jit_cache" TRITON_CACHE_DIR="$COT_ROOT/jit_cache/triton" \
       VLLM_CACHE_ROOT="$COT_ROOT/jit_cache/vllm" TORCHINDUCTOR_CACHE_DIR="$COT_ROOT/jit_cache/inductor"
# - The module environment points NCCL_NET_PLUGIN at aws-ofi-nccl built for CUDA 12.9; with the cu13 NCCL 2.28.9,
#   tensor-parallel workers crashed with "free(): double free". Every job is on one node (NVLink), so no network
#   plugin is needed.
unset NCCL_NET_PLUGIN NCCL_NET_OFI_PROVIDER
export NCCL_SOCKET_IFNAME=lo
# - The Cray/HPC-SDK environment also puts a second libnccl (hpc_sdk comm_libs/nccl) and the aws-ofi plugin on
#   LD_LIBRARY_PATH; drop them so only the pip NCCL 2.28.9 that torch uses can load.
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v -E "comm_libs/nccl|aws-ofi-nccl" | paste -sd:)
export NCCL_CUMEM_ENABLE=0

#!/bin/bash
# Step 4 development on one GH200 of the interactive partition (B0-B4 GPU checks), each stage its own process:
#   agen   - B0: main-run generation CLI on 4 questions x 3 conditions (+ forced answers on the same engine)
#   forced - B0 resume test + B2: forced answers on the 375 cached tuning traces, then the section 4.4 checks
#   act    - B3: HF activations of the tuning traces + fidelity vs vLLM (+ negative control) + throughput
#   probe  - B4/B5: nested cross-fitting on the tuning activations, controls, baselines, validity bins
#   diag   - B4 diagnosis: probe variants under single-level grouped CV (scripts/dev_probe_diag.py)
#   sbatch --account=bftu-dtai-gh scripts/dev_step4.slurm            (STAGES="act probe" sbatch ... to run a subset)
#SBATCH --job-name=step4_dev
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160g
#SBATCH --gpus-per-node=1
#SBATCH --time=01:40:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
set -uo pipefail
HERE=/work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment
source $HERE/scripts/env.sh
cd $HERE
nvidia-smi --query-gpu=name,memory.total --format=csv
FILTER="it/s\]|Processed prompts|Warning|warn|Rendering prompts"
for S in ${STAGES:-agen forced act probe}; do
  echo "=== stage $S $(date)"
  case $S in
    agen)   python scripts/agen.py --cache-dir $COT_ROOT/cache/dev_b0 --uids 1028 1113 16 222 \
              --forced-dir $COT_ROOT/cache/dev_b0/forced --summary-json $COT_ROOT/cache/dev_b0/summary.json 2>&1 \
              | grep --line-buffered -v -E "$FILTER" ;;
    forced) python scripts/dev_forced_tuning.py 2>&1 | grep --line-buffered -v -E "$FILTER" ;;
    act)    python scripts/dev_act.py 2>&1 | grep --line-buffered -v -E "$FILTER" ;;
    probe)  python scripts/dev_probe.py ${PROBE_ARGS:-} 2>&1 | grep --line-buffered -v -E "$FILTER" ;;
    diag)   python scripts/dev_probe_diag.py ${DIAG_ARGS:-} 2>&1 | grep --line-buffered -v -E "$FILTER" ;;
    epochs) python scripts/dev_probe_epochs.py ${DIAG_ARGS:-} 2>&1 | grep --line-buffered -v -E "$FILTER" ;;
  esac
  echo "=== stage $S exit ${PIPESTATUS[0]} $(date)"
done
echo "done $(date)"

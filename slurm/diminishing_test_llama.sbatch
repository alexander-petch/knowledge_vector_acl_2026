#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-llama}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch <script> <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

mkdir -p outputs
python --version
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(), 'GPU unavailable'; print('PyTorch:', torch.__version__)"

echo "MODEL=$model COEFF=0.0 SPLIT=official-validation"
python scripts/run_steering.py \
  --config "configs/${model}.yaml" \
  --task deductive \
  --data-path ~/projects/justlogic_official/validate_dataset.csv \
  --vector "outputs/${model}_masked_vector.pt" \
  --coeff 0.0
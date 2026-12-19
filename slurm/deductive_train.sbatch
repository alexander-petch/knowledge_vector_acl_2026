#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=1-12:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  gptoss|deepseek) ;;
  *) echo "Use gptoss or deepseek as the argument"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/knowledge_vector_acl_2026
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

mkdir -p outputs
python --version
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(), 'GPU unavailable'; print('PyTorch:', torch.__version__)"

python scripts/extract_activations.py \
  --config "configs/${model}.yaml" \
  --task deductive \
  --data-path ../JustLogic/train_dataset.csv \
  --output "outputs/${model}_full_activations.pt"

python scripts/train_naive_vectors.py \
  --config "configs/${model}.yaml" \
  --activation-file "outputs/${model}_full_activations.pt" \
  --output "outputs/${model}_full_vector.pt"

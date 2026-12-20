#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=82G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail

model="${1:-}"
case "$model" in
  llama|gemma|gptoss) ;;
  *) echo "Usage: sbatch slurm/deductive_diminishing_val.sbatch <llama|gemma|gptoss>"; exit 1 ;;
esac

module purge
module load Python/3.11.3-GCCcore-12.3.0
source /mnt/parscratch/users/$USER/kv_env_zen3/bin/activate

cd ~/projects/kv_fork
export HF_HOME=/mnt/parscratch/users/$USER/hf_cache
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1

VAL_DATA=~/projects/justlogic_official/validate_dataset.csv
VEC="outputs/${model}_masked_vector.pt"

if [ "$model" = "llama" ]; then
  # testing decay at mean of token responses
  for coeff in 1.0 1.5 2.0 3.0; do
    echo "MODEL=llama SCHEDULE=diminishing MODE=generate M=105 COEFF=$coeff SPLIT=official-val"
    python scripts/run_steering.py \
      --config configs/llama.yaml \
      --task deductive \
      --data-path "$VAL_DATA" \
      --vector "$VEC" \
      --coeff "$coeff" \
      --schedule diminishing \
      --decay-steps 105
  done

  # scalena repro - setting decay as the max tokens
  for coeff in 1.0 2.0; do
    echo "MODEL=llama SCHEDULE=diminishing MODE=generate M=512 COEFF=$coeff SPLIT=official-val"
    python scripts/run_steering.py \
      --config configs/llama.yaml \
      --task deductive \
      --data-path "$VAL_DATA" \
      --vector "$VEC" \
      --coeff "$coeff" \
      --schedule diminishing \
      --decay-steps 512
  done

elif [ "$model" = "gemma" ]; then
  # trying all sttering rather than generate, so it doesnt skip the first token
  for coeff in 1.0 5.0 10.0 20.0 40.0; do
    echo "MODEL=gemma SCHEDULE=fixed MODE=all M=none COEFF=$coeff SPLIT=official-val"
    python scripts/run_steering.py \
      --config configs/gemma.yaml \
      --task deductive \
      --data-path "$VAL_DATA" \
      --vector "$VEC" \
      --coeff "$coeff" \
      --steering-mode all \
      --schedule fixed
  done

  # gemmas mean token response was only 7
  for coeff in 5.0 10.0 20.0 40.0 80.0; do
    echo "MODEL=gemma SCHEDULE=diminishing MODE=all M=7 COEFF=$coeff SPLIT=official-val"
    python scripts/run_steering.py \
      --config configs/gemma.yaml \
      --task deductive \
      --data-path "$VAL_DATA" \
      --vector "$VEC" \
      --coeff "$coeff" \
      --steering-mode all \
      --schedule diminishing \
      --decay-steps 7
  done

elif [ "$model" = "gptoss" ]; then
  # mean token response for gptoss was 765
  for coeff in 2.0 3.0 4.0; do
    echo "MODEL=gptoss SCHEDULE=diminishing MODE=generate M=765 COEFF=$coeff SPLIT=official-val"
    python scripts/run_steering.py \
      --config configs/gptoss.yaml \
      --task deductive \
      --data-path "$VAL_DATA" \
      --vector "$VEC" \
      --coeff "$coeff" \
      --schedule diminishing \
      --decay-steps 765
  done
fi

# summary of this script
# tests mean token count on decay (does it decay too fast?) as well as direct scalena repro
# tests gemma on all rather than generate to check if applying on the first token can improve performance
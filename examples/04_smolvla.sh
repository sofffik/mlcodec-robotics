#!/usr/bin/env bash
# SmolVLA in LeRobot, faster: the frozen vision model runs once over all pictures, training then reads its results.
#
# Goal      fine-tune SmolVLA with LeRobot's own script and options, with the frozen part computed once
# Input     a LeRobot dataset; by default lerobot/svla_so101_pickplace from the Hub (86 MB) and the model lerobot/smolvla_base (900 MB)
# Command   bash examples/04_smolvla.sh [STEPS] [BATCH] [FOLDER]
# Needs     an NVIDIA GPU with bf16 (tested: L4) and about 123 KB of disk for every frame and camera (here 2.9 GB)
# Runtime   on an L4 about 4 minutes of preparation, then about half a second a step at batch 64
set -euo pipefail
STEPS=${1:-200}; BATCH=${2:-64}; W=${3:-smolvla_example}; mkdir -p "$W"
[ -d "$W/data" ] || python -c "from huggingface_hub import snapshot_download as d; import sys; d('lerobot/svla_so101_pickplace', repo_type='dataset', local_dir=sys.argv[1])" "$W/data"
[ -d "$W/packed" ] || python -m mlcodec_robotics pack "$W/data" "$W/packed"
[ -d "$W/packed/mrob/features" ] || python -m mlcodec_robotics features "$W/packed" --policy lerobot/smolvla_base --batch-size 64
OUT="$W/run_$(date +%Y%m%d_%H%M%S)"
python -m mlcodec_robotics train --dataset.repo_id=lerobot/svla_so101_pickplace --dataset.root="$W/packed" \
  --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
  --rename_map='{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}' \
  --output_dir="$OUT" --steps="$STEPS" --batch_size="$BATCH" --num_workers="$(nproc)" --log_freq=20 --env_eval_freq=0
